#include "rule30.hpp"
#include <algorithm>
#include <format>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <optional>
#include <print>
#include <string>

#if defined(__linux__)
#include <sched.h>
#endif

#if !defined(_WIN32)
#include <sys/ioctl.h>
#include <unistd.h>
#endif

// Is simultaneous multithreading enabled? On Linux the kernel reports this
// in /sys/devices/system/cpu/smt/active ("1" = active). Any failure to read
// or parse that file means the state is unknown, which is treated as "not
// active". On other platforms there is no known detection, so the stub
// returns false.
#if defined(__linux__)
static bool smt_active() {
  std::ifstream in{"/sys/devices/system/cpu/smt/active"};
  std::string value;
  if (!std::getline(in, value))
    return false;
  return value == "1";
}
#else
static bool smt_active() { return false; }
#endif

// Pin the calling thread (workers pin themselves, since affinity is a
// per-thread property). cpu_count is hardware_concurrency() and half is
// cpu_count / 2: the first half of the workers is pinned individually to
// the CPUs in [half, cpu_count - 1], and when SMT is not active the
// remaining workers are pinned to the pool of CPUs in [0, half - 1]. With
// SMT active the worker count is half, so every worker takes the
// individual-CPU branch. Pinning is best effort: a failure (for example,
// a CPU outside the process's allowed set) is ignored rather than fatal.
#if defined(__linux__)
static void pin_worker(unsigned index, unsigned cpu_count, bool smt) {
  if (cpu_count < 2)
    return;
  const unsigned half = cpu_count / 2;
  if (index >= half && smt)
    return;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (index < half)
    CPU_SET(half + index, &set);
  else
    for (unsigned cpu = 0; cpu < half; ++cpu)
      CPU_SET(cpu, &set);
  (void)sched_setaffinity(0, sizeof(set), &set);
}
#else
static void pin_worker(unsigned, unsigned, bool) {}
#endif

// 40-character hex form of a state, as written in a certificate file.
static std::string state_hex(const state_t &s) {
  return std::format("{:08x}{:08x}{:08x}{:08x}{:08x}", s[0], s[1], s[2], s[3], s[4]);
}

struct terminal_size {
  int cols = 0;
  int rows = 0;
};

// Size of stdout's terminal, if stdout is a terminal with a known size.
// Returns false for pipes and other non-terminal output, where a
// fixed-bottom bar is meaningless.
static bool terminal_size_of(terminal_size &sz) {
#if !defined(_WIN32)
  if (!isatty(STDOUT_FILENO))
    return false;
  struct winsize ws{};
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) != 0 || ws.ws_col == 0 || ws.ws_row == 0)
    return false;
  sz = {ws.ws_col, ws.ws_row};
  return true;
#else
  return false;
#endif
}

// True when the bar can be pinned to the terminal's bottom row: a real
// terminal with at least two rows (one for messages, one for the bar).
static bool sticky_terminal(terminal_size &sz) { return terminal_size_of(sz) && sz.rows >= 2; }

// Number of trailing one bits of a 160-bit state, as printed by report().
// This is the value a certificate file attests for indices of the form
// 2^k - 1.
static uint64_t trailing_ones(const state_t &s) {
  uint64_t n = 0;
  for (size_t w = s.size(); w--;) {
    n += std::countr_one(s[w]);
    if (s[w] != 0xffff'ffffu)
      break;
  }
  return n;
}

struct triple_check_outcome {
  bool consistent; // both independent recomputations agreed with the worker
  state_t computed;
};

// Triple-check a reported failure with rule30_step_n, stepping from the
// begin state first from the original state and then, only if that first
// recheck agrees with the worker's computed state, from a redundant copy
// of it. The failure is confirmed only if the recomputations agree with
// each other and with the worker's computed state; a failed first recheck
// skips the redundant third check.
static triple_check_outcome triple_check(const certify_result &r, int64_t interval) {
  const state_t a = rule30_step_n(r.begin, static_cast<uint64_t>(interval + 1));
  if (a != r.computed)
    return {false, a};
  state_t redundant = r.begin;
  const state_t b = rule30_step_n(redundant, static_cast<uint64_t>(interval + 1));
  return {a == b, a};
}

// Step one interval from a state, as the second stage of a triple check:
// starting from the first failure's recomputed end state, this tests whether
// the next interval really fails or only its begin state (the shared file
// line) was wrong.
static state_t step_one_interval(const state_t &s, int64_t interval) {
  return rule30_step_n(s, static_cast<uint64_t>(interval + 1));
}

certifier::certifier(certify_function f, uint8_t n, const std::filesystem::path &p)
    : f{f}, count_per{n}, interval{DEFAULT_INTERVAL} {
  if (n != 4 && n != 8) {
    std::println("count must be 4 or 8");
    std::cout.flush();
    std::terminate();
  }

  std::ifstream file{p};

  for (std::string line; std::getline(file, line);) {
    if (line.size() < 42 || line[line.size() - 41] != ' ') {
      std::println("invalid line: {}", line);
      std::cout.flush();
      std::terminate();
    }

    int64_t x{};
    if (const auto [ptr, ec] = std::from_chars(line.data(), line.data() + line.size() - 41, x); ec != std::errc{}) {
      std::println("invalid line: {}", line);
      std::cout.flush();
      std::terminate();
    }

    std::string_view sv{line.data() + line.size() - 40, 40};
    for (const char c : sv)
      if (!(('0' <= c && c <= '9') || ('a' <= c && c <= 'f') || ('A' <= c && c <= 'F'))) {
        std::println("invalid line: {}", line);
        std::cout.flush();
        std::terminate();
      }
    // a repeated index is fine when it carries the same state; only a
    // conflicting state for an index already seen is an error.
    const auto [it, inserted] = prestates.emplace(x, sv);
    if (!inserted && it->second != sv) {
      std::println("conflicting states for checkpoint index: {}", x);
      std::cout.flush();
      std::terminate();
    }
  }

  if (prestates.empty()) {
    std::println("empty file");
    std::cout.flush();
    std::terminate();
  }

  int64_t prev = std::numeric_limits<int64_t>::max();
  static constexpr std::string_view pre_initial_state{"ffffffffffffffffffffffffffffffffffffffff"};

  // The checkpoint interval is calculated from the file: consecutive indices
  // differ by exactly interval + 1, so the first real gap determines it. Every
  // later gap must agree; an inconsistent file is rejected. `detected` starts at
  // a sentinel meaning "not yet detected" and is fixed by the first gap.
  constexpr int64_t not_detected = std::numeric_limits<int64_t>::max();
  int64_t detected = not_detected;
  bool have_first = false;

  for (const auto &[x, s] : prestates) {
    attested_ends.push_back(x);
    states.emplace_back(x, states.empty() ? pre_initial_state : std::get<2>(states.back()), s);

    if (!have_first) {
      // First line: nothing to compare against yet.
      have_first = true;
    } else {
      int64_t gap = x - prev;
      // The gap between two consecutive checkpoints must be a power of two
      // (interval + 1); the first such gap fixes the interval.
      if (gap == 0 || ((gap - 1) & gap) != 0) {
        std::println("cannot detect interval: gap {} between {} and {} is not a power of two.", gap, prev, x);
        std::cout.flush();
        std::terminate();
      }
      if (detected == not_detected)
        detected = gap - 1;
      else if (gap != detected + 1) {
        std::println("inconsistent interval: gap between {} and {} is {}, expected {}.", prev, x, gap, detected + 1);
        std::cout.flush();
        std::terminate();
      }
    }

    // No attestation is printed here: the file's claims are only printed
    // once the corresponding interval has actually been certified, in
    // wait(). see print_attestation() there.
    prev = x;
  }

  // The interval is fixed by the first real gap; reaching here with nothing
  // detected means the file had no gap to infer from (a single entry), so the
  // interval cannot be determined.
  if (detected == not_detected) {
    std::println("cannot detect interval: file needs at least two entries.");
    std::cout.flush();
    std::terminate();
  }
  interval = detected;

  // hardware_concurrency() may return 0 when the count is unknown; still
  // spawn at least one worker so wait() does not return before verifying.
  // With SMT active there are two logical CPUs per physical core, so use
  // one worker per core (half the reported count); otherwise one worker
  // per logical CPU.
  const unsigned cpu_count = std::thread::hardware_concurrency();
  const bool smt = smt_active();
  const unsigned workers = cpu_count == 0 ? 1u : (smt ? std::max(1u, cpu_count / 2) : cpu_count);
  total_workers = workers;
  threads.reserve(workers);

  for (unsigned i = 0; i < workers; ++i)
    threads.emplace_back([this, i, cpu_count, smt]() {
      pin_worker(i, cpu_count, smt);
      run();
    });
}

void certifier::run() {
  for (;;) {
    std::array<attested_state, 8> a{};
    int64_t first_end = 0, last_end = 0;
    {
      std::unique_lock lock{m};
      if (stop || states.empty()) {
        messages.push_back(message{message::kind::done, {}, 0, 0});
        cv.notify_one();
        return;
      }

      size_t n = 0;
      while (n < count_per && !states.empty()) {
        a[n++] = states.front();
        states.pop_front();
      }
      first_end = std::get<0>(a[0]);
      last_end = std::get<0>(a[n - 1]);
      // pad a short final batch by repeating its last entry, so the
      // certify function always sees count_per states.
      if (n < count_per)
        std::fill(a.begin() + static_cast<std::ptrdiff_t>(n), a.begin() + count_per, a[n - 1]);
    }
    // Tell the main thread which range is now being verified, before
    // computing it, so the progress bar can show the in-flight window.
    {
      std::unique_lock lock{m};
      messages.push_back(message{message::kind::started, {}, first_end, last_end});
      cv.notify_one();
    }
    for (const auto &r : f(a.data(), interval)) {
      certify_result out = r;
      if (!out.ok) {
        // Triple-check the failure here, before reporting it, so the main
        // thread only ever sees failures that have already been rechecked.
        const triple_check_outcome outcome = triple_check(out, interval);
        out.triple_checked = true;
        out.consistent = outcome.consistent;
        out.recomputed = outcome.computed;
      }
      std::unique_lock lock{m};
      messages.push_back(message{message::kind::result, out, 0, 0});
      cv.notify_one();
    }
  }
}

// The main thread: pop worker messages, print successes, and investigate
// failures. Failures arrive already triple-checked by their worker (see
// run()). If a second failure arrives for the immediately following
// interval, the first failure's recomputed end state is used as the
// starting point for that interval: if it then verifies, only the shared
// line in the file was wrong; otherwise the failure is real. Only a
// confirmed real failure is reported as such, and it empties the work
// queue so the workers finish early instead of certifying past a known
// failure.
void certifier::wait() {
  // Per-interval progress state, in attested_ends order. A cell is
  // pending until a worker takes its batch, inflight while that batch is
  // being verified (failures stay inflight while they are investigated),
  // and done once the interval is verified.
  enum class cell_state { pending, inflight, done };
  std::vector<cell_state> cells(attested_ends.size(), cell_state::pending);

  auto position_of = [&](int64_t end) -> std::optional<size_t> {
    const auto it = std::lower_bound(attested_ends.begin(), attested_ends.end(), end);
    if (it != attested_ends.end() && *it == end)
      return static_cast<size_t>(it - attested_ends.begin());
    return std::nullopt;
  };

  // The progress bar spans the full terminal width (brackets included),
  // re-queried on every draw so it follows terminal resizes. A cell is
  // '=' when every interval it covers is done, and the cells covering
  // the smallest and largest in-flight intervals are marked '<' and '>';
  // the cells between them are '-'. Everything else is a space, so the
  // window between the markers is exactly the range currently being
  // verified.
  //
  // On a terminal the bar is pinned to the bottom row: the scroll region
  // is set to lines 1..rows-1, so message lines printed at the bottom of
  // that region scroll up while the bar row is outside the region and
  // never scrolls. draw_bar() leaves the cursor on the last scrollable
  // line, ready for the next message. Off a terminal there is no bottom
  // row, so the bar is simply redrawn in place with '\r' at a fallback
  // width of 80 columns.
  int last_scroll_rows = 0; // scroll-region height currently in effect, 0 = none
  auto draw_bar = [&]() {
    const size_t total = cells.size();
    if (total == 0)
      return;
    terminal_size sz;
    const bool sticky = sticky_terminal(sz);
    const size_t width = sticky ? static_cast<size_t>(sz.cols >= 3 ? sz.cols - 2 : 1)
                                : std::min(total, static_cast<size_t>(78));
    std::vector<bool> all_done(width, true), any_inflight(width, false);
    for (size_t c = 0; c < width; ++c) {
      // Every cell covers at least one interval: when the bar is wider
      // than the interval count, neighbouring cells share an interval
      // instead of covering none (which would look vacuously done).
      const size_t lo = c * total / width;
      size_t hi = (c + 1) * total / width;
      if (hi <= lo)
        hi = lo + 1;
      if (hi > total)
        hi = total;
      for (size_t p = lo; p < hi; ++p) {
        all_done[c] = all_done[c] && cells[p] == cell_state::done;
        any_inflight[c] = any_inflight[c] || cells[p] == cell_state::inflight;
      }
    }
    std::optional<size_t> inflight_lo, inflight_hi;
    for (size_t c = 0; c < width; ++c)
      if (any_inflight[c]) {
        if (!inflight_lo)
          inflight_lo = c;
        inflight_hi = c;
      }
    std::string bar{"["};
    for (size_t c = 0; c < width; ++c) {
      char ch = ' ';
      if (all_done[c])
        ch = '=';
      else if (inflight_lo && c >= *inflight_lo && c <= *inflight_hi)
        ch = c == *inflight_lo ? '<' : c == *inflight_hi ? '>' : '-';
      bar.push_back(ch);
    }
    bar.push_back(']');
    if (sticky) {
      if (sz.rows != last_scroll_rows) {
        // (Re)apply the scroll region above the bar. Changing the height
        // (resize) also resets the region first.
        std::print("\x1b[r");
        std::print("\x1b[1;{}r", sz.rows - 1);
        last_scroll_rows = sz.rows;
      }
      std::print("\x1b[{};1H{}\x1b[K\x1b[{};1H", sz.rows, bar, sz.rows - 1);
    } else {
      std::print("\r{}", bar);
    }
    std::cout.flush();
  };

  // Print one message line above the bar. On a terminal the cursor is
  // parked on the last scrollable line, so the newline scrolls the
  // message history up and the bar stays put; off a terminal the line is
  // printed on a fresh line and the bar is redrawn below it.
  auto scroll_print = [&](std::string_view line) {
    terminal_size sz;
    if (sticky_terminal(sz))
      std::print("{}\n", line);
    else
      std::println("\n{}", line);
    std::cout.flush();
    draw_bar();
  };

  // Undo the sticky positioning at the end of wait(). On a terminal,
  // release the scroll region and scroll the whole screen up one line
  // from the bottom row: the bar moves up to rows-1 (preserving the
  // message history above it) and the cursor stays on the bottom row,
  // ready for the prompt. (Resetting the scroll region alone homes the
  // cursor to the top of the screen, so the cursor must be repositioned
  // to the bottom row before scrolling.)
  auto release_bar = [&]() {
    terminal_size sz;
    if (sticky_terminal(sz) && last_scroll_rows != 0) {
      std::print("\x1b[r");
      last_scroll_rows = 0;
      std::print("\x1b[{};1H", sz.rows);
      std::print("\x1b[S");
    } else {
      std::println();
    }
    std::cout.flush();
  };

  auto mark_done = [&](int64_t end) {
    if (const auto pos = position_of(end))
      cells[*pos] = cell_state::done;
  };

  // Print an attestation only once its interval has been certified. The
  // values are the same ones the file attests for indices of the form
  // 2^k - 1 (see trailing_ones()).
  auto print_attestation = [&](const certify_result &r) {
    if (!(r.end_index & (r.end_index + 1)))
      scroll_print(std::format("cert file attests {} {} is correct", std::countr_one(static_cast<uint64_t>(r.end_index)),
                               trailing_ones(r.expected)));
  };

  // Failures not yet resolved, kept in increasing end-index order.
  // Batches finish out of order, so a failure may arrive before the
  // failure of the interval that precedes it; hold failures until their
  // neighbours are known instead of resolving on first sight.
  std::deque<certify_result> pending;
  bool failed = false;

  auto report_true_failure = [&](const certify_result &r, const state_t &true_state) {
    scroll_print(std::format("verification failed on interval [{},{}].", r.begin_index, r.end_index));
    scroll_print(std::format("the true state at index {} should be {}", r.end_index, state_hex(true_state)));
    failed = true;
    {
      std::unique_lock lock{m};
      stop = true;
      states.clear(); // no point certifying past a confirmed failure
    }
  };

  // Resolve a pair of consecutive failures: they share the checkpoint at
  // first.end_index, so either that one line in the file is wrong, or the
  // failure is real. Use the first failure's triple-checked end state as
  // the starting point for the second interval. Returns true if a real
  // failure was reported.
  auto check_pair = [&](const certify_result &first, const certify_result &second) {
    if (first.consistent) {
      const state_t next = std::async(std::launch::async, step_one_interval, first.recomputed, interval).get();
      if (next == second.expected) {
        mark_done(first.end_index);
        mark_done(second.end_index);
        scroll_print(std::format("checkpoint {} in the file is incorrect; the true state is {}", second.begin_index,
                                 state_hex(first.recomputed)));
        // second's end state has just been certified via the recomputed
        // starting state, so its attestation (if any) is correct too.
        print_attestation(second);
        return false;
      }
      report_true_failure(second, next);
    } else {
      report_true_failure(second, second.computed);
    }
    return true;
  };

  auto report_isolated = [&](const certify_result &r) {
    report_true_failure(r, r.consistent ? r.recomputed : r.computed);
  };

  draw_bar();
  while (!failed) {
    message msg;
    {
      std::unique_lock lock{m};
      cv.wait(lock, [&] { return !messages.empty() || workers_done == total_workers; });
      if (messages.empty())
        break;
      msg = messages.front();
      messages.pop_front();
    }
    if (msg.type == message::kind::done) {
      std::unique_lock lock{m};
      ++workers_done;
      continue;
    }
    if (msg.type == message::kind::started) {
      const auto first = position_of(msg.first_end);
      const auto last = position_of(msg.last_end);
      if (first && last && *first <= *last)
        for (size_t p = *first; p <= *last; ++p)
          if (cells[p] == cell_state::pending)
            cells[p] = cell_state::inflight;
      draw_bar();
      continue;
    }

    const certify_result &r = msg.result;
    if (r.ok) {
      // The padded final batch can deliver the same interval twice;
      // ignore the duplicate.
      if (const auto pos = position_of(r.end_index); pos && cells[*pos] == cell_state::done)
        continue;
      mark_done(r.end_index);
      draw_bar();
      print_attestation(r);
      continue;
    }

    // A failure. The padded final batch can deliver the same interval
    // twice; ignore the duplicate while the first is being investigated.
    bool duplicate = false;
    for (const auto &p : pending)
      if (p.end_index == r.end_index)
        duplicate = true;
    if (duplicate)
      continue;

    // Pair r with a pending failure that neighbours it, if any. pending is
    // sorted, so the first match is the adjacent one: a failure can be
    // one stride away from two pending failures, but only the nearer
    // neighbour forms a pair with it.
    size_t pair_at = pending.size();
    for (size_t k = 0; k < pending.size(); ++k) {
      if (pending[k].end_index + interval + 1 == r.end_index || r.end_index + interval + 1 == pending[k].end_index) {
        pair_at = k;
        break;
      }
    }
    if (pair_at != pending.size()) {
      const certify_result first = pending[pair_at].end_index < r.end_index ? pending[pair_at] : r;
      const certify_result second = pending[pair_at].end_index < r.end_index ? r : pending[pair_at];
      pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(pair_at));
      if (check_pair(first, second))
        break;
      continue;
    }

    // No neighbour pending: hold r until its neighbours are known. A
    // linking failure may still be in flight from another worker, so an
    // apparently isolated failure is only reported once the work is
    // exhausted (or when a pair is confirmed, which stops early).
    auto it = pending.begin();
    while (it != pending.end() && it->end_index < r.end_index)
      ++it;
    pending.insert(it, r);
  }

  // Work exhausted: resolve whatever is still pending, in index order.
  while (!failed && !pending.empty()) {
    if (pending.size() >= 2 && pending[1].end_index == pending[0].end_index + interval + 1) {
      const certify_result first = pending[0];
      const certify_result second = pending[1];
      pending.pop_front();
      pending.pop_front();
      if (check_pair(first, second))
        break;
      continue;
    }
    const certify_result r = pending.front();
    pending.pop_front();
    report_isolated(r);
  }

  if (!failed)
    draw_bar();
  release_bar();

  for (auto &t : threads)
    t.join();
}
