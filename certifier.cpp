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

    if (!(x & (x + 1))) {
      uint64_t value = 0;
      for (size_t i = 40; i--;)
        if (s[i] == 'f' || s[i] == 'F')
          value += 4;
        else {
          uint8_t d = s[i];
          if ('0' <= d && d <= '9')
            d ^= '0';
          else if ('a' <= d && d <= 'f')
            d -= 'a' - 10;
          else if ('A' <= d && d <= 'F')
            d -= 'A' - 10;

          for (; d & 1; d >>= 1)
            ++value;
          break;
        }
      std::println("cert file attests {} {}", std::countr_one(static_cast<uint64_t>(x)), value);
    }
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
    {
      std::unique_lock lock{m};
      if (stop || states.empty()) {
        messages.push_back(message{true, {}});
        cv.notify_one();
        return;
      }

      size_t n = 0;
      while (n < count_per && !states.empty()) {
        a[n++] = states.front();
        states.pop_front();
      }
      // pad a short final batch by repeating its last entry, so the
      // certify function always sees count_per states.
      if (n < count_per)
        std::fill(a.begin() + static_cast<std::ptrdiff_t>(n), a.begin() + count_per, a[n - 1]);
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
      messages.push_back(message{false, out});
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
  // Failures not yet resolved, kept in increasing end-index order.
  // Batches finish out of order, so a failure may arrive before the
  // failure of the interval that precedes it; hold failures until their
  // neighbours are known instead of resolving on first sight.
  std::deque<certify_result> pending;
  bool failed = false;

  auto report_true_failure = [&](const certify_result &r, const state_t &true_state) {
    std::println("verification failed on interval [{},{}].", r.begin_index, r.end_index);
    std::println("the true state at index {} should be {}", r.end_index, state_hex(true_state));
    std::cout.flush();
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
        std::println("checkpoint {} in the file is incorrect; the true state is {}", second.begin_index,
                     state_hex(first.recomputed));
        std::cout.flush();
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
    if (msg.done) {
      std::unique_lock lock{m};
      ++workers_done;
      continue;
    }

    const certify_result &r = msg.result;
    if (r.ok) {
      std::println("verified [{},{}]", r.begin_index, r.end_index);
      std::cout.flush();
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

  for (auto &t : threads)
    t.join();
}
