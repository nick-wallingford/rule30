#include "rule30.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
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

    uint64_t x{};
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

  uint64_t prev = std::numeric_limits<uint64_t>::max();
  static constexpr std::string_view pre_initial_state{"ffffffffffffffffffffffffffffffffffffffff"};
  states.reserve(prestates.size());

  // The checkpoint interval is calculated from the file: consecutive indices
  // differ by exactly interval + 1, so the first real gap determines it. Every
  // later gap must agree; an inconsistent file is rejected. `detected` starts at
  // a sentinel meaning "not yet detected" and is fixed by the first gap.
  constexpr uint64_t not_detected = std::numeric_limits<uint64_t>::max();
  uint64_t detected = not_detected;
  bool have_first = false;

  for (const auto &[x, s] : prestates) {
    states.emplace_back(x, states.empty() ? pre_initial_state : std::get<2>(states.back()), s);

    if (!have_first) {
      // First line: nothing to compare against yet.
      have_first = true;
    } else {
      uint64_t gap = x - prev;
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
      std::println("cert file attests {} {}", std::countr_one(x), value);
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
      if (states.empty())
        return;

      size_t n = 0;
      while (n < count_per && !states.empty()) {
        a[n++] = states.back();
        states.pop_back();
      }
      // pad a short final batch by repeating its last entry, so the
      // certify function always sees count_per states.
      if (n < count_per)
        std::fill(a.begin() + static_cast<std::ptrdiff_t>(n), a.begin() + count_per, a[n - 1]);
    }
    f(a.data(), interval);
  }
}

void certifier::wait() {
  for (auto &t : threads)
    t.join();
}
