#include "rule30.hpp"
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <print>

enum class cpu { avx512, avx2, sse, scalar, i128 };
enum class mode { search, certify };

std::filesystem::path cert_path;

static void usage() {
  std::println("usage:\n"
               "  -avx512\n"
               "  -avx2\n"
               "  -sse\n"
               "  -scalar\n"
               "  -128\n"
               "  -state <filename>               saves state in order for independent certification\n"
               "  -certify <filename>             checks valid certificate\n"
               "  -begin <n> <40 char hex string> skip ahead to the given state\n"
               "  -continue <filename>            resume from the largest state in the file, appending to it\n"
               "  -interval <n>                   checkpoint interval; a value of the form 2^k - 1"
               " (at least 0xffffff), or a bit count k (24 to 63) meaning (1 << k) - 1");
  std::cout.flush();
  std::terminate();
}

static void save_state_func(uint64_t i, const std::array<uint32_t, 5> &a) {
  std::ofstream f{cert_path, std::ios_base::app};
  const std::string s = std::format("{} {:08x}{:08x}{:08x}{:08x}{:08x}\n", i, a[0], a[1], a[2], a[3], a[4]);
  f << s;
  if (f.bad() || f.fail())
    std::terminate();
}

int main(int c, const char **argv) {
  cpu inst = cpu::scalar;
  mode m = mode::search;
  save_state f = nullptr;
  int64_t begin = 0;
  const char *begin_state = nullptr;
  uint64_t interval = DEFAULT_INTERVAL;
  // holds the state string read by -continue so begin_state can point into it
  std::string continue_state;
  // track which options were given so -continue can reject conflicting ones.
  // -continue infers the interval from the file and appends to it, so -state,
  // -interval and -certify must not be combined with it.
  bool got_state = false, got_interval = false, got_continue = false, got_certify = false;

  if (__builtin_cpu_supports("x86-64-v4"))
    inst = cpu::avx512;
  else if (__builtin_cpu_supports("x86-64-v3"))
    inst = cpu::avx2;
  else if (__builtin_cpu_supports("x86-64-v2"))
    inst = cpu::sse;

  for (int i = 1; i < c; i++)
    if (!strcmp(argv[i], "-avx2"))
      inst = cpu::avx2;
    else if (!strcmp(argv[i], "-avx512"))
      inst = cpu::avx512;
    else if (!strcmp(argv[i], "-sse"))
      inst = cpu::sse;
    else if (!strcmp(argv[i], "-scalar"))
      inst = cpu::scalar;
    else if (!strcmp(argv[i], "-128"))
      inst = cpu::i128;
    else if (!strcmp(argv[i], "-state") && i + 1 < c) {
      m = mode::search;
      cert_path = argv[++i];
      f = save_state_func;
      got_state = true;
    } else if (!strcmp(argv[i], "-certify") && i + 1 < c) {
      m = mode::certify;
      cert_path = argv[++i];
      got_certify = true;
    } else if (!strcmp(argv[i], "-begin") && i + 2 < c) {
      begin = std::atoll(argv[i + 1]);
      begin_state = argv[i + 2];

      if (strlen(begin_state) != 40) {
        std::println("invalid state. must be 40 digits.");
        return 2;
      }
      for (const char *x = begin_state; *x; ++x)
        if (!(('0' <= *x && *x <= '9') || ('a' <= *x && *x <= 'f') || ('A' <= *x && *x <= 'F'))) {
          std::println("invalid state. must be hexadecimal.");
          return 3;
        }

      if (begin <= 0) {
        std::println("invalid starting point.");
        return 4;
      }

      i += 2;
    } else if (!strcmp(argv[i], "-continue") && i + 1 < c) {
      // resume from the largest checkpoint in the file: read it, infer the
      // interval, and continue from the highest-index state as if -begin had
      // been given. new checkpoints are appended to the same file.
      cert_path = argv[++i];
      const checkpoint_file cf = read_checkpoint_file(cert_path);

      const auto largest = std::prev(cf.entries.end());
      begin = static_cast<int64_t>(largest->first);
      continue_state = largest->second;
      begin_state = continue_state.c_str();
      interval = cf.interval;
      f = save_state_func;
      got_continue = true;
    } else if (!strcmp(argv[i], "-interval") && i + 1 < c) {
      errno = 0;
      char *end = nullptr;
      const unsigned long long v = std::strtoull(argv[++i], &end, 0);
      // two accepted forms: a literal interval of the form 2^k - 1 (at least
      // MIN_INTERVAL), or a bit count k in [24, 63] meaning (1 << k) - 1.
      // the two forms cannot overlap: a bit count is below MIN_INTERVAL, and
      // a literal interval of that form is never a small integer. reject
      // trailing junk and overflow, and reject v == ULLONG_MAX for the
      // literal form (where v + 1 would wrap and make the power-of-two
      // test pass vacuously).
      const bool literal = v != 0 && v + 1 > v && v >= MIN_INTERVAL && ((v + 1) & v) == 0;
      const bool bits = v >= 24 && v < 64;
      if (errno != 0 || end == argv[i] || *end != '\0' || !(literal || bits)) {
        std::println("invalid interval. must be of the form 2^k - 1 and at least {}, or a bit count from 24 to 63.",
                     MIN_INTERVAL);
        return 8;
      }
      interval = literal ? v : (1ULL << v) - 1;
      got_interval = true;
    } else
      usage();

  // -continue infers the interval from the file and appends to it, so it
  // cannot be combined with -state, -interval or -certify.
  if (got_continue && (got_state || got_interval || got_certify)) {
    std::println("-continue cannot be combined with -state, -interval or -certify.");
    return 9;
  }

  if (m == mode::search) {
    if (begin)
      switch (inst) {
      case cpu::avx512:
        rule30_avx512(f, begin, begin_state, interval);
        break;
      case cpu::avx2:
        rule30_avx2(f, begin, begin_state, interval);
        break;
      case cpu::sse:
        rule30_sse(f, begin, begin_state, interval);
        break;
      case cpu::scalar:
      case cpu::i128:
        std::println("i128 and scalar mode cannot specify begin state");
        return 5;
      }
    else
      switch (inst) {
      case cpu::avx512:
        rule30_avx512(f, interval);
        break;
      case cpu::avx2:
        rule30_avx2(f, interval);
        break;
      case cpu::sse:
        rule30_sse(f, interval);
        break;
      case cpu::scalar:
        rule30_scalar(f, interval);
        break;
      case cpu::i128:
        if (f) {
          std::println("i128 mode cannot store states");
          return 1;
        }
        rule30_128();
      }
  } else if (m == mode::certify) {
    switch (inst) {
    case cpu::avx512: {
      certifier cert{certify_avx512, 8, cert_path};
      cert.wait();
      break;
    }
    case cpu::avx2: {
      certifier cert{certify_avx2, 4, cert_path};
      cert.wait();
      break;
    }
    case cpu::sse: {
      certifier cert{certify_sse, 4, cert_path};
      cert.wait();
      break;
    }
    default:
      std::println("only implemented avx512, avx2, and sse4.2");
      return 7;
    }
  } else {
    std::println("unimplemented");
    return 6;
  }

  return 0;
}
