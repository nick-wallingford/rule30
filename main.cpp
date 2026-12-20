#include "rule30.hpp"
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <print>

enum class cpu { avx512, avx2, scalar, i128 };
enum class mode { search, certify };

std::filesystem::path cert_path;

static void usage() {
  std::println("usage:\n"
               "  -avx512\n"
               "  -avx2\n"
               "  -scalar\n"
               "  -128\n"
               "  -state <filename>               saves state in order for independent certification\n"
               "  -certify <filename>             checks valid certificate\n"
               "  -begin <n> <40 char hex string> skip ahead to the given state\n"
               "  -interval <n>                   checkpoint interval; must be of the form 2^k - 1"
               " and at least 0xffffff");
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

  if (__builtin_cpu_supports("x86-64-v4"))
    inst = cpu::avx512;
  else if (__builtin_cpu_supports("x86-64-v3"))
    inst = cpu::avx2;

  for (int i = 1; i < c; i++)
    if (!strcmp(argv[i], "-avx2"))
      inst = cpu::avx2;
    else if (!strcmp(argv[i], "-avx512"))
      inst = cpu::avx512;
    else if (!strcmp(argv[i], "-scalar"))
      inst = cpu::scalar;
    else if (!strcmp(argv[i], "-128"))
      inst = cpu::i128;
    else if (!strcmp(argv[i], "-state") && ++i < c) {
      m = mode::search;
      cert_path = argv[i];
      f = save_state_func;
    } else if (!strcmp(argv[i], "-certify") && ++i < c) {
      m = mode::certify;
      cert_path = argv[i];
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
    } else if (!strcmp(argv[i], "-interval") && ++i < c) {
      errno = 0;
      const unsigned long long v = std::strtoull(argv[i], nullptr, 0);
      if (errno != 0 || v == 0 || v < MIN_INTERVAL || ((v + 1) & v) != 0) {
        std::println("invalid interval. must be of the form 2^k - 1 and at least {}.", MIN_INTERVAL);
        return 8;
      }
      interval = v;
    } else
      usage();

  if (m == mode::search) {
    if (begin)
      switch (inst) {
      case cpu::avx512:
        rule30_avx512(f, begin, begin_state, interval);
        break;
      case cpu::avx2:
        rule30_avx2(f, begin, begin_state, interval);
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
    default:
      std::println("only implemented avx2 and avx512");
      return 7;
    }
  } else {
    std::println("unimplemented");
    return 6;
  }

  return 0;
}
