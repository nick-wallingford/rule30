#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>
#include <x86intrin.h>

static constexpr const uint64_t DEFAULT_INTERVAL = 0xff'ffff'ffffllu;
static_assert(!((DEFAULT_INTERVAL + 1) & DEFAULT_INTERVAL));

// canonical 160-bit state: five 32-bit words, [0] the most significant.
using state_t = std::array<uint32_t, 5>;

typedef void (*save_state)(uint64_t, const state_t &);
state_t convert_state(__m256i);
state_t convert_state(uint64_t, uint64_t, uint64_t);

__m256i eval_to_vector(const char[40]);
__m256i eval_to_vector(const state_t &);
void report(__m256i x, uint64_t i);
uint32_t string_to_hex(std::string_view);

// scalar array kernels: pure 160-bit rule-30 over the canonical state form.
// used by the unit tests and convert_state round-trips; the hot search loop
// in rule30_scalar() steps three uint64_t words directly to stay bit-identical
// to the historical output.
state_t rule30_step(const state_t &);
state_t rule30_step_n(const state_t &, unsigned n);

// AVX2 kernels (single generation per call; no reporting, no saving)
__m256i rule30_avx2_step(__m256i);
__m256i rule30_avx2_step_n(__m256i, unsigned n);
// one block: n generations + reconstitute (n must be a multiple of 16)
__m256i rule30_avx2_block(__m256i, unsigned n);

// AVX512 kernels (single generation per call; no reporting, no saving)
__m256i rule30_avx512_step(__m256i);
__m256i rule30_avx512_step_n(__m256i, unsigned n);
// one block: n generations + reconstitute (n must be a multiple of 16)
__m256i rule30_avx512_block(__m256i, unsigned n);

void rule30_128();

void rule30_scalar(save_state, uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx2(save_state, uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx512(save_state, uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx2(save_state, uint64_t, const char[40], uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx512(save_state, uint64_t, const char[40], uint64_t interval = DEFAULT_INTERVAL);

// end index, begin state, end state
using attested_state = std::tuple<uint64_t, std::string_view, std::string_view>;

void certify_avx512(const attested_state *, uint64_t interval = DEFAULT_INTERVAL); // implicitly takes 8 states
void certify_avx2(const attested_state *, uint64_t interval = DEFAULT_INTERVAL);   // implicitly takes 4 states

typedef void (*certify_function)(const attested_state *, uint64_t);

class certifier {
  certify_function f;
  const uint8_t count_per;
  uint64_t interval;
  std::map<uint64_t, std::string> prestates;
  std::vector<attested_state> states;
  std::vector<std::thread> threads;

  void run();
  std::mutex m;

public:
  // The checkpoint interval is calculated automatically from the certificate
  // file: consecutive indices differ by exactly interval + 1, so the first gap
  // between two consecutive indices determines it. An inconsistent file (gaps
  // that disagree, or a gap that is not a power of two) is rejected.
  certifier(certify_function, uint8_t, const std::filesystem::path &);
  certifier(const certifier &) = delete;
  certifier(certifier &&) = delete;
  certifier &operator=(const certifier &) = delete;
  certifier &operator=(certifier &&) = delete;

  void wait();
};