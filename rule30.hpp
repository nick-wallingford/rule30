#pragma once

#include <array>
#include <bit>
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

// smallest accepted -interval value. intervals are of the form 2^k - 1; values
// below this floor are rejected by the -interval parser. 0xffffff = 2^24 - 1.
static constexpr const uint64_t MIN_INTERVAL = 0xff'ffffllu;
static_assert(!((MIN_INTERVAL + 1) & MIN_INTERVAL));

// next report index strictly greater than i: the smallest 2^k - 1 that exceeds
// i. report points are exactly the indices of this form.
constexpr uint64_t next_report_index(uint64_t i) {
  // smallest power of two strictly greater than i, then the all-ones below it
  uint64_t p = 1;
  while (p <= i)
    p <<= 1;
  uint64_t r = p - 1;
  if (r == i)
    r = (p << 1) - 1; // i was already all-ones, take the next one
  return r;
}

// next save index strictly greater than i for a checkpoint stride that is a
// power of two. save points are the indices i with (i + 1) a multiple of
// stride (= interval + 1).
constexpr uint64_t next_save_index(uint64_t i, uint64_t stride) {
  const unsigned m = std::countr_zero(stride);
  return ((((i + 1) >> m) + 1) << m) - 1;
}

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
state_t rule30_step_n(const state_t &, uint64_t n);

// skip-ahead variant: advances two generations per block using the closed
// form  new[p] = old[p] ^ ((old[p-1] == old[p-2]) & (old[p-3] | old[p-4]))
// (in LSB-first bit terms; see rule30_skip2_step_n in rule30.cpp), then a
// single generation for an odd remainder. same semantics as rule30_step_n.
state_t rule30_skip2_step_n(const state_t &, uint64_t n);

// skip-ahead variant: advances four generations per block as two chained
// two-generation skips, reconstituting only once per block (the dependency
// radius is 8, so only the low 8 bits of a and b go stale), then falls back
// to rule30_skip2_step_n's two-generation and single-generation paths for
// the remainder. same semantics as rule30_step_n.
state_t rule30_skip4_step_n(const state_t &, uint64_t n);

// AVX2 kernels (single generation per call; no reporting, no saving)
__m256i rule30_avx2_step(__m256i);
__m256i rule30_avx2_step_n(__m256i, uint64_t n);

// AVX512 kernels (single generation per call; no reporting, no saving)
__m256i rule30_avx512_step(__m256i);
__m256i rule30_avx512_step_n(__m256i, uint64_t n);

__m256i rule30_avx512_skip2_step_n(__m256i, uint64_t n);

// AVX512 four-generation skip: computes x1..x8 as bitshifts of x, then the
// four-generation advance directly with ternary-logic / xor instructions
// (see skip4 in rule30_avx512.cpp); no chaining of skip2 calls. same
// semantics as rule30_avx512_step_n.
__m256i rule30_avx512_skip4_step_n(__m256i, uint64_t n);

// SSE4.2 (x86-64-v2) kernels: the state is a pair of __m128i holding the
// same eight 32-bit lanes as the __m256i form, split low/high. same rule
// and reconstitute semantics as the AVX2/AVX512 kernels, just 128 bits wide.
struct sse_state {
  __m128i lo; // lanes 0..3: s[1], s[0], s[2], s[1]
  __m128i hi; // lanes 4..7: s[3], s[2], s[4], s[3]
};

sse_state eval_to_sse(const char[40]);
sse_state eval_to_sse(const state_t &);
state_t convert_state(sse_state);
void report(sse_state, uint64_t);

sse_state rule30_sse_step(sse_state);
sse_state rule30_sse_step_n(sse_state, uint64_t);

void rule30_128();

// 128-bit kernel: steps the least significant 128 bits of the state (s[1..4])
// as a GCC __uint128_t; the most significant word s[0] is passed through.
state_t rule30_128_step_n(const state_t &, uint64_t n);

void rule30_scalar(save_state, uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx2(save_state, uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx512(save_state, uint64_t interval = DEFAULT_INTERVAL);
void rule30_sse(save_state, uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx2(save_state, uint64_t, const char[40], uint64_t interval = DEFAULT_INTERVAL);
void rule30_avx512(save_state, uint64_t, const char[40], uint64_t interval = DEFAULT_INTERVAL);
void rule30_sse(save_state, uint64_t, const char[40], uint64_t interval = DEFAULT_INTERVAL);

// A checkpoint file parsed into entries sorted by index, with the checkpoint
// interval inferred from the gaps between consecutive indices. Out-of-order
// files are handled by sorting; the largest checkpoint is the entry with the
// highest index.
struct checkpoint_file {
  std::map<uint64_t, std::string> entries; // index -> 40-hex state, sorted by index
  uint64_t interval;                       // detected interval (2^k - 1)
};

// reads and parses a checkpoint file, detecting the interval from the gaps
// between consecutive indices. terminates the process with a message on a
// malformed line, an empty file, a single entry (no gap to infer the interval
// from), or gaps that are inconsistent or not a power of two.
checkpoint_file read_checkpoint_file(const std::filesystem::path &);

// end index, begin state, end state
using attested_state = std::tuple<uint64_t, std::string_view, std::string_view>;

void certify_avx512(const attested_state *, uint64_t interval = DEFAULT_INTERVAL); // implicitly takes 8 states
void certify_avx2(const attested_state *, uint64_t interval = DEFAULT_INTERVAL);   // implicitly takes 4 states
void certify_sse(const attested_state *, uint64_t interval = DEFAULT_INTERVAL);    // implicitly takes 4 states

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
