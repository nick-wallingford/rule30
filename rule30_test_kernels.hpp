#pragma once

#include "rule30.hpp"

// Kernels used only by the unit tests and benchmarks, not by the rule30
// executable (see rule30_test_kernels.cpp). test.cpp and bench.cpp include
// this header; rule30.hpp stays the API of the executable itself.

// one generation of rule 30 over the 160-bit array state.
state_t rule30_step(const state_t &);

// skip-ahead variant: advances two generations per block using the closed
// form  new[p] = old[p] ^ ((old[p-1] == old[p-2]) & (old[p-3] | old[p-4]))
// (in LSB-first bit terms), then a single generation for an odd remainder.
// same semantics as rule30_step_n.
state_t rule30_skip2_step_n(const state_t &, uint64_t n);

// skip-ahead variant: advances four generations per block as two chained
// two-generation skips, reconstituting only once per block (the dependency
// radius is 8, so only the low 8 bits of a and b go stale), then falls back
// to rule30_skip2_step_n's two-generation and single-generation paths for
// the remainder. same semantics as rule30_step_n.
state_t rule30_skip4_step_n(const state_t &, uint64_t n);

// 128-bit kernel: steps the least significant 128 bits of the state (s[1..4])
// as a GCC __uint128_t; the most significant word s[0] is passed through.
state_t rule30_128_step_n(const state_t &, uint64_t n);

__m256i eval_to_vector(const state_t &);
sse_state eval_to_sse(const state_t &);

// AVX512 skip2: two generations per block using the closed form above, then
// a single step for an odd remainder. same semantics as
// rule30_avx512_step_n.
__m256i rule30_avx512_skip2_step_n(__m256i, uint64_t n);

// AVX512 four-generation skip: computes x1..x8 as bitshifts of x, then the
// four-generation advance directly with ternary-logic / xor instructions;
// no chaining of skip2 calls. same semantics as rule30_avx512_step_n.
__m256i rule30_avx512_skip4_step_n(__m256i, uint64_t n);
