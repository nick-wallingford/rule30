#include <benchmark/benchmark.h>

#include "rule30.hpp"
#include "rule30_test_kernels.hpp"

// a fixed, reproducible input state with bits set across all five words.
static state_t bench_state() {
  return state_t{0xdeadbeefu, 0x12345678u, 0x9abcdef0u, 0x55555555u, 0xaaaaaaaau};
}

// step sizes to benchmark, in generations. the search loop steps to report
// points (2^k - 1) whose gaps grow without bound, so the interesting regime is
// large n: 2^20 through 2^32 also exercises the full uint64_t gap path, past
// the old 32-bit stepping limit. google benchmark adapts the iteration count,
// so the largest sizes run a single (slow) iteration.
#define STEP_SIZES                                                                     \
  ->Arg(1ULL << 20)                                                                    \
  ->Arg(1ULL << 24)                                                                    \
  ->Arg(1ULL << 28)                                                                    \
  ->Arg(1ULL << 32)

// ---------------------------------------------------------------------------
// scalar step_n (three uint64_t words, 8-generation blocks + reconstitute)
// ---------------------------------------------------------------------------
static void BM_ScalarStepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const state_t s = bench_state();
  state_t result;
  for (auto _ : st) {
    result = rule30_step_n(s, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_ScalarStepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// 128-bit step_n (GCC __uint128_t over the least significant 128 bits)
// ---------------------------------------------------------------------------
static void BM_128StepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const state_t s = bench_state();
  state_t result;
  for (auto _ : st) {
    result = rule30_128_step_n(s, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_128StepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// skip2 step_n (scalar, two-generation closed form + reconstitute)
// ---------------------------------------------------------------------------
static void BM_Skip2StepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const state_t s = bench_state();
  state_t result;
  for (auto _ : st) {
    result = rule30_skip2_step_n(s, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_Skip2StepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// skip4 step_n (scalar, two chained two-generation skips, one reconstitute)
// ---------------------------------------------------------------------------
static void BM_Skip4StepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const state_t s = bench_state();
  state_t result;
  for (auto _ : st) {
    result = rule30_skip4_step_n(s, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_Skip4StepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// AVX2 step_n (256-bit vector, 16-generation blocks + reconstitute shuffle)
// ---------------------------------------------------------------------------
static void BM_Avx2StepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const __m256i v = eval_to_vector(bench_state());
  __m256i result;
  for (auto _ : st) {
    result = rule30_avx2_step_n(v, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_Avx2StepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// SSE step_n (pair of __m128i, 16-generation blocks + reconstitute shuffle)
// ---------------------------------------------------------------------------
static void BM_SseStepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const sse_state v = eval_to_sse(bench_state());
  sse_state result;
  for (auto _ : st) {
    result = rule30_sse_step_n(v, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_SseStepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// AVX512 step_n (256-bit vector, 16-generation blocks + reconstitute shuffle)
// ---------------------------------------------------------------------------
static void BM_Avx512StepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const __m256i v = eval_to_vector(bench_state());
  __m256i result;
  for (auto _ : st) {
    result = rule30_avx512_step_n(v, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_Avx512StepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// AVX512 skip2 step_n (256-bit vector, two-generation closed form, 16-gen blocks)
// ---------------------------------------------------------------------------
static void BM_Avx512Skip2StepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const __m256i v = eval_to_vector(bench_state());
  __m256i result;
  for (auto _ : st) {
    result = rule30_avx512_skip2_step_n(v, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_Avx512Skip2StepN) STEP_SIZES;

// ---------------------------------------------------------------------------
// AVX512 skip4 step_n (256-bit vector, direct x1..x8 formula, 16-gen blocks)
// ---------------------------------------------------------------------------
static void BM_Avx512Skip4StepN(benchmark::State &st) {
  const uint64_t n = static_cast<uint64_t>(st.range(0));
  const __m256i v = eval_to_vector(bench_state());
  __m256i result;
  for (auto _ : st) {
    result = rule30_avx512_skip4_step_n(v, n);
    benchmark::DoNotOptimize(result);
  }
}
BENCHMARK(BM_Avx512Skip4StepN) STEP_SIZES;

BENCHMARK_MAIN();
