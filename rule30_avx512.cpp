#include "rule30.hpp"
#include <iostream>
#include <print>

static constexpr int xor_or = _MM_TERNLOG_A ^ (_MM_TERNLOG_B | _MM_TERNLOG_C);

// one generation of rule 30 over the AVX512 lane state using a ternary logic
// op (no reconstitute, no I/O).
__m256i rule30_avx512_step(__m256i x) {
  return _mm256_ternarylogic_epi64(x, _mm256_add_epi64(x, x), _mm256_slli_epi64(x, 2), xor_or);
}

// advance the AVX512 state by n generations (n need not be a multiple of 16).
__m256i rule30_avx512_step_n(__m256i x, uint64_t n) {
  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);

  switch (n & 15) {
  case 15:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 14:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 13:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 12:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 11:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 10:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 9:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 8:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 7:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 6:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 5:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 4:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 3:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 2:
    x = rule30_avx512_step(x);
    [[fallthrough]];
  case 1:
    x = rule30_avx512_step(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
  }

  for (n >>= 4; n--;) {
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = rule30_avx512_step(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
  }
  return x;
}

static void __attribute__((noinline)) rule30_avx512(save_state ss_func, uint64_t i, __m256i x, uint64_t interval) {
  const uint64_t stride = interval + 1;
  for (;;) {
    // step exactly to the next report or save index (see rule30_avx2 for the
    // event arithmetic), then perform whichever event(s) land here.
    const uint64_t rep = next_report_index(i);
    const uint64_t sav = ss_func ? next_save_index(i, stride) : UINT64_MAX;
    const uint64_t target = rep < sav ? rep : sav;

    x = rule30_avx512_step_n(x, target - i);
    i = target;

    if (i == sav) [[unlikely]]
      ss_func(i, convert_state(x));
    if (i == rep) [[unlikely]]
      report(x, i);
  }
}

static inline __m256i skip2(__m256i x) {
  __m256i x1 = _mm256_add_epi64(x, x);
  const __m256i x2 = _mm256_slli_epi64(x, 2);
  const __m256i x3 = _mm256_slli_epi64(x, 3);
  const __m256i x4 = _mm256_slli_epi64(x, 4);

  static constexpr int a = ~_MM_TERNLOG_A & (_MM_TERNLOG_B | _MM_TERNLOG_C);

  x1 = _mm256_xor_si256(x1, x2);
  x1 = _mm256_ternarylogic_epi64(x1, x3, x4, a);
  return _mm256_xor_si256(x, x1);
}

__m256i rule30_avx512_skip2_step_n(__m256i x, uint64_t n) {
  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);

  switch (n & 15) {
  case 15:
    x = skip2(x);
    [[fallthrough]];
  case 13:
    x = skip2(x);
    [[fallthrough]];
  case 11:
    x = skip2(x);
    [[fallthrough]];
  case 9:
    x = skip2(x);
    [[fallthrough]];
  case 7:
    x = skip2(x);
    [[fallthrough]];
  case 5:
    x = skip2(x);
    [[fallthrough]];
  case 3:
    x = skip2(x);
    [[fallthrough]];
  case 1:
    x = rule30_avx512_step(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
    break;
  case 14:
    x = skip2(x);
    [[fallthrough]];
  case 12:
    x = skip2(x);
    [[fallthrough]];
  case 10:
    x = skip2(x);
    [[fallthrough]];
  case 8:
    x = skip2(x);
    [[fallthrough]];
  case 6:
    x = skip2(x);
    [[fallthrough]];
  case 4:
    x = skip2(x);
    [[fallthrough]];
  case 2:
    x = skip2(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
  }

  n >>= 4;
  while (n--) {
    x = skip2(x);
    x = skip2(x);
    x = skip2(x);
    x = skip2(x);
    x = skip2(x);
    x = skip2(x);
    x = skip2(x);
    x = skip2(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
  }

  return x;
}

void rule30_avx512(save_state ss_func, uint64_t interval) {
  std::println("Performing AVX512 version");
  __m256i x = _mm256_setr_epi64x(0, 0, 0, 1);
  report(x, 0);
  x = rule30_avx512_step(x);
  report(x, 1);
  x = rule30_avx512_step_n(x, 2);
  report(x, 3);
  x = rule30_avx512_step_n(x, 4);
  report(x, 7);
  x = rule30_avx512_step_n(x, 8);
  report(x, 15);

  rule30_avx512(ss_func, 15, x, interval);
}

void rule30_avx512(save_state ss_func, uint64_t i, const char s[40], uint64_t interval) {
  if (interval != (i & interval)) {
    std::println("initial state must be of the form {} * k - 1", interval);
    std::cout.flush();
    std::terminate();
  }
  std::println("Performing AVX512 version");
  rule30_avx512(ss_func, i, eval_to_vector(s), interval);
}

void certify_avx512(const attested_state *states, uint64_t interval) {
  __m512i w, x, y, z;
  w = _mm512_inserti64x4(_mm512_castsi256_si512(eval_to_vector(std::get<1>(states[0]).data())),
                         eval_to_vector(std::get<1>(states[1]).data()), 1);
  x = _mm512_inserti64x4(_mm512_castsi256_si512(eval_to_vector(std::get<1>(states[2]).data())),
                         eval_to_vector(std::get<1>(states[3]).data()), 1);
  y = _mm512_inserti64x4(_mm512_castsi256_si512(eval_to_vector(std::get<1>(states[4]).data())),
                         eval_to_vector(std::get<1>(states[5]).data()), 1);
  z = _mm512_inserti64x4(_mm512_castsi256_si512(eval_to_vector(std::get<1>(states[6]).data())),
                         eval_to_vector(std::get<1>(states[7]).data()), 1);
  const __m512i shuffle = _mm512_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7, 11, 9, 13, 11, 15, 13, 14, 15);

  for (uint64_t i = (interval + 1) >> 4; i--;) {
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_ternarylogic_epi64(w, _mm512_add_epi64(w, w), _mm512_slli_epi64(w, 2), xor_or);
    x = _mm512_ternarylogic_epi64(x, _mm512_add_epi64(x, x), _mm512_slli_epi64(x, 2), xor_or);
    y = _mm512_ternarylogic_epi64(y, _mm512_add_epi64(y, y), _mm512_slli_epi64(y, 2), xor_or);
    z = _mm512_ternarylogic_epi64(z, _mm512_add_epi64(z, z), _mm512_slli_epi64(z, 2), xor_or);
    w = _mm512_permutexvar_epi32(shuffle, w);
    x = _mm512_permutexvar_epi32(shuffle, x);
    y = _mm512_permutexvar_epi32(shuffle, y);
    z = _mm512_permutexvar_epi32(shuffle, z);
  }

  __m256i results[8];
  results[0] = _mm512_castsi512_si256(w);
  results[1] = _mm512_extracti64x4_epi64(w, 1);
  results[2] = _mm512_castsi512_si256(x);
  results[3] = _mm512_extracti64x4_epi64(x, 1);
  results[4] = _mm512_castsi512_si256(y);
  results[5] = _mm512_extracti64x4_epi64(y, 1);
  results[6] = _mm512_castsi512_si256(z);
  results[7] = _mm512_extracti64x4_epi64(z, 1);

  __m256i shuffle2 = _mm256_set_epi32(0, 0, 0, 1, 3, 5, 7, 6);

  for (size_t i = 0; i < 8; i++) {
    std::array<uint32_t, 8> r, e;
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(r.data()), _mm256_permutevar8x32_epi32(results[i], shuffle2));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(e.data()),
                        _mm256_permutevar8x32_epi32(eval_to_vector(std::get<2>(states[i]).data()), shuffle2));

    const auto end_index = std::get<0>(states[i]);
    const auto begin_index = end_index == interval ? 0 : end_index - interval - 1;

    bool success = true;
    for (size_t j = 0; j < 5; j++)
      if (r[j] != e[j])
        success = false;

    if (success)
      std::println("verified [{},{}]", begin_index, end_index);
    else
      std::println("verification failed on interval [{},{}].", begin_index, end_index);
    std::cout.flush();
  }
}
