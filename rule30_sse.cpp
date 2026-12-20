#include "rule30.hpp"
#include <array>
#include <bit>
#include <exception>
#include <iostream>
#include <print>

// SSE4.2 (x86-64-v2) version of the AVX2/AVX512 kernels. the state is a
// pair of __m128i holding the same eight 32-bit lanes as the __m256i form,
// split low/high: lo = (s[1], s[0], s[2], s[1]), hi = (s[3], s[2], s[4], s[3])
// with lane 0 the least significant. each 64-bit lane steps independently
// (x ^= x << 1 | x << 2, shifts per 64-bit lane), and the reconstitute
// shuffle restores the duplicate lanes from the primaries, exactly as in
// the 256-bit kernels. only the lo lane 2 (s[2]) comes from the other half,
// so the reconstitute needs one cross-half move; _mm_blend_epi32 is only
// available with -mavx2 in this toolchain, so the hi lane 1 word is
// broadcast and blended in with _mm_blend_epi16 (SSSE3).

void __attribute__((noinline)) report(sse_state x, uint64_t i) {
  const state_t s = convert_state(x);
  int n = 0;
  for (int w = 4; w >= 0; --w) {
    if (s[w] == 0xffff'ffffu)
      n += 32;
    else {
      n += std::countr_one(s[w]);
      break;
    }
  }
  std::print("{:>4}{:>4} {:08x} {:08x} {:08x} {:08x} {:08x}\n", std::countr_one(i), n, s[0],
             s[1], s[2], s[3], s[4]);
  std::cout.flush();
  if (!std::cout)
    std::terminate();
}

state_t convert_state(sse_state x) {
  std::array<int32_t, 4> lo, hi;
  _mm_storeu_si128(reinterpret_cast<__m128i *>(lo.data()), x.lo);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(hi.data()), x.hi);
  // primaries are the high words of the four 64-bit lanes: lo lane 1
  // (s[0]), lo lane 3 (s[1]), hi lane 1 (s[2]), hi lane 3 (s[3]) and
  // hi lane 2 (s[4], low word of the final lane, which has no successor).
  // the other lanes are copies that diverge as soon as stepping begins.
  return state_t{static_cast<uint32_t>(lo[1]), static_cast<uint32_t>(lo[3]),
                 static_cast<uint32_t>(hi[1]), static_cast<uint32_t>(hi[3]),
                 static_cast<uint32_t>(hi[2])};
}

sse_state eval_to_sse(const char *s) {
  std::array<int32_t, 5> a;
  for (size_t i = 0; i < 5; i++, s += 8)
    a[i] = string_to_hex({s, 8});
  return sse_state{_mm_setr_epi32(a[1], a[0], a[2], a[1]), _mm_setr_epi32(a[3], a[2], a[4], a[3])};
}

sse_state eval_to_sse(const state_t &s) {
  return sse_state{_mm_setr_epi32(static_cast<int32_t>(s[1]), static_cast<int32_t>(s[0]),
                                  static_cast<int32_t>(s[2]), static_cast<int32_t>(s[1])),
                   _mm_setr_epi32(static_cast<int32_t>(s[3]), static_cast<int32_t>(s[2]),
                                  static_cast<int32_t>(s[4]), static_cast<int32_t>(s[3]))};
}

// one generation of rule 30 over one 128-bit half (no reconstitute, no I/O).
static inline __m128i step_half(__m128i x) {
  return _mm_xor_si128(x, _mm_or_si128(_mm_add_epi64(x, x), _mm_slli_epi64(x, 2)));
}

// one generation of rule 30 over the SSE state.
sse_state rule30_sse_step(sse_state x) {
  return sse_state{step_half(x.lo), step_half(x.hi)};
}

// reconstitute: rewrite the duplicate lanes from the primaries. the new
// lo lanes are (old lo lane 3, old lo lane 1, old hi lane 1, old lo lane 3)
// and the new hi lanes are (old hi lane 3, old hi lane 1, old hi lane 2,
// old hi lane 3); only the lo lane 2 crosses halves.
static inline sse_state reconstitute(sse_state x) {
  __m128i lo = _mm_shuffle_epi32(x.lo, _MM_SHUFFLE(3, 0, 1, 3));
  __m128i hi = _mm_shuffle_epi32(x.hi, _MM_SHUFFLE(3, 2, 1, 3));
  // lo lane 2 comes from the other half: old hi lane 1. broadcast it to
  // every lane, then blend just lane 2 (16-bit elements 4 and 5) in.
  lo = _mm_blend_epi16(lo, _mm_shuffle_epi32(x.hi, _MM_SHUFFLE(1, 1, 1, 1)), 0b00110000);
  return sse_state{lo, hi};
}

// advance the SSE state by n generations (n need not be a multiple of 16).
// the remainder of n modulo 16 is handled with a fallthrough switch, then
// the remaining whole 16-generation blocks run unrolled with one
// reconstitute at the end of each block.
sse_state rule30_sse_step_n(sse_state x, uint64_t n) {
  switch (n & 15) {
  case 15:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 14:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 13:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 12:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 11:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 10:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 9:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 8:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 7:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 6:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 5:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 4:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 3:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 2:
    x = rule30_sse_step(x);
    [[fallthrough]];
  case 1:
    x = rule30_sse_step(x);
    x = reconstitute(x);
  }

  for (n >>= 4; n--;) {
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = rule30_sse_step(x);
    x = reconstitute(x);
  }
  return x;
}

static void __attribute__((noinline)) rule30_sse(save_state ss_func, uint64_t i, sse_state x,
                                                 uint64_t interval) {
  const uint64_t stride = interval + 1;
  for (;;) {
    const uint64_t rep = next_report_index(i);
    const uint64_t sav = ss_func ? next_save_index(i, stride) : UINT64_MAX;
    const uint64_t target = rep < sav ? rep : sav;

    x = rule30_sse_step_n(x, target - i);
    i = target;

    if (i == sav) [[unlikely]]
      ss_func(i, convert_state(x));
    if (i == rep) [[unlikely]]
      report(x, i);
  }
}

void rule30_sse(save_state ss_func, uint64_t interval) {
  std::println("Performing SSE version");
  // state size is 160 bits. first three elements are only valid for upper 32 bits.
  // final element is valid for all 64 bits.
  sse_state x{_mm_setr_epi32(0, 0, 0, 0), _mm_setr_epi32(0, 0, 1, 0)};
  report(x, 0);
  x = rule30_sse_step(x);
  report(x, 1);
  x = rule30_sse_step_n(x, 2);
  report(x, 3);
  x = rule30_sse_step_n(x, 4);
  report(x, 7);
  x = rule30_sse_step_n(x, 8);
  report(x, 15);

  rule30_sse(ss_func, 15, x, interval);
}

void rule30_sse(save_state ss_func, uint64_t i, const char s[40], uint64_t interval) {
  if (interval != (i & interval)) {
    std::println("initial state must be of the form {} * k - 1", interval);
    std::cout.flush();
    std::terminate();
  }
  std::println("Performing SSE version");
  rule30_sse(ss_func, i, eval_to_sse(s), interval);
}

void certify_sse(const attested_state *states, uint64_t interval) {
  sse_state w = eval_to_sse(std::get<1>(states[0]).data());
  sse_state x = eval_to_sse(std::get<1>(states[1]).data());
  sse_state y = eval_to_sse(std::get<1>(states[2]).data());
  sse_state z = eval_to_sse(std::get<1>(states[3]).data());

  // step (interval + 1) generations in 16-generation blocks (with a
  // reconstitute after each), then the remainder (< 16) with one final
  // reconstitute. the remainder need not be zero: interval + 1 is only
  // known to be a power of two.
  for (uint64_t i = (interval + 1) >> 4; i--;) {
    for (int k = 0; k < 16; ++k) {
      w = rule30_sse_step(w);
      x = rule30_sse_step(x);
      y = rule30_sse_step(y);
      z = rule30_sse_step(z);
    }
    w = reconstitute(w);
    x = reconstitute(x);
    y = reconstitute(y);
    z = reconstitute(z);
  }
  if (const uint64_t rem = (interval + 1) & 15; rem) {
    for (uint64_t k = 0; k < rem; ++k) {
      w = rule30_sse_step(w);
      x = rule30_sse_step(x);
      y = rule30_sse_step(y);
      z = rule30_sse_step(z);
    }
    w = reconstitute(w);
    x = reconstitute(x);
    y = reconstitute(y);
    z = reconstitute(z);
  }

  const sse_state results[4] = {w, x, y, z};
  for (size_t i = 0; i < 4; i++) {
    const auto end_index = std::get<0>(states[i]);
    const auto begin_index = end_index == interval ? 0 : end_index - interval - 1;

    const bool success = convert_state(results[i]) ==
                         convert_state(eval_to_sse(std::get<2>(states[i]).data()));
    if (success)
      std::println("verified [{},{}]", begin_index, end_index);
    else
      std::println("verification failed on interval [{},{}].", begin_index, end_index);
    std::cout.flush();
  }
}
