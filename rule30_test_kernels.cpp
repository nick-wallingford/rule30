#include "rule30.hpp"

// Kernels used only by the unit tests and benchmarks, not by the rule30
// executable: the single-step and skip-ahead scalar forms, the state_t
// forms of eval_to_vector/eval_to_sse, and the AVX512 skip2/skip4 kernels.
// Kept out of the rule30 target; test and bench link this file instead.
// Compiled with -march=x86-64-v4 (the AVX512 skip kernels need ternary
// logic), which is a superset of what the other kernels here require.

// static copy of pack_state from rule30.cpp: the skip kernels
// below need it, but rule30.cpp's copy is file-local.
// pack a 160-bit state into the three overlapping 64-bit words used by the
// scalar kernels and the report function: a holds cells 0-63, b cells 48-111
// and c cells 96-159, so adjacent words share 16 bits. this is the inverse of
// convert_state for the bits the report reads (the high 48 bits of a and b and
// all of c); any 160-bit state packs into an in-sync (a, b, c).
static void pack_state(const state_t &s, uint64_t &a, uint64_t &b, uint64_t &c) {
  a = static_cast<uint64_t>(s[0]) << 32 | s[1]; // cells 0-63
  b = (static_cast<uint64_t>(s[1] & 0xffff) << 48) // cells 48-63
    | (static_cast<uint64_t>(s[2]) << 16)          // cells 64-95
    | (s[3] >> 16);                                // cells 96-111
  c = static_cast<uint64_t>(s[3]) << 32 | s[4];    // cells 96-159
}


// one generation of rule 30 over the 160-bit array state.
// bit i of s[i / 32] is the cell at position i (0 = most significant bit).
// the rule is new[i] = old[i] ^ (old[i + 1] | old[i + 2]), with cells past 159
// read as 0, matching the AVX lane kernels' zero-filled high boundary.
state_t rule30_step(const state_t &s) {
  state_t r{};
  for (unsigned i = 0; i < 160; ++i) {
    // cell i is bit (31 - i % 32) of s[i / 32] (0 = most significant bit).
    const unsigned bit = 31 - i % 32;
    const uint32_t left = (s[i / 32] >> bit) & 1u;
    const uint32_t mid = (i + 1 < 160) ? (s[(i + 1) / 32] >> (31 - (i + 1) % 32)) & 1u : 0u;
    const uint32_t right = (i + 2 < 160) ? (s[(i + 2) / 32] >> (31 - (i + 2) % 32)) & 1u : 0u;
    const uint32_t v = left ^ (mid | right);
    r[i / 32] |= v << bit;
  }
  return r;
}


// one two-generation skip over a single 64-bit word, in the same shift-left
// orientation as the one-generation update (x ^= x << 1 | x << 2). writing
// x1 = x << 1, x2 = x << 2, x3 = x << 3, x4 = x << 4, two generations give
//   new = x ^ ((~(x1 ^ x2)) & (x3 | x4))
// i.e. bit p flips iff old[p-1] == old[p-2] and (old[p-3] | old[p-4]) is set.
// this uses only the old word, so callers must evaluate all words before
// storing any of them. as with the one-generation update, the low bits of a
// word (which would need neighbours from the next word) come out wrong and
// are reconstituted by the caller.
static uint64_t skip2_word(uint64_t x) {
  const uint64_t x1 = x << 1;
  const uint64_t x2 = x << 2;
  const uint64_t x3 = x << 3;
  const uint64_t x4 = x << 4;
  return x ^ ((~(x1 ^ x2)) & (x3 | x4));
}


// advance the array state by n generations in blocks of two, using the
// closed two-generation form above, then one generation for an odd
// remainder. the words are packed, skipped and converted exactly as in
// rule30_step_n, with the same reconstitute after each block (the low 16
// bits of a and b are revalidated from the high 16 bits of b and c).
state_t rule30_skip2_step_n(const state_t &s, uint64_t n) {
  uint64_t a, b, c;
  pack_state(s, a, b, c);

  for (; n >= 2; n -= 2) {
    a = skip2_word(a);
    b = skip2_word(b);
    c = skip2_word(c);

    // reconstitute. this revalidates the low 16 bits of a and b.
    a &= 0xffff'ffff'ffff'0000llu;
    a |= b >> 48;
    b &= 0xffff'ffff'ffff'0000llu;
    b |= c >> 48;
  }

  // step the remaining generation (if any) one at a time.
  for (; n; --n) {
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
  }

  return convert_state(a, b, c);
}

// advance the array state by n generations in blocks of four. each block is
// two chained two-generation skips with a single reconstitute: after the
// first skip only the low 4 bits of a and b are stale, after the second only
// the low 8 bits are, and the reconstitute restores the low 16 bits of both
// from the high 16 bits of b and c, which are correct throughout. the
// remainder (< 4) uses one two-generation skip (with reconstitute) if n >= 2
// and one single generation otherwise, as in rule30_skip2_step_n.
state_t rule30_skip4_step_n(const state_t &s, uint64_t n) {
  uint64_t a, b, c;
  pack_state(s, a, b, c);

  for (; n >= 4; n -= 4) {
    a = skip2_word(skip2_word(a));
    b = skip2_word(skip2_word(b));
    c = skip2_word(skip2_word(c));

    // reconstitute once per four generations. this revalidates the low 16
    // bits of a and b (only the low 8 were stale).
    a &= 0xffff'ffff'ffff'0000llu;
    a |= b >> 48;
    b &= 0xffff'ffff'ffff'0000llu;
    b |= c >> 48;
  }

  if (n >= 2) {
    a = skip2_word(a);
    b = skip2_word(b);
    c = skip2_word(c);

    // reconstitute. this revalidates the low 16 bits of a and b.
    a &= 0xffff'ffff'ffff'0000llu;
    a |= b >> 48;
    b &= 0xffff'ffff'ffff'0000llu;
    b |= c >> 48;
    n -= 2; // the skip above consumed two generations; 0 or 1 remain.
  }

  // step the remaining generation (if any) one at a time.
  for (; n; --n) {
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
  }

  return convert_state(a, b, c);
}

// advance the least significant 128 bits of the state by n generations using
// GCC's 128-bit integer. s[1..4] are converted to a __uint128_t (s[1] the most
// significant word, matching state_t's big-endian word order), stepped with
// x ^= (x << 1) | (x << 2), and converted back. the most significant word s[0]
// is not part of the 128-bit state and is passed through unchanged.
state_t rule30_128_step_n(const state_t &s, uint64_t n) {
  __uint128_t x = static_cast<__uint128_t>(s[1]) << 96
                | static_cast<__uint128_t>(s[2]) << 64
                | static_cast<__uint128_t>(s[3]) << 32
                | s[4];

  for (; n; --n)
    x ^= (x << 1) | (x << 2);

  state_t r = s;
  r[4] = static_cast<uint32_t>(x);
  r[3] = static_cast<uint32_t>(x >> 32);
  r[2] = static_cast<uint32_t>(x >> 64);
  r[1] = static_cast<uint32_t>(x >> 96);
  return r;
}


__m256i __attribute__((noinline)) eval_to_vector(const state_t &s) {
  return _mm256_setr_epi32(static_cast<int32_t>(s[1]), static_cast<int32_t>(s[0]),
                           static_cast<int32_t>(s[2]), static_cast<int32_t>(s[1]),
                           static_cast<int32_t>(s[3]), static_cast<int32_t>(s[2]),
                           static_cast<int32_t>(s[4]), static_cast<int32_t>(s[3]));
}


sse_state eval_to_sse(const state_t &s) {
  return sse_state{_mm_setr_epi32(static_cast<int32_t>(s[1]), static_cast<int32_t>(s[0]),
                                  static_cast<int32_t>(s[2]), static_cast<int32_t>(s[1])),
                   _mm_setr_epi32(static_cast<int32_t>(s[3]), static_cast<int32_t>(s[2]),
                                  static_cast<int32_t>(s[4]), static_cast<int32_t>(s[3]))};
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

// four generations in one direct formula from x1..x8, the bitshifts of x.
// writing d_s = x_s ^ x_{s+1} and F_s = ~(x_s ^ x_{s+1}) & (x_{s+2} | x_{s+3})
// for s = 1..5 (the two-generation flip of the window starting at x_s), the
// row after two generations is y_k = x_k ^ F_{k+1} for k = 1..4, and the
// second two-generation flip is ~(y_1 ^ y_2) & (y_3 | y_4). the result is
// x ^ F_1 ^ (second flip). each F_s and the second flip is computed with one
// _mm256_ternarylogic_epi64; the d_s, y_k and final combination use plain
// xors.
static inline __m256i skip4(__m256i x) {
  const __m256i x1 = _mm256_add_epi64(x, x);
  const __m256i x2 = _mm256_slli_epi64(x, 2);
  const __m256i x3 = _mm256_slli_epi64(x, 3);
  const __m256i x4 = _mm256_slli_epi64(x, 4);
  const __m256i x5 = _mm256_slli_epi64(x, 5);
  const __m256i x6 = _mm256_slli_epi64(x, 6);
  const __m256i x7 = _mm256_slli_epi64(x, 7);
  const __m256i x8 = _mm256_slli_epi64(x, 8);

  // ternary functions, indexed by A | B << 1 | C << 2:
  //   xor_abc: A ^ B ^ C          flip_a: ~A & (B | C)
  static constexpr int xor_abc = _MM_TERNLOG_A ^ _MM_TERNLOG_B ^ _MM_TERNLOG_C;
  static constexpr int flip_a = ~_MM_TERNLOG_A & (_MM_TERNLOG_B | _MM_TERNLOG_C);

  // d_s = x_s ^ x_{s+1}
  const __m256i d1 = _mm256_xor_epi64(x1, x2);
  const __m256i d2 = _mm256_xor_epi64(x2, x3);
  const __m256i d3 = _mm256_xor_epi64(x3, x4);
  const __m256i d4 = _mm256_xor_epi64(x4, x5);
  const __m256i d5 = _mm256_xor_epi64(x5, x6);

  // F_s = ~d_s & (x_{s+2} | x_{s+3})
  const __m256i f1 = _mm256_ternarylogic_epi64(d1, x3, x4, flip_a);
  const __m256i f2 = _mm256_ternarylogic_epi64(d2, x4, x5, flip_a);
  const __m256i f3 = _mm256_ternarylogic_epi64(d3, x5, x6, flip_a);
  const __m256i f4 = _mm256_ternarylogic_epi64(d4, x6, x7, flip_a);
  const __m256i f5 = _mm256_ternarylogic_epi64(d5, x7, x8, flip_a);

  // second-stage flip: y_1 ^ y_2 = d_1 ^ (F_2 ^ F_3), y_3 = x_3 ^ F_4,
  // y_4 = x_4 ^ F_5, and the flip is ~(y_1 ^ y_2) & (y_3 | y_4).
  const __m256i a = _mm256_ternarylogic_epi64(d1, f2, f3, xor_abc);
  const __m256i y3 = _mm256_xor_si256(x3, f4);
  const __m256i y4 = _mm256_xor_si256(x4, f5);
  const __m256i flip2 = _mm256_ternarylogic_epi64(a, y3, y4, flip_a);

  return _mm256_ternarylogic_epi64(x, f1, flip2, xor_abc);
}

// advance the AVX512 state by n generations (n need not be a multiple of 4
// or 16): the remainder mod 16 is handled with skip4 blocks plus a skip2 /
// single-step tail and one reconstitute shuffle, then each whole
// 16-generation block runs four skip4 blocks followed by one shuffle.
__m256i rule30_avx512_skip4_step_n(__m256i x, uint64_t n) {
  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);

  // remainder chains, falling through by decreasing block size: each
  // chain ends in one reconstitute shuffle (case 0 needs none; the
  // 16-generation blocks below handle their own shuffles).
  switch (n & 15) {
  case 13:
    x = skip4(x);
    [[fallthrough]];
  case 9:
    x = skip4(x);
    [[fallthrough]];
  case 5:
    x = skip4(x);
    [[fallthrough]];
  case 1:
    x = rule30_avx512_step(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
    break;
  case 15:
    x = skip4(x);
    [[fallthrough]];
  case 11:
    x = skip4(x);
    [[fallthrough]];
  case 7:
    x = skip4(x);
    [[fallthrough]];
  case 3:
    x = skip2(x);
    x = rule30_avx512_step(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
    break;
  case 14:
    x = skip4(x);
    [[fallthrough]];
  case 10:
    x = skip4(x);
    [[fallthrough]];
  case 6:
    x = skip4(x);
    [[fallthrough]];
  case 2:
    x = skip2(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
    break;
  case 12:
    x = skip4(x);
    [[fallthrough]];
  case 8:
    x = skip4(x);
    [[fallthrough]];
  case 4:
    x = skip4(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
    break;
  case 0:
    break;
  }

  n >>= 4;
  while (n--) {
    x = skip4(x);
    x = skip4(x);
    x = skip4(x);
    x = skip4(x);
    x = _mm256_permutevar8x32_epi32(x, shuffle);
  }
  return x;
}
