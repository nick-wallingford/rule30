#include "rule30.hpp"
#include <bit>
#include <charconv>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <print>
#include <string>

// ---------------------------------------------------------------------------
// scalar kernels
//
// The canonical 160-bit state is std::array<uint32_t, 5>. The scalar search
// loop, however, keeps its working state as three uint64_t words (a, b, c):
// the reconstituted state needs 192 bits of storage (the lower 16 bits of a
// and b are revalidated each block but are not part of the 160-bit saved
// state), so the array form is only used at the report/save boundaries.
//
// rule30_step / rule30_step_n below are pure 160-bit cellular-automaton
// kernels over the array form. They reproduce the AVX2/AVX512 lane kernels
// bit-for-bit (same rule, same zero-filled boundaries beyond cell 159), so the
// unit tests can cross-check the scalar and vector step_n results against each
// other. The hot search loop in rule30_scalar() still steps a, b, c directly to
// stay bit-identical to the historical output (the original steps three
// independent 64-bit words).
// ---------------------------------------------------------------------------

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

// advance the array state by n generations, using the same three-word
// (a, b, c) representation and row-update / reconstitute logic as the scalar
// search loop in rule30_scalar(). the state is packed into three overlapping
// 64-bit words - a holds cells 0-63, b cells 48-111 and c cells 96-159, so
// adjacent words share 16 bits - stepped in blocks of 8 generations with the
// search loop's reconstitute after each block, then the remaining generations
// are stepped one at a time and the words are converted back with convert_state.
//
// any 160-bit state packs into an in-sync (a, b, c): the shared 16 bits of a
// and b both come from the low half of s[1], and the shared 16 bits of b and c
// both come from the high half of s[3]. the reconstitute then keeps the words
// consistent across blocks, so the result matches the vector kernels for any
// input state and any n.
state_t rule30_step_n(const state_t &s, uint64_t n) {
  // pack the 160-bit state into the three overlapping words.
  uint64_t a, b, c;
  pack_state(s, a, b, c);

  // step whole 8-generation blocks, reconstituting after each block exactly as
  // the scalar search loop does.
  for (; n >= 8; n -= 8) {
    // update. this invalidates the lower 16 bits of a and b.
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;

    // reconstitute. this revalidates the lower 16 bits of a and b.
    a &= 0xffff'ffff'ffff'0000llu;
    a |= b >> 48;
    b &= 0xffff'ffff'ffff'0000llu;
    b |= c >> 48;
  }

  // step the remaining generations (fewer than 8) one at a time.
  for (; n; --n) {
    a ^= a << 1 | a << 2;
    b ^= b << 1 | b << 2;
    c ^= c << 1 | c << 2;
  }

  return convert_state(a, b, c);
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

static void report(const state_t &s, uint64_t i) {
  uint64_t a, b, c;
  pack_state(s, a, b, c);
  int n;
  b >>= 16;
  a >>= 16;
  if (c != 0xffff'ffff'ffff'ffffllu)
    n = std::countr_one(c);
  else if (b != 0xffff'ffff'ffffllu)
    n = std::countr_one(b) + 64;
  else
    n = std::countr_one(a) + 64 + 48;

  std::print("{:>4}{:>4} {:012x} {:012x} {:016x}\n", std::countr_one(i), n, a, b, c);
  std::cout.flush();
  if (!std::cout)
    std::terminate();
}

state_t convert_state(uint64_t a, uint64_t b, uint64_t c) {
  state_t retval;
  retval[4] = static_cast<uint32_t>(c);
  retval[3] = static_cast<uint32_t>(c >> 32);
  retval[2] = static_cast<uint32_t>(b >> 16);
  retval[1] = static_cast<uint32_t>(b >> 48) | static_cast<uint32_t>(a & 0xffff'0000);
  retval[0] = static_cast<uint32_t>(a >> 32);
  return retval;
}

uint32_t string_to_hex(std::string_view s) {
  uint32_t r = 0;
  for (const auto c : s) {
    r <<= 4;
    if ('0' <= c && c <= '9')
      r |= c - '0';
    else if ('a' <= c && c <= 'f')
      r |= 10 + c - 'a';
    else if ('A' <= c && c <= 'F')
      r |= 10 + c - 'A';
    else {
      std::println("not a hex string: {}", s);
      std::cout.flush();
      std::terminate();
    }
  }
  return r;
}

checkpoint_file read_checkpoint_file(const std::filesystem::path &p) {
  std::ifstream file{p};

  // parse every "<index> <40-hex state>" line into a map sorted by index, so an
  // out-of-order file is still processed in increasing index order.
  checkpoint_file result{};
  auto &entries = result.entries;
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

    const std::string state = line.substr(line.size() - 40);
    for (const char c : state)
      if (!(('0' <= c && c <= '9') || ('a' <= c && c <= 'f') || ('A' <= c && c <= 'F'))) {
        std::println("invalid line: {}", line);
        std::cout.flush();
        std::terminate();
      }
    // a repeated index is fine when it carries the same state; only a
    // conflicting state for an index already seen is an error.
    const auto [it, inserted] = entries.emplace(x, state);
    if (!inserted && it->second != state) {
      std::println("conflicting states for checkpoint index: {}", x);
      std::cout.flush();
      std::terminate();
    }
  }

  if (entries.empty()) {
    std::println("empty file");
    std::cout.flush();
    std::terminate();
  }

  // the interval is fixed by the first gap between consecutive indices; every
  // later gap must agree. gaps are index+1 and must be a power of two.
  constexpr uint64_t not_detected = std::numeric_limits<uint64_t>::max();
  uint64_t detected = not_detected;
  uint64_t prev = 0;
  bool have_first = false;
  for (const auto &[x, s] : entries) {
    if (have_first) {
      const uint64_t gap = x - prev;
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
    prev = x;
    have_first = true;
  }

  if (detected == not_detected) {
    std::println("cannot detect interval: file needs at least two entries.");
    std::cout.flush();
    std::terminate();
  }
  result.interval = detected;
  return result;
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

void rule30_128() {
  std::println("Performing 128 bit integer version");
  // state size is 128 bits.
  // all bits of both elements are always valid.

  uint64_t a = 0, b = 1;
  for (uint64_t i = 0;;) {
    const uint64_t next = i + 1;
    if (!(i & next)) {
      std::print("{:>4}{:>4} {:016x} {:016x}\n", std::countr_one(i),
                 b == 0xffff'ffff'ffff'ffffllu ? std::countr_one(a) + 64 : std::countr_one(b), a, b);
      std::cout.flush();
      if (!std::cout)
        std::terminate();
    }
// second one uses two shld instructions and one or instruction.
// first one uses four shift instructions and 3 or instructions.
// on my machine shld is very slow. ymmv.
#if 1
    a ^= a << 1 | a << 2 | b >> 63 | b >> 62;
#else
    a ^= (a << 1 | b >> 63) | (a << 2 | b >> 62);
#endif
    b ^= b << 1 | b << 2;
    i = next;
  }
}

void rule30_scalar(save_state ss_func, uint64_t interval) {
  std::println("Performing scalar version");
  // state size is 160 bits. the search starts from a single live cell (cell
  // 159), i.e. the state_t {0, 0, 0, 0, 1}, and steps it with rule30_step_n.
  state_t s{0, 0, 0, 0, 1};

  // report the first few generations. the report points are 0, 1, 3 and 7, so
  // step 1, 2 and 4 generations between them.
  report(s, 0);
  s = rule30_step_n(s, 1);
  report(s, 1);
  s = rule30_step_n(s, 2);
  report(s, 3);
  s = rule30_step_n(s, 4);
  report(s, 7);

  const uint64_t stride = interval + 1;
  for (uint64_t i = 7;;) {
    // step exactly to the next report or save index. report points are 2^k - 1
    // and save points are where (i + 1) is a multiple of the checkpoint stride.
    const uint64_t rep = next_report_index(i);
    const uint64_t sav = ss_func ? next_save_index(i, stride) : UINT64_MAX;
    const uint64_t target = rep < sav ? rep : sav;

    s = rule30_step_n(s, target - i);
    i = target;

    if (i == sav)
      ss_func(i, s);
    if (i == rep)
      report(s, i);
  }
}