#include "rule30.hpp"
#include "rule30_test_kernels.hpp"
#include <fcntl.h>
#include <gtest/gtest.h>
#include <gtest/gtest-death-test.h>
#include <unistd.h>
#include <array>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

namespace {

// capture everything written to standard output by fn between here and there.
// std::print writes through the C stdio layer while std::cout writes through
// the C++ stream layer, so swapping std::cout's streambuf alone is not enough;
// we redirect the underlying file descriptor instead, which captures both.
template <typename F>
std::string capture_stdout(F &&fn) {
  std::fflush(stdout);
  std::string tmp = (std::filesystem::temp_directory_path() / "rule30_capture.txt").string();
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0)
    return {};
  const int saved = ::dup(STDOUT_FILENO);
  ::dup2(fd, STDOUT_FILENO);
  ::close(fd);
  {
    fn();
    std::cout.flush();
    std::fflush(stdout);
  }
  ::dup2(saved, STDOUT_FILENO);
  ::close(saved);

  std::string captured;
  std::ifstream in{tmp};
  captured.assign(std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{});
  std::filesystem::remove(tmp);
  return captured;
}

const state_t kInitialState{0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u};

} // namespace

// ---------------------------------------------------------------------------
// scalar array kernels
// ---------------------------------------------------------------------------

TEST(ScalarKernels, InitialStateSteps) {
  // rule 30 from a single live cell: the low word fills with the classic
  // rule-30 pattern for the first few generations.
  state_t s = kInitialState;
  EXPECT_EQ(s[4], 0x00000001u);

  s = rule30_step(s);
  EXPECT_EQ(s, (state_t{0, 0, 0, 0, 0x00000007u}));

  s = rule30_step(s);
  EXPECT_EQ(s, (state_t{0, 0, 0, 0, 0x00000019u}));

  s = rule30_step(s);
  EXPECT_EQ(s, (state_t{0, 0, 0, 0, 0x0000006fu}));
}

TEST(ScalarKernels, StepNMatchesRepeatedStep) {
  state_t a = kInitialState;
  state_t b = kInitialState;
  state_t c = kInitialState;
  for (int i = 0; i < 40; ++i) {
    a = rule30_step(a);
    b = rule30_step_n(b, 1);
    c = rule30_128_step_n(c, 1);
    EXPECT_EQ(a, b) << "generation " << i;
    // the 128-bit kernel only steps the least significant 128 bits (s[1..4]);
    // s[0] is passed through, so compare just those words.
    EXPECT_EQ(a[1], c[1]) << "generation " << i;
    EXPECT_EQ(a[2], c[2]) << "generation " << i;
    EXPECT_EQ(a[3], c[3]) << "generation " << i;
    EXPECT_EQ(a[4], c[4]) << "generation " << i;
  }
  // step_n(0) is the identity.
  EXPECT_EQ(rule30_step_n(kInitialState, 0), kInitialState);
  EXPECT_EQ(rule30_128_step_n(kInitialState, 0), kInitialState);
  // step_n(8) == eight single steps.
  EXPECT_EQ(rule30_step_n(kInitialState, 8), rule30_step_n(rule30_step_n(kInitialState, 4), 4));
  EXPECT_EQ(rule30_128_step_n(kInitialState, 8), rule30_128_step_n(rule30_128_step_n(kInitialState, 4), 4));
}

TEST(ScalarKernels, StepIsDeterministic) {
  // stepping two identical copies the same number of times must agree.
  state_t a = kInitialState;
  state_t b = kInitialState;
  for (int i = 0; i < 100; ++i) {
    a = rule30_step(a);
    b = rule30_step(b);
  }
  EXPECT_EQ(a, b);
}

// ---------------------------------------------------------------------------
// skip2 kernel (two-generation closed form)
// ---------------------------------------------------------------------------

TEST(Skip2Kernels, MatchesRepeatedStep) {
  // a skip of 2 must equal two single steps, and step_n(2k+1) one more step.
  state_t s = kInitialState;
  EXPECT_EQ(rule30_skip2_step_n(s, 0), s);
  EXPECT_EQ(rule30_skip2_step_n(s, 1), rule30_step(s));
  EXPECT_EQ(rule30_skip2_step_n(s, 2), rule30_step(rule30_step(s)));
  EXPECT_EQ(rule30_skip2_step_n(s, 3), rule30_step(rule30_step(rule30_step(s))));
  EXPECT_EQ(rule30_skip2_step_n(s, 7), rule30_step_n(s, 7));
  // known values from the single-seed start.
  EXPECT_EQ(rule30_skip2_step_n(s, 2), (state_t{0, 0, 0, 0, 0x00000019u}));
  EXPECT_EQ(rule30_skip2_step_n(s, 4), (state_t{0, 0, 0, 0, 0x00000191u}));
}

TEST(Skip2Kernels, MatchesStepNForRandomStates) {
  std::mt19937 rng(4242);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  for (int trial = 0; trial < 8; ++trial) {
    state_t s;
    for (auto &w : s)
      w = word(rng);
    const __m256i v = eval_to_vector(s);
    for (unsigned n = 0; n <= 130; ++n) {
      EXPECT_EQ(rule30_skip2_step_n(s, n), rule30_step_n(s, n)) << "trial " << trial << " n = " << n;
      EXPECT_EQ(rule30_skip2_step_n(s, n), convert_state(rule30_avx2_step_n(v, n)))
          << "trial " << trial << " n = " << n;
      EXPECT_EQ(rule30_skip2_step_n(s, n), convert_state(rule30_avx512_step_n(v, n)))
          << "trial " << trial << " n = " << n;
    }
  }
}

TEST(Skip2Kernels, SplitsAcrossBlocks) {
  // skipping in pieces must compose: 2k steps then 2m+1 steps.
  std::mt19937 rng(99);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  state_t s;
  for (auto &w : s)
    w = word(rng);
  for (unsigned k : {0u, 1u, 2u, 17u, 50u}) {
    for (unsigned m : {0u, 1u, 3u, 20u}) {
      EXPECT_EQ(rule30_skip2_step_n(rule30_skip2_step_n(s, 2 * k), 2 * m + 1),
                rule30_step_n(s, 2 * k + 2 * m + 1))
          << "k = " << k << " m = " << m;
    }
  }
}

// ---------------------------------------------------------------------------
// skip4 kernel (two chained two-generation skips, one reconstitute)
// ---------------------------------------------------------------------------

TEST(Skip4Kernels, MatchesRepeatedStep) {
  state_t s = kInitialState;
  EXPECT_EQ(rule30_skip4_step_n(s, 0), s);
  EXPECT_EQ(rule30_skip4_step_n(s, 1), rule30_step(s));
  EXPECT_EQ(rule30_skip4_step_n(s, 2), rule30_step(rule30_step(s)));
  EXPECT_EQ(rule30_skip4_step_n(s, 3), rule30_step(rule30_step(rule30_step(s))));
  EXPECT_EQ(rule30_skip4_step_n(s, 4), rule30_step_n(s, 4));
  EXPECT_EQ(rule30_skip4_step_n(s, 5), rule30_step_n(s, 5));
  EXPECT_EQ(rule30_skip4_step_n(s, 8), rule30_step_n(s, 8));
  // known values from the single-seed start.
  EXPECT_EQ(rule30_skip4_step_n(s, 4), (state_t{0, 0, 0, 0, 0x00000191u}));
  EXPECT_EQ(rule30_skip4_step_n(s, 8), (state_t{0, 0, 0, 0, 0x000191c1u}));
}

TEST(Skip4Kernels, MatchesStepNAndSkip2ForRandomStates) {
  std::mt19937 rng(777);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  for (int trial = 0; trial < 8; ++trial) {
    state_t s;
    for (auto &w : s)
      w = word(rng);
    const __m256i v = eval_to_vector(s);
    for (unsigned n = 0; n <= 132; ++n) {
      EXPECT_EQ(rule30_skip4_step_n(s, n), rule30_step_n(s, n)) << "trial " << trial << " n = " << n;
      EXPECT_EQ(rule30_skip4_step_n(s, n), rule30_skip2_step_n(s, n)) << "trial " << trial << " n = " << n;
      EXPECT_EQ(rule30_skip4_step_n(s, n), convert_state(rule30_avx512_step_n(v, n)))
          << "trial " << trial << " n = " << n;
    }
  }
}

TEST(Skip4Kernels, SplitsAcrossBlocks) {
  std::mt19937 rng(31337);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  state_t s;
  for (auto &w : s)
    w = word(rng);
  for (unsigned k : {0u, 1u, 3u, 25u}) {
    for (unsigned r : {0u, 1u, 2u, 3u, 5u, 9u}) {
      EXPECT_EQ(rule30_skip4_step_n(rule30_skip4_step_n(s, 4 * k), r), rule30_step_n(s, 4 * k + r))
          << "k = " << k << " r = " << r;
    }
  }
}

// ---------------------------------------------------------------------------
// conversions
// ---------------------------------------------------------------------------

TEST(ConvertState, ScalarTripleRoundTrip) {
  // convert_state(a, b, c) packs the three 64-bit words into the array form.
  const uint64_t a = 0xdead'beef'cafe'babeull;
  const uint64_t b = 0x1234'5678'9abc'def0ull;
  const uint64_t c = 0x0f'ed'cb'a9'87'65'43'21ull;
  const state_t s = convert_state(a, b, c);
  EXPECT_EQ(s[0], static_cast<uint32_t>(a >> 32));
  EXPECT_EQ(s[4], static_cast<uint32_t>(c));
  EXPECT_EQ(s[3], static_cast<uint32_t>(c >> 32));
}

TEST(ConvertState, InitialStatePacksCorrectly) {
  // a = 0, b = 0, c = 1 is the canonical initial state.
  const state_t s = convert_state(0, 0, 1);
  EXPECT_EQ(s, (state_t{0, 0, 0, 0, 1}));
}

TEST(ConvertState, Avx2VectorRoundTrip) {
  // eval_to_vector(state_t) and convert_state(__m256i) are inverses on the
  // valid bits.
  const state_t s{0x0f'ed'cb'a9u, 0x87'65'43'21u, 0xdead'beefu, 0xcafe'babeu, 0x1234'5678u};
  const __m256i v = eval_to_vector(s);
  const state_t back = convert_state(v);
  EXPECT_EQ(back, s);
}

TEST(ConvertState, EvalToVectorFromHexMatchesArrayForm) {
  const char *hex = "0000000000000000000000000000000000000001";
  const __m256i v = eval_to_vector(hex);
  const state_t s = convert_state(v);
  EXPECT_EQ(s, (state_t{0, 0, 0, 0, 1}));

  const char *hex2 = "ffffffffffffffffffffffffffffffffffffffff";
  const state_t s2 = convert_state(eval_to_vector(hex2));
  EXPECT_EQ(s2, (state_t{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}));
}

TEST(StringToHex, ParsesAllDigits) {
  EXPECT_EQ(string_to_hex("0"), 0u);
  EXPECT_EQ(string_to_hex("f"), 15u);
  EXPECT_EQ(string_to_hex("F"), 15u);
  EXPECT_EQ(string_to_hex("a"), 10u);
  EXPECT_EQ(string_to_hex("deadbeef"), 0xdeadbeefu);
  EXPECT_EQ(string_to_hex("DEADBEEF"), 0xdeadbeefu);
  EXPECT_EQ(string_to_hex("00000001"), 1u);
}

// ---------------------------------------------------------------------------
// AVX2 kernels
// ---------------------------------------------------------------------------

TEST(Avx2Kernels, StepMatchesKnownLanes) {
  __m256i x = _mm256_setr_epi64x(0, 0, 0, 1);
  std::array<int32_t, 8> lanes;

  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 1); // the live cell sits in the low lane

  x = rule30_avx2_step(x);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 0x7);

  x = rule30_avx2_step_n(x, 14); // total 15 generations
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], static_cast<int32_t>(0x6f34be7f));
}

TEST(Avx2Kernels, StepNAvx512Equivalent) {
  // the AVX2 and AVX512 single-generation kernels implement the same rule.
  __m256i a = _mm256_setr_epi64x(0x1234'5678'9abc'def0ll, 0, 0, 1);
  __m256i b = a;
  a = rule30_avx2_step(a);
  b = rule30_avx512_step(b);
  std::array<int32_t, 8> ra, rb;
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(ra.data()), a);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(rb.data()), b);
  EXPECT_EQ(ra, rb);
}

TEST(Avx2Kernels, BlockEqualsStepsPlusShuffle) {
  // rule30_avx2_step_n's whole-block path runs 16 plain steps followed by the
  // reconstitute shuffle, so a 16-generation advance equals 16 steps + one
  // shuffle.
  __m256i y = _mm256_setr_epi64x(0, 0, 0, 1);
  const __m256i block = rule30_avx2_step_n(y, 16);

  __m256i manual = y;
  for (int k = 0; k < 16; k++)
    manual = rule30_avx2_step(manual); // 16 plain steps
  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);
  manual = _mm256_permutevar8x32_epi32(manual, shuffle);

  std::array<int32_t, 8> r1, r2;
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(r1.data()), block);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(r2.data()), manual);
  EXPECT_EQ(r1, r2);
}

TEST(Avx2Kernels, BlockIsStepsPlusReconstitute) {
  // rule30_avx2_step_n(x, n) follows every 16 generations with one reconstitute
  // shuffle, so a 32-generation advance equals 32 steps with a shuffle after
  // the first 16 and after the second 16 (two shuffles total, one per 16-block).
  __m256i y = _mm256_setr_epi64x(0, 0, 0, 1);
  const __m256i once = rule30_avx2_step_n(y, 32);

  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);
  __m256i manual = y;
  for (int k = 0; k < 16; k++)
    manual = rule30_avx2_step(manual); // 16 plain steps
  manual = _mm256_permutevar8x32_epi32(manual, shuffle); // reconstitute at 16
  for (int k = 0; k < 16; k++)
    manual = rule30_avx2_step(manual); // 16 more plain steps
  manual = _mm256_permutevar8x32_epi32(manual, shuffle); // reconstitute at 32

  std::array<int32_t, 8> r1, r2;
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(r1.data()), once);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(r2.data()), manual);
  EXPECT_EQ(r1, r2);
}

// ---------------------------------------------------------------------------
// SSE kernels (pair of __m128i)
// ---------------------------------------------------------------------------

namespace {

// hex form of a state, for certify_* attested_state inputs.
std::string state_hex(const state_t &s) {
  return std::format("{:08x}{:08x}{:08x}{:08x}{:08x}", s[0], s[1], s[2], s[3], s[4]);
}

} // namespace

TEST(SseKernels, EvalToSseRoundTrip) {
  // eval_to_sse(state_t) and convert_state(sse_state) are inverses.
  const state_t s{0x0f'ed'cb'a9u, 0x87'65'43'21u, 0xdead'beefu, 0xcafe'babeu, 0x1234'5678u};
  EXPECT_EQ(convert_state(eval_to_sse(s)), s);
  const char *hex = "0000000000000000000000000000000000000001";
  EXPECT_EQ(convert_state(eval_to_sse(hex)), (state_t{0, 0, 0, 0, 1}));
  const char *all = "ffffffffffffffffffffffffffffffffffffffff";
  EXPECT_EQ(convert_state(eval_to_sse(all)),
            (state_t{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}));
}

TEST(SseKernels, StepMatchesKnownValues) {
  const sse_state x = eval_to_sse(kInitialState);
  EXPECT_EQ(convert_state(rule30_sse_step(x))[4], 0x7u);

  const sse_state x15 = rule30_sse_step_n(x, 15);
  EXPECT_EQ(convert_state(x15)[4], static_cast<uint32_t>(0x6f34be7fu));

  // step_n(0) is the identity.
  EXPECT_EQ(convert_state(rule30_sse_step_n(x, 0)), kInitialState);
}

TEST(SseKernels, ConvergesToAvx512AndScalar) {
  // random states, every n in [0, 200]: the SSE kernel must agree with the
  // AVX512, AVX2 and scalar kernels (covers all residues mod 16 and
  // several 16-generation blocks).
  std::mt19937 rng(12345);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  for (int trial = 0; trial < 8; ++trial) {
    state_t s;
    for (auto &w : s)
      w = word(rng);
    const sse_state x = eval_to_sse(s);
    const __m256i v = eval_to_vector(s);
    for (unsigned n = 0; n <= 200; ++n) {
      const state_t got = convert_state(rule30_sse_step_n(x, n));
      EXPECT_EQ(got, convert_state(rule30_avx512_step_n(v, n))) << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, convert_state(rule30_avx2_step_n(v, n))) << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, rule30_step_n(s, n)) << "trial " << trial << " n = " << n;
    }
  }
}

TEST(SseKernels, MatchesRepeatedStep) {
  // n <= 16: n single steps (valid bits only, via convert_state); the
  // duplicate lanes are not reconstituted until the 16-block shuffle.
  std::mt19937 rng(7);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  state_t s;
  for (auto &w : s)
    w = word(rng);
  const sse_state x = eval_to_sse(s);
  for (unsigned n = 0; n <= 16; ++n) {
    sse_state manual = x;
    for (unsigned k = 0; k < n; ++k)
      manual = rule30_sse_step(manual);
    EXPECT_EQ(convert_state(rule30_sse_step_n(x, n)), convert_state(manual)) << "n = " << n;
  }
  // n > 16: a single rule30_avx512_step_n call as the lane-wise reference
  // (chunked calls leave duplicate lanes stale).
  for (unsigned n = 17; n <= 40; ++n)
    EXPECT_EQ(convert_state(rule30_sse_step_n(x, n)), convert_state(rule30_avx512_step_n(eval_to_vector(s), n)))
        << "n = " << n;
}

TEST(SseKernels, SplitsAcrossBlocks) {
  std::mt19937 rng(99);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  state_t s;
  for (auto &w : s)
    w = word(rng);
  const sse_state x = eval_to_sse(s);
  for (unsigned a : {0u, 1u, 2u, 15u, 16u, 17u, 33u, 47u}) {
    for (unsigned b : {0u, 1u, 2u, 14u, 16u, 31u}) {
      EXPECT_EQ(convert_state(rule30_sse_step_n(rule30_sse_step_n(x, a), b)),
                convert_state(rule30_avx512_step_n(eval_to_vector(s), a + b)))
          << "a = " << a << " b = " << b;
    }
  }
}

TEST(SseKernels, ConvergesForEdgeStates) {
  const state_t states[] = {
      state_t{0, 0, 0, 0, 0},
      state_t{0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu},
      state_t{0x5555'5555u, 0xaaaa'aaaau, 0x5555'5555u, 0xaaaa'aaaau, 0x5555'5555u},
      state_t{0xffff'ffffu, 0, 0, 0, 0},
      state_t{0, 0xffff'ffffu, 0, 0, 0},
      state_t{0, 0, 0xffff'ffffu, 0, 0},
      state_t{0, 0, 0, 0xffff'ffffu, 0},
      state_t{0, 0, 0, 0, 0xffff'ffffu},
      state_t{0, 0, 0, 0, 1},
  };
  for (const state_t &s : states) {
    const sse_state x = eval_to_sse(s);
    for (unsigned n = 0; n <= 80; ++n) {
      EXPECT_EQ(convert_state(rule30_sse_step_n(x, n)), rule30_step_n(s, n)) << "n = " << n;
      EXPECT_EQ(convert_state(rule30_sse_step_n(x, n)),
                convert_state(rule30_avx512_step_n(eval_to_vector(s), n)))
          << "n = " << n;
    }
  }
}

TEST(SseKernels, CertifySseVerifiesInterval7) {
  // interval + 1 = 8 exercises the remainder path in certify_sse.
  const state_t begin{0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu};
  const std::string begin_hex = state_hex(begin);
  const std::string end_hex = state_hex(rule30_step_n(begin, 8));
  std::array<attested_state, 4> states{};
  for (auto &s : states)
    s = std::make_tuple(8u, std::string_view{begin_hex}, std::string_view{end_hex});
  certify_sse(states.data(), 7);
}

TEST(SseKernels, CertifySseVerifiesInterval15) {
  const state_t begin{0xdead'beefu, 0x1234'5678u, 0x9abc'def0u, 0x5555'5555u, 0xaaaa'aaaau};
  const std::string begin_hex = state_hex(begin);
  const std::string end_hex = state_hex(rule30_step_n(begin, 16));
  std::array<attested_state, 4> states{};
  for (auto &s : states)
    s = std::make_tuple(16u, std::string_view{begin_hex}, std::string_view{end_hex});
  certify_sse(states.data(), 15);
}

// ---------------------------------------------------------------------------
// AVX512 kernels
// ---------------------------------------------------------------------------

TEST(Avx512Kernels, StepMatchesKnownLanes) {
  __m256i x = _mm256_setr_epi64x(0, 0, 0, 1);
  std::array<int32_t, 8> lanes;
  x = rule30_avx512_step(x);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 0x7);

  x = rule30_avx512_step_n(x, 14);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], static_cast<int32_t>(0x6f34be7f));
}

TEST(Avx512Kernels, BlockEqualsStepsPlusShuffle) {
  // rule30_avx512_step_n's whole-block path runs 16 plain steps followed by the
  // reconstitute shuffle, so a 16-generation advance equals 16 steps + one
  // shuffle.
  __m256i y = _mm256_setr_epi64x(0, 0, 0, 1);
  const __m256i block = rule30_avx512_step_n(y, 16);
  __m256i manual = y;
  for (int k = 0; k < 16; k++)
    manual = rule30_avx512_step(manual);
  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);
  manual = _mm256_permutevar8x32_epi32(manual, shuffle);
  std::array<int32_t, 8> r1, r2;
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(r1.data()), block);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(r2.data()), manual);
  EXPECT_EQ(r1, r2);
}

// ---------------------------------------------------------------------------
// AVX512 skip2 kernel (two-generation closed form, 16-generation blocks)
// ---------------------------------------------------------------------------

namespace {

// lane-wise equality for two __m256i values: both step_n variants reconstitute
// with the same shuffle, so a correct skip2 advance must match step_n in
// every lane, not only on the valid 160 bits.
bool lanes_equal(__m256i a, __m256i b) {
  std::array<int32_t, 8> ra, rb;
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(ra.data()), a);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(rb.data()), b);
  return ra == rb;
}

} // namespace

TEST(Avx512Skip2Kernels, StepMatchesKnownLanes) {
  __m256i x = _mm256_setr_epi64x(0, 0, 0, 1);
  std::array<int32_t, 8> lanes;

  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 1); // the live cell sits in the low lane

  x = rule30_avx512_skip2_step_n(x, 1); // odd remainder: skip2 chain + 1 step
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 0x7);

  x = rule30_avx512_skip2_step_n(x, 1); // total 2 generations
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 0x19);

  x = rule30_avx512_skip2_step_n(x, 1); // total 3 generations
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 0x6f);

  x = rule30_avx512_skip2_step_n(x, 12); // total 15 generations
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], static_cast<int32_t>(0x6f34be7f));

  x = rule30_avx512_skip2_step_n(x, 1); // total 16 generations: one full block
  EXPECT_TRUE(lanes_equal(x, rule30_avx512_step_n(_mm256_setr_epi64x(0, 0, 0, 1), 16)));
}

TEST(Avx512Skip2Kernels, IdentityForZero) {
  __m256i x = _mm256_setr_epi64x(0x1234'5678'9abc'def0ll, 0, 0, 1);
  EXPECT_TRUE(lanes_equal(rule30_avx512_skip2_step_n(x, 0), x));
  EXPECT_TRUE(lanes_equal(rule30_avx512_skip2_step_n(_mm256_setzero_si256(), 0),
                          _mm256_setzero_si256()));
}

TEST(Avx512Skip2Kernels, MatchesRepeatedStep) {
  // every n in [0, 40] (both parities, and remainders crossing the first
  // 16-generation block boundary) must equal n single steps.
  __m256i x = _mm256_setr_epi64x(0xdead'beef'cafe'babeull, 0x1234'5678'9abc'def0ull, 0x0f'ed'cb'a9'87'65'43'21ull, 1);
  // n <= 16: n bare single steps followed by one reconstitute shuffle,
  // exactly as rule30_avx512_step_n does for a single block.
  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);
  for (unsigned n = 0; n <= 16; ++n) {
    __m256i manual = x;
    for (unsigned k = 0; k < n; ++k)
      manual = rule30_avx512_step(manual);
    if (n > 0)
      manual = _mm256_permutevar8x32_epi32(manual, shuffle);
    EXPECT_TRUE(lanes_equal(rule30_avx512_skip2_step_n(x, n), manual)) << "n = " << n;
  }
  // n > 16: a single rule30_avx512_step_n call (chunked calls leave the
  // duplicate lanes stale, so they are not a lane-wise reference).
  for (unsigned n = 17; n <= 40; ++n)
    EXPECT_TRUE(lanes_equal(rule30_avx512_skip2_step_n(x, n), rule30_avx512_step_n(x, n)))
        << "n = " << n;
}

TEST(Avx512Skip2Kernels, ConvergesToStepNForRandomStates) {
  // convergence: for random 160-bit states, the skip2 kernel must agree with
  // rule30_avx512_step_n (and with the scalar and AVX2 kernels) for every n
  // in [0, 200], covering all residues mod 16 and several 16-blocks.
  std::mt19937 rng(20241220);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  for (int trial = 0; trial < 8; ++trial) {
    state_t s;
    for (auto &w : s)
      w = word(rng);
    const __m256i v = eval_to_vector(s);
    for (unsigned n = 0; n <= 200; ++n) {
      const state_t got = convert_state(rule30_avx512_skip2_step_n(v, n));
      EXPECT_EQ(got, convert_state(rule30_avx512_step_n(v, n)))
          << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, convert_state(rule30_avx2_step_n(v, n)))
          << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, rule30_step_n(s, n)) << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, rule30_skip2_step_n(s, n)) << "trial " << trial << " n = " << n;
    }
  }
}

TEST(Avx512Skip2Kernels, ConvergesForEdgeStates) {
  // structured states that stress the word boundaries and the reconstitute
  // shuffle: all zero, all ones, alternating bits, and one word set at a time.
  const state_t states[] = {
      state_t{0, 0, 0, 0, 0},
      state_t{0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu},
      state_t{0x5555'5555u, 0xaaaa'aaaau, 0x5555'5555u, 0xaaaa'aaaau, 0x5555'5555u},
      state_t{0xffff'ffffu, 0, 0, 0, 0},
      state_t{0, 0xffff'ffffu, 0, 0, 0},
      state_t{0, 0, 0xffff'ffffu, 0, 0},
      state_t{0, 0, 0, 0xffff'ffffu, 0},
      state_t{0, 0, 0, 0, 0xffff'ffffu},
      state_t{0, 0, 0, 0, 1},
  };
  for (const state_t &s : states) {
    const __m256i v = eval_to_vector(s);
    for (unsigned n = 0; n <= 80; ++n) {
      EXPECT_TRUE(lanes_equal(rule30_avx512_skip2_step_n(v, n), rule30_avx512_step_n(v, n)))
          << "n = " << n;
      EXPECT_EQ(convert_state(rule30_avx512_skip2_step_n(v, n)), rule30_step_n(s, n))
          << "n = " << n;
    }
  }
}

TEST(Avx512Skip2Kernels, SplitsAcrossBlocks) {
  // skipping in pieces must compose, including splits that land on odd
  // remainders and straddle 16-generation block boundaries.
  std::mt19937 rng(99);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  state_t s;
  for (auto &w : s)
    w = word(rng);
  const __m256i v = eval_to_vector(s);
  for (unsigned a : {0u, 1u, 2u, 3u, 15u, 16u, 17u, 33u, 47u}) {
    for (unsigned b : {0u, 1u, 2u, 3u, 14u, 16u, 31u}) {
      EXPECT_TRUE(lanes_equal(rule30_avx512_skip2_step_n(rule30_avx512_skip2_step_n(v, a), b),
                              rule30_avx512_step_n(v, a + b)))
          << "a = " << a << " b = " << b;
    }
  }
}

// ---------------------------------------------------------------------------
// AVX512 skip4 kernel (direct x1..x8 formula, 16-generation blocks)
// ---------------------------------------------------------------------------

TEST(Avx512Skip4Kernels, StepMatchesKnownLanes) {
  __m256i x = _mm256_setr_epi64x(0, 0, 0, 1);
  std::array<int32_t, 8> lanes;

  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 1); // the live cell sits in the low lane

  x = rule30_avx512_skip4_step_n(x, 4);
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], 0x191);

  x = rule30_avx512_skip4_step_n(x, 4); // total 8 generations
  _mm256_storeu_si256(reinterpret_cast<__m256i *>(lanes.data()), x);
  EXPECT_EQ(lanes[6], static_cast<int32_t>(0x191c1));

  x = rule30_avx512_skip4_step_n(x, 8); // total 16 generations: one full block
  EXPECT_TRUE(lanes_equal(x, rule30_avx512_step_n(_mm256_setr_epi64x(0, 0, 0, 1), 16)));
}

TEST(Avx512Skip4Kernels, IdentityForZero) {
  __m256i x = _mm256_setr_epi64x(0x1234'5678'9abc'def0ll, 0, 0, 1);
  EXPECT_TRUE(lanes_equal(rule30_avx512_skip4_step_n(x, 0), x));
  EXPECT_TRUE(lanes_equal(rule30_avx512_skip4_step_n(_mm256_setzero_si256(), 0),
                          _mm256_setzero_si256()));
}

TEST(Avx512Skip4Kernels, MatchesRepeatedStep) {
  // n <= 16: n bare single steps followed by one reconstitute shuffle;
  // n > 16: a single rule30_avx512_step_n call (chunked calls leave the
  // duplicate lanes stale, so they are not a lane-wise reference).
  const __m256i shuffle = _mm256_setr_epi32(3, 1, 5, 3, 7, 5, 6, 7);
  __m256i x = _mm256_setr_epi64x(0xdead'beef'cafe'babeull, 0x1234'5678'9abc'def0ull,
                                 0x0f'ed'cb'a9'87'65'43'21ull, 1);
  for (unsigned n = 0; n <= 16; ++n) {
    __m256i manual = x;
    for (unsigned k = 0; k < n; ++k)
      manual = rule30_avx512_step(manual);
    if (n > 0)
      manual = _mm256_permutevar8x32_epi32(manual, shuffle);
    EXPECT_TRUE(lanes_equal(rule30_avx512_skip4_step_n(x, n), manual)) << "n = " << n;
  }
  for (unsigned n = 17; n <= 40; ++n)
    EXPECT_TRUE(lanes_equal(rule30_avx512_skip4_step_n(x, n), rule30_avx512_step_n(x, n)))
        << "n = " << n;
}

TEST(Avx512Skip4Kernels, ConvergesToStepNForRandomStates) {
  // convergence: for random 160-bit states, the skip4 kernel must agree with
  // rule30_avx512_step_n (and with the AVX2, scalar, and AVX512 skip2
  // kernels) for every n in [0, 200], covering all residues mod 16 and
  // several 16-blocks.
  std::mt19937 rng(20241221);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  for (int trial = 0; trial < 8; ++trial) {
    state_t s;
    for (auto &w : s)
      w = word(rng);
    const __m256i v = eval_to_vector(s);
    for (unsigned n = 0; n <= 200; ++n) {
      const state_t got = convert_state(rule30_avx512_skip4_step_n(v, n));
      EXPECT_EQ(got, convert_state(rule30_avx512_step_n(v, n)))
          << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, convert_state(rule30_avx512_skip2_step_n(v, n)))
          << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, convert_state(rule30_avx2_step_n(v, n)))
          << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, rule30_step_n(s, n)) << "trial " << trial << " n = " << n;
      EXPECT_EQ(got, rule30_skip4_step_n(s, n)) << "trial " << trial << " n = " << n;
    }
  }
}

TEST(Avx512Skip4Kernels, ConvergesForEdgeStates) {
  const state_t states[] = {
      state_t{0, 0, 0, 0, 0},
      state_t{0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu},
      state_t{0x5555'5555u, 0xaaaa'aaaau, 0x5555'5555u, 0xaaaa'aaaau, 0x5555'5555u},
      state_t{0xffff'ffffu, 0, 0, 0, 0},
      state_t{0, 0xffff'ffffu, 0, 0, 0},
      state_t{0, 0, 0xffff'ffffu, 0, 0},
      state_t{0, 0, 0, 0xffff'ffffu, 0},
      state_t{0, 0, 0, 0, 0xffff'ffffu},
      state_t{0, 0, 0, 0, 1},
  };
  for (const state_t &s : states) {
    const __m256i v = eval_to_vector(s);
    for (unsigned n = 0; n <= 80; ++n) {
      EXPECT_TRUE(lanes_equal(rule30_avx512_skip4_step_n(v, n), rule30_avx512_step_n(v, n)))
          << "n = " << n;
      EXPECT_EQ(convert_state(rule30_avx512_skip4_step_n(v, n)), rule30_step_n(s, n))
          << "n = " << n;
    }
  }
}

TEST(Avx512Skip4Kernels, SplitsAcrossBlocks) {
  std::mt19937 rng(99);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  state_t s;
  for (auto &w : s)
    w = word(rng);
  const __m256i v = eval_to_vector(s);
  for (unsigned a : {0u, 1u, 2u, 3u, 4u, 5u, 15u, 16u, 17u, 33u, 47u}) {
    for (unsigned b : {0u, 1u, 2u, 3u, 4u, 14u, 16u, 31u}) {
      EXPECT_TRUE(lanes_equal(rule30_avx512_skip4_step_n(rule30_avx512_skip4_step_n(v, a), b),
                              rule30_avx512_step_n(v, a + b)))
          << "a = " << a << " b = " << b;
    }
  }
}

// ---------------------------------------------------------------------------
// scalar / avx2 / avx512 / 128-bit step_n cross-validation
// ---------------------------------------------------------------------------

TEST(StepNCrossValidation, ScalarMatchesAvx2AndAvx512) {
  // fill a state with random bits (fixed seed so the test is reproducible) and
  // check that the scalar, AVX2 and AVX512 step_n kernels all produce the same
  // 160-bit state for every n in [100, 200]. the scalar kernel steps the array
  // form directly; the vector kernels are converted back with convert_state.
  std::mt19937 rng(12345);
  std::uniform_int_distribution<uint32_t> word(0, 0xffff'ffffu);
  state_t s;
  for (auto &w : s)
    w = word(rng);

  const __m256i v = eval_to_vector(s);
  for (unsigned n = 100; n <= 200; ++n) {
    const state_t scalar = rule30_step_n(s, n);
    const state_t avx2 = convert_state(rule30_avx2_step_n(v, n));
    const state_t avx512 = convert_state(rule30_avx512_step_n(v, n));
    EXPECT_EQ(scalar, avx2) << "n = " << n;
    EXPECT_EQ(scalar, avx512) << "n = " << n;
    // the 128-bit kernel only steps the least significant 128 bits (s[1..4]);
    // s[0] is not part of its state, so compare just those words.
    const state_t k128 = rule30_128_step_n(s, n);
    EXPECT_EQ(scalar[1], k128[1]) << "n = " << n;
    EXPECT_EQ(scalar[2], k128[2]) << "n = " << n;
    EXPECT_EQ(scalar[3], k128[3]) << "n = " << n;
    EXPECT_EQ(scalar[4], k128[4]) << "n = " << n;
  }
}

// ---------------------------------------------------------------------------
// report formatting (CLI-identical output)
// ---------------------------------------------------------------------------

TEST(Report, Avx2ReportMatchesCliFormat) {
  // The first lines the AVX2 search loop prints. These must match the CLI
  // output of `rule30 -avx2` exactly.
  const std::string expected =
      "   0   1 00000000 00000000 00000000 00000000 00000001\n"
      "   1   3 00000000 00000000 00000000 00000000 00000007\n"
      "   2   4 00000000 00000000 00000000 00000000 0000006f\n"
      "   3   6 00000000 00000000 00000000 00000000 00006f3f\n"
      "   4   7 00000000 00000000 00000000 00000000 6f34be7f\n";

  const std::string out = capture_stdout([] {
    __m256i x = _mm256_setr_epi64x(0, 0, 0, 1);
    report(x, 0);
    x = rule30_avx2_step(x);
    report(x, 1);
    x = rule30_avx2_step_n(x, 2);
    report(x, 3);
    x = rule30_avx2_step_n(x, 4);
    report(x, 7);
    x = rule30_avx2_step_n(x, 8);
    report(x, 15);
  });
  EXPECT_EQ(out, expected);
}

// ---------------------------------------------------------------------------
// certifier
// ---------------------------------------------------------------------------

namespace {

// write a cert file with the given lines and return its path.
std::string write_cert_file(const std::vector<std::string> &lines) {
  static int counter = 0;
  const std::string path =
      (std::filesystem::temp_directory_path() / ("rule30_cert_test_" + std::to_string(counter++) + ".txt")).string();
  std::ofstream f{path};
  EXPECT_TRUE(f.is_open());
  for (const auto &l : lines)
    f << l << '\n';
  return path;
}

} // namespace

// The certifier constructor validates format and gaps, calculates the
// checkpoint interval from the file, then spawns worker threads that run the
// (potentially very slow) verification. To keep these tests fast we use a tiny
// interval (consecutive checkpoints differ by a small power of two) so
// verification terminates quickly, and we always wait() for the threads.

TEST(Certifier, AcceptsValidCertFile) {
  // consecutive checkpoints differ by 16, so the interval is detected as 0xf.
  const std::string path = write_cert_file({
      "15 ffffffffffffffffffffffffffffffffffffffff",
      "31 ffffffffffffffffffffffffffffffffffffffff",
  });
  {
    certifier c{certify_avx2, 4, path};
    c.wait();
  }
  std::remove(path.c_str());
}

TEST(Certifier, AcceptsDuplicateIdenticalLines) {
  // a repeated index carrying the same state is not an error.
  const std::string path = write_cert_file({
      "15 ffffffffffffffffffffffffffffffffffffffff",
      "15 ffffffffffffffffffffffffffffffffffffffff",
      "31 ffffffffffffffffffffffffffffffffffffffff",
  });
  {
    certifier c{certify_avx2, 4, path};
    c.wait();
  }
  std::remove(path.c_str());
}

TEST(Certifier, RejectsConflictingDuplicate) {
  // the same index with two different states is an error.
  const std::string path = write_cert_file({
      "15 0000000000000000000000000000000000000001",
      "15 0000000000000000000000000000000000000002",
      "31 0000000000000000000000000000000000000003",
  });
  auto run = [&] {
    certifier c{certify_avx2, 4, path};
    c.wait();
  };
  EXPECT_DEATH(run(), "terminate called");
  std::remove(path.c_str());
}

TEST(Certifier, Avx2VerifiesInterval7) {
  // interval + 1 = 8 is not a multiple of 16, so this exercises the
  // remainder path in certify_avx2 (previously it stepped zero blocks and
  // compared the prestate directly against the end state).
  const state_t begin{0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu};
  const std::string begin_hex = state_hex(begin);
  const std::string end_hex = state_hex(rule30_step_n(begin, 8));
  std::array<attested_state, 4> states{};
  for (auto &s : states)
    s = std::make_tuple(8u, std::string_view{begin_hex}, std::string_view{end_hex});
  certify_avx2(states.data(), 7);
}

TEST(Certifier, Avx512VerifiesInterval7) {
  const state_t begin{0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu, 0xffff'ffffu};
  const std::string begin_hex = state_hex(begin);
  const std::string end_hex = state_hex(rule30_step_n(begin, 8));
  std::array<attested_state, 8> states{};
  for (auto &s : states)
    s = std::make_tuple(8u, std::string_view{begin_hex}, std::string_view{end_hex});
  certify_avx512(states.data(), 7);
}

TEST(Certifier, Avx2VerifiesInterval15) {
  // the multiple-of-16 path, for completeness.
  const state_t begin{0xdead'beefu, 0x1234'5678u, 0x9abc'def0u, 0x5555'5555u, 0xaaaa'aaaau};
  const std::string begin_hex = state_hex(begin);
  const std::string end_hex = state_hex(rule30_step_n(begin, 16));
  std::array<attested_state, 4> states{};
  for (auto &s : states)
    s = std::make_tuple(16u, std::string_view{begin_hex}, std::string_view{end_hex});
  certify_avx2(states.data(), 15);
}

namespace {

// helper that constructs a certifier; used inside EXPECT_DEATH so that the
// braced-init commas do not confuse the macro's argument parsing. The
// certifier reports errors with std::println and flushes std::cout before
// calling std::terminate(); gtest matches the child's stderr, which carries the
// abort message.
void construct_cert(certify_function f, uint8_t n, const std::string &path) {
  certifier c{f, n, path};
  c.wait();
}

} // namespace

TEST(Certifier, RejectsBadGap) {
  // two consecutive indices whose difference (15) is not a power of two, so no
  // interval can be detected.
  const std::string path = write_cert_file({
      "15 ffffffffffffffffffffffffffffffffffffffff",
      "30 ffffffffffffffffffffffffffffffffffffffff",
  });
  // The certifier reports the problem on stdout and then calls
  // std::terminate(); gtest matches the child's stderr, which carries the
  // abort message. We additionally confirm the process really dies.
  EXPECT_DEATH(construct_cert(certify_avx2, 4, path), "terminate called");
  std::remove(path.c_str());
}

TEST(Certifier, RejectsEmptyFile) {
  const std::string path = write_cert_file({});
  EXPECT_DEATH(construct_cert(certify_avx2, 4, path), "terminate called");
  std::remove(path.c_str());
}

TEST(Certifier, RejectsMalformedLine) {
  const std::string path = write_cert_file({"not a valid line"});
  EXPECT_DEATH(construct_cert(certify_avx2, 4, path), "terminate called");
  std::remove(path.c_str());
}

TEST(Certifier, RejectsBadCount) {
  const std::string path = write_cert_file({"15 ffffffffffffffffffffffffffffffffffffffff"});
  EXPECT_DEATH(construct_cert(certify_avx2, 5, path), "terminate called");
  std::remove(path.c_str());
}

TEST(Certifier, RejectsSingleEntry) {
  // a single line gives no gap to infer the interval from.
  const std::string path = write_cert_file({"15 ffffffffffffffffffffffffffffffffffffffff"});
  EXPECT_DEATH(construct_cert(certify_avx2, 4, path), "terminate called");
  std::remove(path.c_str());
}

TEST(Certifier, RejectsInconsistentGap) {
  // the first gap (16) fixes the interval, but the second gap (32) disagrees.
  const std::string path = write_cert_file({
      "15 ffffffffffffffffffffffffffffffffffffffff",
      "31 ffffffffffffffffffffffffffffffffffffffff",
      "63 ffffffffffffffffffffffffffffffffffffffff",
  });
  EXPECT_DEATH(construct_cert(certify_avx2, 4, path), "terminate called");
  std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// read_checkpoint_file (backs the -continue option)
// ---------------------------------------------------------------------------

namespace {

// helper for the -continue error paths inside EXPECT_DEATH.
void read_cf(const std::string &path) { read_checkpoint_file(path); }

} // namespace

TEST(ReadCheckpointFile, DetectsIntervalAndLargest) {
  // consecutive checkpoints differ by 16, so the interval is 0xf.
  const std::string path = write_cert_file({
      "15 0000000000000000000000000000000000000001",
      "31 0000000000000000000000000000000000000002",
      "47 0000000000000000000000000000000000000003",
  });
  const checkpoint_file cf = read_checkpoint_file(path);
  EXPECT_EQ(cf.interval, 0xfu);
  EXPECT_EQ(cf.entries.size(), 3u);
  // the largest entry is the highest index, regardless of file order.
  EXPECT_EQ(cf.entries.rbegin()->first, 47u);
  EXPECT_EQ(cf.entries.rbegin()->second, "0000000000000000000000000000000000000003");
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, HandlesOutOfOrderFile) {
  // the same checkpoints written out of order; the map sorts them by index so
  // the largest is still 47 and the detected interval is unchanged.
  const std::string path = write_cert_file({
      "47 0000000000000000000000000000000000000003",
      "15 0000000000000000000000000000000000000001",
      "31 0000000000000000000000000000000000000002",
  });
  const checkpoint_file cf = read_checkpoint_file(path);
  EXPECT_EQ(cf.interval, 0xfu);
  EXPECT_EQ(cf.entries.rbegin()->first, 47u);
  // entries are stored in increasing index order.
  auto it = cf.entries.begin();
  EXPECT_EQ(it->first, 15u);
  ++it;
  EXPECT_EQ(it->first, 31u);
  ++it;
  EXPECT_EQ(it->first, 47u);
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, RejectsEmptyFile) {
  const std::string path = write_cert_file({});
  EXPECT_DEATH((read_cf(path)), "terminate called");
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, RejectsSingleEntry) {
  const std::string path = write_cert_file({"15 0000000000000000000000000000000000000001"});
  EXPECT_DEATH((read_cf(path)), "terminate called");
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, RejectsMalformedLine) {
  const std::string path = write_cert_file({"not a valid line"});
  EXPECT_DEATH((read_cf(path)), "terminate called");
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, AcceptsDuplicateIdenticalIndex) {
  // a repeated index carrying the same state is not an error.
  const std::string path = write_cert_file({
      "15 0000000000000000000000000000000000000001",
      "15 0000000000000000000000000000000000000001",
      "31 0000000000000000000000000000000000000002",
  });
  const checkpoint_file cf = read_checkpoint_file(path);
  EXPECT_EQ(cf.interval, 0xfu);
  EXPECT_EQ(cf.entries.size(), 2u);
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, RejectsDuplicateIndex) {
  // the same index with two different states is an error.
  const std::string path = write_cert_file({
      "15 0000000000000000000000000000000000000001",
      "15 0000000000000000000000000000000000000002",
      "31 0000000000000000000000000000000000000003",
  });
  EXPECT_DEATH((read_cf(path)), "terminate called");
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, RejectsNonHexState) {
  const std::string path = write_cert_file({
      "15 00000000000000000000000000000000000000zz",
      "31 0000000000000000000000000000000000000002",
  });
  EXPECT_DEATH((read_cf(path)), "terminate called");
  std::remove(path.c_str());
}

TEST(ReadCheckpointFile, RejectsInconsistentGap) {
  // the first gap (31 - 15 = 16) fixes the interval to 0xf, but the second gap
  // (63 - 31 = 32) disagrees, so the file is rejected.
  const std::string path = write_cert_file({
      "15 0000000000000000000000000000000000000001",
      "31 0000000000000000000000000000000000000002",
      "63 0000000000000000000000000000000000000003",
  });
  EXPECT_DEATH((read_cf(path)), "terminate called");
  std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// interval validation (mirrors the -interval command line check)
// ---------------------------------------------------------------------------

namespace {

// the predicate main.cpp uses to accept an -interval value: it must be of the
// form 2^k - 1, i.e. (v + 1) & v == 0, nonzero, and at least MIN_INTERVAL.
bool valid_interval(uint64_t v) { return v >= MIN_INTERVAL && ((v + 1) & v) == 0; }

// helper for the -begin index check exercised by rule30_avx2/avx512: the begin
// index must satisfy (i & interval) == interval.
bool valid_begin_index(uint64_t i, uint64_t interval) { return (i & interval) == interval; }

} // namespace

TEST(IntervalValidation, RejectsZero) { EXPECT_FALSE(valid_interval(0)); }

TEST(IntervalValidation, AcceptsValidForms) {
  EXPECT_TRUE(valid_interval(MIN_INTERVAL));          // 2^24 - 1, the smallest allowed
  EXPECT_TRUE(valid_interval(0xff'fffffu));           // 2^28 - 1
  EXPECT_TRUE(valid_interval(0xfff'fffffu));          // 2^32 - 1
  EXPECT_TRUE(valid_interval(0xffff'ffffu));          // 2^32 - 1
  EXPECT_TRUE(valid_interval(DEFAULT_INTERVAL));
}

TEST(IntervalValidation, RejectsInvalidForms) {
  EXPECT_FALSE(valid_interval(0x2));
  EXPECT_FALSE(valid_interval(0x5));
  EXPECT_FALSE(valid_interval(0x6));
  EXPECT_FALSE(valid_interval(0x71)); // not 2^k - 1
  EXPECT_FALSE(valid_interval(0x100));
  EXPECT_FALSE(valid_interval(100));
}

TEST(IntervalValidation, RejectsTooSmall) {
  // well-formed 2^k - 1 values below MIN_INTERVAL are rejected.
  EXPECT_FALSE(valid_interval(0x1));      // 2^1 - 1
  EXPECT_FALSE(valid_interval(0xf));      // 2^4 - 1
  EXPECT_FALSE(valid_interval(0xff));     // 2^8 - 1
  EXPECT_FALSE(valid_interval(0xffff));   // 2^16 - 1
  EXPECT_FALSE(valid_interval(0xff'fffeu)); // 2^24 - 3, not 2^k - 1 anyway
  EXPECT_TRUE(valid_interval(MIN_INTERVAL));
}

TEST(IntervalValidation, BeginIndexMustMatchInterval) {
  // a begin index is valid only when its low `interval` bits are all set.
  EXPECT_TRUE(valid_begin_index(0xf, 0xf));
  EXPECT_TRUE(valid_begin_index(0x1f, 0xf));
  EXPECT_TRUE(valid_begin_index(0xff, 0xff));
  EXPECT_FALSE(valid_begin_index(0x10, 0xf));
  EXPECT_FALSE(valid_begin_index(0x5, 0xf));
}

TEST(IntervalValidation, BeginOverloadRejectsBadIndex) {
  // rule30_avx2(f, i, state, interval) terminates when the begin index does
  // not match the interval form. The message is flushed before the abort;
  // gtest matches the abort on stderr.
  auto run = [] {
    const char *state = "0000000000000000000000000000000000000001";
    rule30_avx2(nullptr, 0x10, state, 0xf);
  };
  EXPECT_DEATH((run()), "terminate called");
}
