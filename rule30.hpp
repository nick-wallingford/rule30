#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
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
void report(__m256i x, uint64_t i);
uint32_t string_to_hex(std::string_view);

// scalar array kernel: pure 160-bit rule-30 over the canonical state form.
// the hot search loop in rule30_scalar() steps three uint64_t words directly
// to stay bit-identical to the historical output.
state_t rule30_step_n(const state_t &, uint64_t n);

// AVX2 kernels (single generation per call; no reporting, no saving)
__m256i rule30_avx2_step(__m256i);
__m256i rule30_avx2_step_n(__m256i, uint64_t n);

// AVX512 kernels (single generation per call; no reporting, no saving)
__m256i rule30_avx512_step(__m256i);
__m256i rule30_avx512_step_n(__m256i, uint64_t n);

// SSE4.2 (x86-64-v2) kernels: the state is a pair of __m128i holding the
// same eight 32-bit lanes as the __m256i form, split low/high. same rule
// and reconstitute semantics as the AVX2/AVX512 kernels, just 128 bits wide.
struct sse_state {
  __m128i lo; // lanes 0..3: s[1], s[0], s[2], s[1]
  __m128i hi; // lanes 4..7: s[3], s[2], s[4], s[3]
};

sse_state eval_to_sse(const char[40]);
state_t convert_state(sse_state);
void report(sse_state, uint64_t);

sse_state rule30_sse_step(sse_state);
sse_state rule30_sse_step_n(sse_state, uint64_t);

void rule30_128();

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
using attested_state = std::tuple<int64_t, std::string_view, std::string_view>;

// the outcome of stepping one attested interval. computed is the state
// reached by advancing the begin state interval + 1 generations; expected
// is the end state as written in the file. ok is computed == expected.
// certify_* functions return these instead of printing, so that all
// console output happens in the main thread.
struct certify_result {
  int64_t begin_index;
  int64_t end_index;
  bool ok;
  state_t begin;    // begin state as written in the file
  state_t computed; // state reached by stepping the begin state interval + 1 generations
  state_t expected; // end state as written in the file

  // filled in by certifier::run() for failures only, before the result is
  // sent to the main thread. recomputed is the state from the first
  // recomputation; consistent records that the recomputation agreed with
  // computed (and, when run, with a redundant second recomputation).
  bool triple_checked = false;
  bool consistent = false;
  state_t recomputed{};
};

std::vector<certify_result> certify_avx512(const attested_state *, int64_t interval = DEFAULT_INTERVAL); // implicitly takes 8 states
std::vector<certify_result> certify_avx2(const attested_state *, int64_t interval = DEFAULT_INTERVAL);   // implicitly takes 4 states
std::vector<certify_result> certify_sse(const attested_state *, int64_t interval = DEFAULT_INTERVAL);    // implicitly takes 4 states

typedef std::vector<certify_result> (*certify_function)(const attested_state *, int64_t);

class certifier {
  certify_function f;
  const uint8_t count_per;
  int64_t interval;
  std::map<int64_t, std::string> prestates;
  // batches are taken from the front, so verification proceeds from small
  // indices to large ones.
  std::deque<attested_state> states;
  std::vector<std::thread> threads;

  // distinct end indices, in work order. used by wait() to map a result to
  // its position on the progress bar.
  std::vector<int64_t> attested_ends;

  // messages from workers to the main thread: a started notice when a
  // worker takes a batch (so wait() can show the range currently being
  // verified), one result per attested interval, plus one done sentinel
  // per worker when it exhausts the work queue. wait() pops messages and
  // is the only place that prints results.
  struct message {
    enum class kind { started, result, done };
    kind type = kind::done;
    certify_result result{};
    int64_t first_end = 0; // started only: end index of the batch's first interval
    int64_t last_end = 0;  // started only: end index of the batch's last interval
  };
  std::deque<message> messages;
  std::condition_variable cv;
  unsigned total_workers = 0;
  unsigned workers_done = 0;
  bool stop = false; // set by wait() on a confirmed true failure

  // State used only by wait() and its helpers, which run on the main
  // thread. cells tracks each attested interval as it is dispatched,
  // verified, or held for investigation.
  enum class cell_state { pending, inflight, done };
  std::vector<cell_state> cells;
  std::deque<certify_result> pending_failures; // unresolved failures, in increasing end-index order
  bool failed = false;                         // a confirmed true failure has been reported
  int last_scroll_rows = 0;                    // scroll-region height currently in effect, 0 = none

  void run();
  std::mutex m;

  // Helpers for wait(). All console output happens here, on the main thread.
  std::optional<size_t> position_of(int64_t end) const;
  void draw_bar();
  void scroll_print(std::string_view line);
  void release_bar();
  void mark_done(int64_t end);
  void print_attestation(const certify_result &);
  void report_true_failure(const certify_result &, const state_t &);
  // Resolve two consecutive failures. Returns true if a real failure was reported.
  bool check_pair(const certify_result &first, const certify_result &second);
  void handle_started(const message &);
  void handle_success(const certify_result &);
  // Handle a failure. Returns false if a confirmed true failure was reported.
  bool handle_failure(const certify_result &);
  void resolve_pending_failures();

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
