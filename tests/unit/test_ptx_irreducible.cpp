// Irreducible control flow in a diverged warp: a loop with two entries, which no compiler front end emits from structured code but
// hand-written PTX, goto and some optimiser outputs do. Lanes must get the values their own path computes, and the warp must be whole
// again after the loop (activemask, a shuffle), whatever order the blocks are laid out in.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

// %r1 is the lane, %rd4 the lane's word of `out`, %rd2 a word shared by all threads. The body writes out[lane].
std::string kernel(const std::string& body) {
  return R"(.version 8.3
.target sm_86
.address_size 64
.visible .entry k(.param .u64 pout, .param .u64 pflag)
{
    .reg .pred %p<8>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [pout];
    ld.param.u64 %rd2, [pflag];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    mov.u32 %r6, 0;
    mov.u32 %r7, 0;
    mov.u32 %r12, 0;
    and.b32 %r5, %r1, 1;
    setp.eq.u32 %p0, %r5, 0;
)" + body + "\n}\n";
}

std::vector<uint32_t> run(const std::string& body, bool fast) {
  setenv("VGPU_FASTPATH", fast ? "1" : "0", 1);
  MemoryManager mem{1 << 20};
  const DeviceProfile prof = load_gpu("nvidia/a10");
  const ptx::Module m = ptx::parse(kernel(body));
  const uint64_t pout = mem.alloc(32 * 4), pflag = mem.alloc(64);
  std::vector<uint8_t> a(8), b(8);
  std::memcpy(a.data(), &pout, 8);
  std::memcpy(b.data(), &pflag, 8);
  LaunchConfig cfg;
  cfg.grid = {1, 1, 1};
  cfg.block = {32, 1, 1};
  cfg.max_steps = 1000000;
  exec::launch(m.entries[0], cfg, {a, b}, mem, prof);
  unsetenv("VGPU_FASTPATH");
  std::vector<uint32_t> out(32);
  mem.read(pout, out.data(), 32 * 4);
  return out;
}

template <class F>
void expect(const std::string& body, F want) {
  for (const bool fast : {true, false}) {
    const auto out = run(body, fast);
    for (uint32_t lane = 0; lane < 32; ++lane)
      if (out[lane] != want(lane))
        throw vtest::Failure("lane " + std::to_string(lane) + " fast=" + std::to_string(fast) + ": got " +
                             std::to_string(out[lane]) + ", want " + std::to_string(want(lane)));
  }
}

// Even lanes enter the loop A->B->A at B, odd lanes at A. %r9 is the number of times the lane runs B; %r6 counts A, %r7 B.
const char* kTrips = R"(
    rem.u32 %r9, %r1, 5;
    add.u32 %r9, %r9, 2;
)";
uint32_t trips(uint32_t lane) { return lane % 5 + 2; }

std::string two_entry(const std::string& after) {
  return std::string(kTrips) + R"(
    @%p0 bra $B;
$A:
    add.u32 %r6, %r6, 1;
$B:
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p1, %r7, %r9;
    @%p1 bra $A;
)" + after + R"(
    st.global.u32 [%rd4], %r10;
    ret;)";
}

// As two_entry, with the loop's blocks laid out after the exit, so every entry to them jumps forward and the exit jumps back.
std::string two_entry_out_of_order(const std::string& after) {
  return std::string(kTrips) + R"(
    @%p0 bra $B;
    bra $A;
$X:
)" + after + R"(
    st.global.u32 [%rd4], %r10;
    ret;
$A:
    add.u32 %r6, %r6, 1;
$B:
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p1, %r7, %r9;
    @%p1 bra $A;
    bra $X;)";
}

const char* kCounts = "    mad.lo.u32 %r10, %r6, 1000, %r7;";
uint32_t counts(uint32_t lane) { return 1000 * (trips(lane) - (lane % 2 == 0)) + trips(lane); }

}  // namespace

VTEST(irreducible_loop_values) {
  expect(two_entry(kCounts), counts);
  expect(two_entry_out_of_order(kCounts), counts);
}

// On a card the warp reconverges at the loop's immediate post-dominator, so the code after it sees every lane.
VTEST(irreducible_loop_reconverges_before_the_exit) {
  const std::string mask = "    activemask.b32 %r10;";
  expect(two_entry(mask), [](uint32_t) { return 0xffffffffu; });
  expect(two_entry_out_of_order(mask), [](uint32_t) { return 0xffffffffu; });
}

// The two-entry loop inside a counted loop: the warp is whole again after the inner loop on every round of the outer one.
VTEST(irreducible_loop_nested_in_a_loop) {
  const std::string body = std::string(kTrips) + R"(
    mov.u32 %r11, 0;
    mov.u32 %r12, 0xffffffff;
$OUTER:
    mov.u32 %r7, 0;
    @%p0 bra $B;
$A:
    add.u32 %r6, %r6, 1;
$B:
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p1, %r7, %r9;
    @%p1 bra $A;
    activemask.b32 %r10;
    and.b32 %r12, %r12, %r10;
    add.u32 %r11, %r11, 1;
    setp.lt.u32 %p2, %r11, 3;
    @%p2 bra $OUTER;
    st.global.u32 [%rd4], %r12;
    ret;)";
  expect(body, [](uint32_t) { return 0xffffffffu; });
}

// shfl.sync at one of the two entries, every lane running it the same number of times (odd lanes run B as often as A, even lanes once
// more): each time, a lane gets its partner's value of the same iteration.
VTEST(shfl_sync_inside_an_irreducible_loop) {
  const std::string body = R"(
    mov.u32 %r9, 4;
    add.u32 %r8, %r9, 1;
    selp.u32 %r9, %r8, %r9, %p0;
    @%p0 bra $B;
$A:
    add.u32 %r6, %r6, 1;
    shfl.sync.bfly.b32 %r10|%p2, %r6, 1, 31, 0xffffffff;
    sub.u32 %r10, %r10, %r6;
    or.b32 %r12, %r12, %r10;
    bar.warp.sync 0xffffffff;
$B:
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p1, %r7, %r9;
    @%p1 bra $A;
    shfl.sync.bfly.b32 %r10|%p2, %r1, 1, 31, 0xffffffff;
    mad.lo.u32 %r12, %r12, 100000, %r10;
    bar.sync 0;
    st.global.u32 [%rd4], %r12;
    ret;)";
  expect(body, [](uint32_t lane) { return lane ^ 1u; });
}

// Lanes circling an irreducible loop wait for a word that lane 1, on its way out of the same loop, stores after it.
VTEST(a_spin_in_an_irreducible_loop_lets_the_other_lanes_run) {
  const std::string body = R"(
    setp.eq.u32 %p3, %r1, 1;
    @%p0 bra $B;
$A:
    add.u32 %r6, %r6, 1;
$B:
    add.u32 %r7, %r7, 1;
    ld.volatile.global.u32 %r10, [%rd2];
    setp.ge.u32 %p1, %r7, 3;
    and.pred %p2, %p1, %p3;
    @%p2 bra $OUT;
    setp.eq.u32 %p4, %r10, 0;
    @%p4 bra $A;
$OUT:
    @%p3 st.volatile.global.u32 [%rd2], 7;
    mov.u32 %r10, 1;
    st.global.u32 [%rd4], %r10;
    ret;)";
  expect(body, [](uint32_t) { return 1u; });
}

VTEST_MAIN
