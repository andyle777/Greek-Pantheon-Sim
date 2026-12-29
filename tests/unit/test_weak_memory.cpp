// VGPU_WEAK_MEMORY: litmus tests on the PTX engine. A handoff with no fence shows the outcome PTX allows and in-order
// execution never does; a fence, release or barrier forbids it again; and what PTX forbids never appears.
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/weak_memory.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using namespace vgpu;

namespace {

std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}

// Two blocks of one thread. g is {x, y, out0, out1}, the words 64 bytes apart.
std::string kernel(const std::string& block0, const std::string& block1) {
  return std::string(".version 8.3\n.target sm_90\n.address_size 64\n") + R"(
.visible .entry litmus(.param .u64 g)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<2>;
    ld.param.u64 %rd1, [g];
    mov.u32 %r0, %ctaid.x;
    setp.eq.u32 %p0, %r0, 1;
    @%p0 bra SECOND;
)" + block0 + "\n    ret;\nSECOND:\n" + block1 + "\n    ret;\n}\n";
}

// Message passing: x is the data, y the flag. `between` orders the writer's two stores, or not.
std::string message_passing(const std::string& between, const std::string& raise = "st.global.u32 [%rd1+64], 1;") {
  return kernel("    st.global.u32 [%rd1], 1;\n    " + between + "\n    " + raise,
                R"(SPIN:
    ld.volatile.global.u32 %r1, [%rd1+64];
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra SPIN;
    ld.global.u32 %r2, [%rd1];
    st.global.u32 [%rd1+128], %r2;)");
}

struct Out {
  uint32_t x, y, out0, out1;
};

Out run(const std::string& src, bool weak, int seed) {
  ::setenv("VGPU_WEAK_MEMORY", weak ? "1" : "0", 1);
  ::setenv("VGPU_WEAK_MEMORY_SEED", std::to_string(seed).c_str(), 1);
  const auto m = ptx::parse(src);
  const DeviceProfile prof = load_gpu("nvidia/h100");
  MemoryManager mem{1 << 20};
  const uint64_t g = mem.alloc(256);
  const uint8_t zero = 0;
  mem.fill(g, &zero, 1, 256);
  exec::LaunchConfig cfg;
  cfg.grid = {2, 1, 1};
  cfg.block = {1, 1, 1};
  exec::launch(m.entries[0], cfg, {arg_u64(g)}, mem, prof);
  auto at = [&](uint64_t off) { return static_cast<uint32_t>(mem.load_scalar(g + off, 4)); };
  return {at(0), at(64), at(128), at(192)};
}

constexpr int kSeeds = 200;

int stale_reads(const std::string& src, bool weak) {
  int n = 0;
  for (int s = 0; s < kSeeds; ++s) {
    const Out o = run(src, weak, s);
    VCHECK_EQ(o.x, 1u);   // everything has landed when the launch ends
    VCHECK_EQ(o.y, 1u);
    n += o.out0 == 0;
  }
  return n;
}

}  // namespace

VTEST(a_flag_with_no_fence_can_be_seen_before_its_data) {
  VCHECK_EQ(stale_reads(message_passing(""), false), 0);
  VCHECK(stale_reads(message_passing(""), true) > 0);
  // A relaxed atomic as the flag is visible at once, so it overtakes the data too.
  VCHECK(stale_reads(message_passing("", "red.global.add.u32 [%rd1+64], 1;"), true) > 0);
}

VTEST(a_fence_or_release_forbids_it) {
  for (const char* fence : {"membar.gl;", "fence.acq_rel.gpu;", "fence.sc.sys;", "bar.sync 0;"}) VCHECK_EQ(stale_reads(message_passing(fence), true), 0);
  VCHECK_EQ(stale_reads(message_passing("", "st.release.gpu.global.u32 [%rd1+64], 1;"), true), 0);
  VCHECK_EQ(stale_reads(message_passing("", "red.release.gpu.global.add.u32 [%rd1+64], 1;"), true), 0);
}

VTEST(the_same_seed_replays_the_same_run) {
  const std::string src = message_passing("");
  for (int s = 0; s < 40; ++s) VCHECK_EQ(run(src, true, s).out0, run(src, true, s).out0);
}

VTEST(store_buffering_needs_a_fence_on_both_sides) {
  const auto sb = [](const std::string& fence) {
    const auto side = [&](const char* mine, const char* theirs, const char* out) {
      return std::string("    st.global.u32 [%rd1") + mine + "], 1;\n    " + fence + "\n    ld.global.u32 %r1, [%rd1" + theirs +
             "];\n    st.global.u32 [%rd1" + out + "], %r1;";
    };
    return kernel(side("", "+64", "+128"), side("+64", "", "+192"));
  };
  int both_old = 0;
  for (int s = 0; s < kSeeds; ++s) {
    const Out o = run(sb(""), true, s);
    both_old += o.out0 == 0 && o.out1 == 0;
    const Out f = run(sb("fence.sc.gpu;"), true, s);
    VCHECK(f.out0 == 1 || f.out1 == 1);
  }
  VCHECK(both_old > 0);
}

VTEST(per_location_order_and_a_threads_own_stores_are_kept) {
  // Block 0 writes x twice and reads it back; block 1 reads x twice and must not see it go backwards.
  const std::string src = kernel(
      "    st.global.u32 [%rd1], 1;\n    st.global.u32 [%rd1], 2;\n    ld.global.u32 %r1, [%rd1];\n    st.global.u32 [%rd1+64], %r1;",
      "    ld.global.u32 %r1, [%rd1];\n    ld.global.u32 %r2, [%rd1];\n    st.global.u32 [%rd1+128], %r1;\n    st.global.u32 [%rd1+192], %r2;");
  for (int s = 0; s < kSeeds; ++s) {
    const Out o = run(src, true, s);
    VCHECK_EQ(o.y, 2u);        // the writer saw its own last store
    VCHECK_EQ(o.x, 2u);        // and it is the one left
    VCHECK(o.out0 <= o.out1);
  }
}

VTEST(overlapping_entries_land_in_order) {
  std::vector<std::pair<uint64_t, uint64_t>> landed;
  exec::WeakMemory w(1, [&](uint64_t a, uint32_t, uint64_t v) { landed.push_back({a, v}); });
  w.put(1, 100, 4, 1);
  w.put(2, 200, 4, 2);
  w.put(2, 102, 2, 3);   // shares bytes with writer 1's
  w.put(1, 300, 4, 4);
  w.flush_overlap(1, 200, 4);   // another writer's: stays
  VCHECK(landed.empty());
  w.flush_writer(2);
  VCHECK(landed == (std::vector<std::pair<uint64_t, uint64_t>>{{100, 1}, {200, 2}, {102, 3}}));
  VCHECK_EQ(w.pending(), size_t{1});
  for (uint64_t i = 0; i < exec::WeakMemory::kMaxDelay; ++i) w.tick();
  VCHECK_EQ(w.pending(), size_t{0});
}

VTEST_MAIN
