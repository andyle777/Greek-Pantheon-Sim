// Slice 1 -- the NVIDIA timing annex: tests.
//
// The expected values are computed from the annex by the charging rules in
// turbo/src/timing_annex.hpp -- the tests encode the formula, not a copied
// magic number. Build and run via turbo/tests/build_and_run.sh (Turbo is
// not part of the Simple build; see turbo/README.md).
#include <cstring>
#include <string>
#include <vector>

#include "timing_annex.hpp"
#include "vgpu/error.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/memory.hpp"
#include "vgpu/profile.hpp"
#include "vgpu/ptx/parser.hpp"
#include "vgpu/registry.hpp"
#include "vtest.hpp"

using namespace vgpu;
using vgpu::exec::LaunchConfig;

namespace {

std::vector<uint8_t> arg_u64(uint64_t v) {
  std::vector<uint8_t> b(8);
  std::memcpy(b.data(), &v, 8);
  return b;
}

turbo::TimingAnnexData annex_of(const char* id) {
  const char* yaml = turbo::embedded_profile_yaml(id);
  VCHECK(yaml != nullptr);
  auto annex = turbo::parse_timing_annex(yaml, id);
  VCHECK(annex.has_value());
  return *annex;
}

}  // namespace

VTEST(parse_h100_annex_fields) {
  const auto d = annex_of("nvidia/h100");
  VCHECK_EQ(d.clock_core_mhz, 1980);
  VCHECK_EQ(d.clock_interconnect_mhz, 3960);
  VCHECK_EQ(d.clock_l2_mhz, 3960);
  VCHECK_EQ(d.clock_dram_mhz, 3106);
  VCHECK_EQ(d.launch_kernel_cycles, 3000);
  VCHECK_EQ(d.launch_thread_block_cycles, 0);
  VCHECK_EQ(d.opcode_latency_int[0], 4);    // ADD slot
  VCHECK_EQ(d.opcode_latency_int[4], 21);   // DIV slot
  VCHECK_EQ(d.opcode_latency_fp[4], 39);
  VCHECK_EQ(d.opcode_latency_dp[0], 8);
  VCHECK_EQ(d.opcode_latency_dp[4], 330);
  VCHECK_EQ(d.opcode_latency_sfu, 23);
  VCHECK_EQ(d.opcode_latency_tensor, 24);
  VCHECK_EQ(d.opcode_initiation_dp[4], 130);
  VCHECK_EQ(d.opcode_initiation_tensor, 8);
  VCHECK_EQ(d.memory_latency_l1, 41);
  VCHECK_EQ(d.memory_latency_shared, 29);
  VCHECK_EQ(d.memory_latency_l2_rop, 237);
  VCHECK_EQ(d.memory_latency_dram, 194);
  VCHECK(d.dram_timing_opt.rfind("nbk=16:CCD=1:RRD=6", 0) == 0);
  VCHECK_EQ(d.pipeline_widths[10], 8);   // EX_WB, the one non-4 width
}

VTEST(parse_a100_annex_fields) {
  const auto d = annex_of("nvidia/a100");
  VCHECK_EQ(d.clock_core_mhz, 1410);
  VCHECK_EQ(d.clock_dram_mhz, 1512);
  VCHECK_EQ(d.launch_kernel_cycles, 5000);   // the A100's own figure, not the H100's 3000
  VCHECK_EQ(d.opcode_latency_dp[0], 6);
  VCHECK_EQ(d.opcode_latency_tensor, 25);
  VCHECK_EQ(d.opcode_initiation_tensor, 16);
  VCHECK_EQ(d.memory_latency_l1, 34);
  VCHECK_EQ(d.memory_latency_shared, 28);
  VCHECK_EQ(d.memory_latency_l2_rop, 200);
  VCHECK_EQ(d.memory_latency_dram, 190);
}

VTEST(annex_less_profile_has_no_annex) {
  const char* yaml = turbo::embedded_profile_yaml("nvidia/t4");
  VCHECK(yaml != nullptr);
  VCHECK(!turbo::parse_timing_annex(yaml, "nvidia/t4").has_value());
  VCHECK(turbo::embedded_profile_yaml("nvidia/no-such-card") == nullptr);
}

VTEST(costs_mapping) {
  using exec::InstClass;
  const auto h = turbo::costs_of(annex_of("nvidia/h100"));
  const auto at = [&h](InstClass c) { return h.by_class[static_cast<size_t>(c)]; };
  VCHECK_EQ(at(InstClass::Fp16), 4u);        // the fp ADD slot (no donor fp16 table)
  VCHECK_EQ(at(InstClass::Fp32), 4u);
  VCHECK_EQ(at(InstClass::Fp64), 8u);
  VCHECK_EQ(at(InstClass::Integer), 4u);
  VCHECK_EQ(at(InstClass::Memory), 41u);     // the L1 latency
  VCHECK_EQ(at(InstClass::Tensor), 24u);
  VCHECK_EQ(at(InstClass::BitConvert), 1u);  // absent in the donor: today's charge
  VCHECK_EQ(at(InstClass::Control), 1u);
  VCHECK_EQ(at(InstClass::Misc), 1u);
  const auto a = turbo::costs_of(annex_of("nvidia/a100"));
  VCHECK_EQ(a.by_class[static_cast<size_t>(InstClass::Fp64)], 6u);
  VCHECK_EQ(a.by_class[static_cast<size_t>(InstClass::Memory)], 34u);
  VCHECK_EQ(a.by_class[static_cast<size_t>(InstClass::Tensor)], 25u);
  const auto ones = turbo::ones_costs();
  for (uint32_t v : ones.by_class) VCHECK_EQ(v, 1u);
}

VTEST(switch_semantics) {
  exec::LaunchEnv env;
  VCHECK(!turbo::timing_annex_switched_on(env));   // unset: off
  env.timing_annex = "0";
  VCHECK(!turbo::timing_annex_switched_on(env));   // exactly "0": off
  env.timing_annex = "1";
  VCHECK(turbo::timing_annex_switched_on(env));
  // On fills the config.
  LaunchConfig cfg;
  VCHECK(turbo::apply_timing_annex("nvidia/h100", env, cfg));
  VCHECK(cfg.timing_annex);
  // Off leaves the config untouched.
  env.timing_annex = nullptr;
  LaunchConfig cfg2;
  VCHECK(!turbo::apply_timing_annex("nvidia/h100", env, cfg2));
  VCHECK(!cfg2.timing_annex);
}

VTEST(merged_profiles_load_and_the_evidence_entry_is_load_bearing) {
  // The merged h100/a100 profiles pass the loader's provenance/evidence
  // validation (all three merge blocks together).
  for (const char* id : {"nvidia/h100", "nvidia/a100"}) {
    const char* yaml = turbo::embedded_profile_yaml(id);
    VCHECK(yaml != nullptr);
    DeviceProfile p = DeviceProfile::from_yaml(yaml, id);
    VCHECK(p.provenance_of("timing.opcode_latency_int") == Provenance::Documented);
    VCHECK(!p.evidence_of("timing.opcode_latency_int").empty());
  }
  // Negative: the same document with the timing evidence entry removed is
  // refused -- blocks 2+3 are load-bearing, not decoration.
  const char* yaml = turbo::embedded_profile_yaml("nvidia/h100");
  std::string broken = yaml;
  const size_t pos = broken.rfind("\n  timing: \"GPGPU-Sim");
  VCHECK(pos != std::string::npos);
  broken.erase(pos);
  auto err = VCAPTURE(Error, DeviceProfile::from_yaml(broken, "nvidia/h100 (evidence removed)"));
  VCHECK(!err.message().empty());
}

namespace {

// Reads %globaltimer, runs a fixed mix (3x add.s32, 2x mul.f32, 1x add.f64,
// 1x ld.global), reads %globaltimer again, stores the difference (plus the
// loaded value, which is 0 in a zeroed buffer, so the store is the delta).
const char* kDelta = R"(
.version 8.3
.target sm_90
.address_size 64
.visible .entry delta(.param .u64 buf)
{
    .reg .b32 %r<8>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;
    .reg .f64 %fd<4>;
    ld.param.u64 %rd10, [buf];
    mov.s32 %r1, 3;
    mov.s32 %r2, 4;
    mov.f32 %f1, 1.5;
    mov.f32 %f2, 2.5;
    mov.f64 %fd1, 1.25;
    mov.u64 %rd1, %globaltimer;
    add.s32 %r3, %r1, %r2;
    add.s32 %r4, %r3, %r1;
    add.s32 %r5, %r4, %r2;
    mul.f32 %f3, %f1, %f2;
    mul.f32 %f1, %f3, %f2;
    add.f64 %fd2, %fd1, %fd1;
    ld.global.u64 %rd9, [%rd10];
    mov.u64 %rd2, %globaltimer;
    sub.u64 %rd3, %rd2, %rd1;
    add.u64 %rd3, %rd3, %rd9;
    st.global.u64 [%rd10], %rd3;
    ret;
}
)";

uint64_t run_delta(const char* profile_id, bool annex_on) {
  ptx::Module m = ptx::parse(kDelta);
  DeviceProfile prof = load_gpu(profile_id);
  MemoryManager mem(1 << 20);
  const uint64_t buf = mem.alloc(8);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  if (annex_on) {
    exec::LaunchEnv env;
    env.timing_annex = "1";
    VCHECK(turbo::apply_timing_annex(profile_id, env, cfg));
    VCHECK(cfg.timing_annex);
  }
  exec::launch(m.entries[0], cfg, {arg_u64(buf)}, mem, prof);
  uint64_t out = 0;
  mem.read(buf, &out, 8);
  mem.free(buf);
  return out;
}

}  // namespace

VTEST(delta_kernel_switch_off_is_simple) {
  // 7 instructions between the reads + the second read's own charge (1)
  // + its surcharge (64): 72, exactly what Simple mode has always returned.
  VCHECK_EQ(run_delta("nvidia/h100", false), 72ull);
}

VTEST(delta_kernel_switch_on_h100) {
  // 3*Integer(4) + 2*Fp32(4) + 1*Fp64(8) + 1*Memory(41) + the second read's
  // own charge (Misc, 1) + its surcharge (64): 134.
  VCHECK_EQ(run_delta("nvidia/h100", true), 134ull);
}

VTEST(delta_kernel_switch_on_annex_less_profile_is_simple) {
  // The all-ones fallback: switch on, no annex in the profile, same delta
  // as switch-off.
  VCHECK_EQ(run_delta("nvidia/t4", true), 72ull);
}

namespace {

// Busy-wait on %globaltimer with a load in the loop body, so the annex's
// Memory charge (41 on the H100) moves the pass rate materially:
//   Simple: 5 instructions + 64 per pass = 69 per pass.
//   Annex:  Misc 1 + Memory 41 + Integer 4 + Misc 1 + Control 1 + 64 = 112.
const char* kSpin = R"(
.version 8.3
.target sm_90
.address_size 64
.visible .entry spin2(.param .u64 buf, .param .u64 ns)
{
    .reg .pred %p<2>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd10, [buf];
    ld.param.u64 %rd3, [ns];
    mov.u64 %rd1, %globaltimer;
LOOP:
    mov.u64 %rd2, %globaltimer;
    ld.global.u64 %rd9, [%rd10];
    sub.u64 %rd4, %rd2, %rd1;
    setp.lt.u64 %p1, %rd4, %rd3;
    @%p1 bra LOOP;
    ret;
}
)";

uint64_t run_spin(bool annex_on) {
  ptx::Module m = ptx::parse(kSpin);
  DeviceProfile prof = load_gpu("nvidia/h100");
  MemoryManager mem(1 << 20);
  const uint64_t buf = mem.alloc(8);
  LaunchConfig cfg;
  cfg.block = {1, 1, 1};
  if (annex_on) {
    exec::LaunchEnv env;
    env.timing_annex = "1";
    VCHECK(turbo::apply_timing_annex("nvidia/h100", env, cfg));
  }
  auto st = exec::launch(m.entries[0], cfg, {arg_u64(buf), arg_u64(690000)}, mem, prof);
  mem.free(buf);
  return st.instructions;
}

}  // namespace

VTEST(busy_wait_advances_faster_with_the_annex) {
  const uint64_t off = run_spin(false);   // 3 setup + 10,000 passes x 5 = 50,003
  const uint64_t on = run_spin(true);     // 3 setup + 6,161 passes x 5 = 30,808
  VCHECK(off > 49900 && off < 50100);
  VCHECK(on > 30700 && on < 30950);
  VCHECK(on < off);
}

VTEST_MAIN
