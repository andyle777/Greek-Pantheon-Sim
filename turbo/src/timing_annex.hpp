// Slice 1 -- the NVIDIA timing annex (Turbo).
//
// Reads a device profile's `timing:` section (GPGPU-Sim's published latency
// parameters for the part, carried as data in nvidia/profiles/*.yaml) and
// maps it to the per-instruction-class cost table the PTX engine charges
// when the annex is switched on. Everything here is Turbo-only: Simple mode
// never calls it, and with VGPU_TIMING_ANNEX unset a launch's LaunchConfig
// keeps its default (flag off, table unused), bit for bit.
//
// Charging rules (the fusion programme's Slice 1 design note):
//   - Per warp instruction issued, the charge is the class cost instead of 1.
//   - Integer/Fp32/Fp16 take their group's ADD slot (the donor's first four
//     slots are equal in both annexed configs; the DIV slot is NOT resolved
//     in v1 -- a div charges its class cost, an undercharge, stated plainly).
//   - Fp16 maps to the fp table: the donor has no fp16 table (absent in the
//     extraction, not filled).
//   - Tensor takes the tensor latency; Memory takes the L1 latency for
//     every Memory-class instruction (the functional engine has no cache
//     model, so it cannot know hit from miss; shared/l2_rop/dram ride in
//     the annex uncharged, for the future cycle model).
//   - BitConvert, Control and Misc have no donor counterpart: they charge
//     today's 1.
//   - The SFU value rides in the annex uncharged: PantheonSim has no SFU
//     class (transcendentals classify by width).
//   - Initiation intervals and launch latency are carried, not charged.
//   - The timer-read surcharge (kGlobalTimerReadNs) is unchanged; the
//     donor has no sreg-read value.
//   - A fully predicated-off instruction still charges: latency per issued
//     op is the donor's model too.
// Scope of v1: the PTX engine only (the donor tables are PTX opcode
// latencies). The SASS engine is unchanged.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include "vgpu/clock_model.hpp"
#include "vgpu/exec/launch.hpp"
#include "vgpu/exec/launch_env.hpp"  // full LaunchEnv type (estate-programme fix, 28 Dec 2026)

namespace vgpu::turbo {

// One profile's `timing:` section, as parsed. The arithmetic vectors are
// the donor's five slots: ADD, MAX, MUL, MAD, DIV.
struct TimingAnnexData {
  int64_t clock_core_mhz = 0;
  int64_t clock_interconnect_mhz = 0;
  int64_t clock_l2_mhz = 0;
  int64_t clock_dram_mhz = 0;
  int64_t launch_kernel_cycles = 0;
  int64_t launch_thread_block_cycles = 0;
  std::array<int64_t, 5> opcode_latency_int{};
  std::array<int64_t, 5> opcode_latency_fp{};
  std::array<int64_t, 5> opcode_latency_dp{};
  int64_t opcode_latency_sfu = 0;
  int64_t opcode_latency_tensor = 0;
  std::array<int64_t, 5> opcode_initiation_int{};
  std::array<int64_t, 5> opcode_initiation_fp{};
  std::array<int64_t, 5> opcode_initiation_dp{};
  int64_t opcode_initiation_sfu = 0;
  int64_t opcode_initiation_tensor = 0;
  int64_t memory_latency_l1 = 0;
  int64_t memory_latency_shared = 0;
  int64_t memory_latency_l2_rop = 0;
  int64_t memory_latency_dram = 0;
  std::string dram_timing_opt;
  std::array<int64_t, 13> pipeline_widths{};
};

// Parses the `timing:` section of a profile document. Nullopt when the
// profile has no such section (an annex-less profile). Throws the profile
// parser's error on a malformed document, like DeviceProfile::from_yaml.
std::optional<TimingAnnexData> parse_timing_annex(const std::string& profile_yaml, const std::string& origin);

// The embedded YAML of a profile by id ("nvidia/h100"), or null when the id
// is not an embedded profile.
const char* embedded_profile_yaml(const std::string& profile_id);

// The per-class cost table a parsed annex charges (the mapping above).
TimingAnnexCosts costs_of(const TimingAnnexData& annex);

// The all-ones table: every class charges today's 1. What an annex-less
// profile charges with the switch on -- indistinguishable from switch-off.
TimingAnnexCosts ones_costs();

// Whether VGPU_TIMING_ANNEX, as read into the launch environment, switches
// the annex on: set, and not exactly "0" (the house reading of the boolean
// VGPU_* switches).
bool timing_annex_switched_on(const exec::LaunchEnv& env);

// Fills `cfg` for a launch on the embedded profile `profile_id`: when the
// switch is on, sets cfg.timing_annex and cfg.timing_costs (the annex's
// table, or the all-ones table for an annex-less or unknown profile) and
// returns true; when the switch is off, leaves `cfg` untouched and returns
// false.
bool apply_timing_annex(const std::string& profile_id, const exec::LaunchEnv& env, exec::LaunchConfig& cfg);

}  // namespace vgpu::turbo
