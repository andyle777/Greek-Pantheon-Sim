#include "timing_annex.hpp"

#include <cstring>

#include "vgpu/embedded_profiles.hpp"
#include "vgpu/yamlish.hpp"

namespace vgpu::turbo {
namespace {

using yamlish::Value;

const Value* find(const Value& map_value, const char* key) {
  if (map_value.kind != Value::Kind::Map) return nullptr;
  auto it = map_value.map.find(key);
  return it == map_value.map.end() ? nullptr : &it->second;
}

int64_t as_int(const Value* v, int64_t fallback = 0) {
  return v && v->kind == Value::Kind::Int ? v->i : fallback;
}

std::array<int64_t, 5> as_slots(const Value* v) {
  std::array<int64_t, 5> out{};
  if (v && v->kind == Value::Kind::List)
    for (size_t i = 0; i < out.size() && i < v->list.size(); ++i)
      if (v->list[i].kind == Value::Kind::Int) out[i] = v->list[i].i;
  return out;
}

}  // namespace

std::optional<TimingAnnexData> parse_timing_annex(const std::string& profile_yaml, const std::string& origin) {
  const Value doc = yamlish::parse(profile_yaml, origin);
  const Value* timing = find(doc, "timing");
  if (!timing || timing->kind != Value::Kind::Map) return std::nullopt;
  TimingAnnexData d;
  d.clock_core_mhz = as_int(find(*timing, "clock_core_mhz"));
  d.clock_interconnect_mhz = as_int(find(*timing, "clock_interconnect_mhz"));
  d.clock_l2_mhz = as_int(find(*timing, "clock_l2_mhz"));
  d.clock_dram_mhz = as_int(find(*timing, "clock_dram_mhz"));
  d.launch_kernel_cycles = as_int(find(*timing, "launch_kernel_cycles"));
  d.launch_thread_block_cycles = as_int(find(*timing, "launch_thread_block_cycles"));
  d.opcode_latency_int = as_slots(find(*timing, "opcode_latency_int"));
  d.opcode_latency_fp = as_slots(find(*timing, "opcode_latency_fp"));
  d.opcode_latency_dp = as_slots(find(*timing, "opcode_latency_dp"));
  d.opcode_latency_sfu = as_int(find(*timing, "opcode_latency_sfu"));
  d.opcode_latency_tensor = as_int(find(*timing, "opcode_latency_tensor"));
  d.opcode_initiation_int = as_slots(find(*timing, "opcode_initiation_int"));
  d.opcode_initiation_fp = as_slots(find(*timing, "opcode_initiation_fp"));
  d.opcode_initiation_dp = as_slots(find(*timing, "opcode_initiation_dp"));
  d.opcode_initiation_sfu = as_int(find(*timing, "opcode_initiation_sfu"));
  d.opcode_initiation_tensor = as_int(find(*timing, "opcode_initiation_tensor"));
  d.memory_latency_l1 = as_int(find(*timing, "memory_latency_l1"));
  d.memory_latency_shared = as_int(find(*timing, "memory_latency_shared"));
  d.memory_latency_l2_rop = as_int(find(*timing, "memory_latency_l2_rop"));
  d.memory_latency_dram = as_int(find(*timing, "memory_latency_dram"));
  if (const Value* s = find(*timing, "dram_timing_opt"); s && s->kind == Value::Kind::Str) d.dram_timing_opt = s->str;
  if (const Value* w = find(*timing, "pipeline_widths"); w && w->kind == Value::Kind::List)
    for (size_t i = 0; i < d.pipeline_widths.size() && i < w->list.size(); ++i)
      if (w->list[i].kind == Value::Kind::Int) d.pipeline_widths[i] = w->list[i].i;
  return d;
}

const char* embedded_profile_yaml(const std::string& profile_id) {
  for (const auto& table :
       {std::pair<const embedded::EmbeddedProfile*, size_t>{embedded::kProfiles, std::size(embedded::kProfiles)},
        std::pair<const embedded::EmbeddedProfile*, size_t>{embedded::kEngineProfiles, std::size(embedded::kEngineProfiles)}})
    for (size_t i = 0; i < table.second; ++i)
      if (profile_id == table.first[i].id) return table.first[i].yaml;
  return nullptr;
}

TimingAnnexCosts costs_of(const TimingAnnexData& annex) {
  // The class order of vgpu::exec::InstClass (launch.hpp): the table in
  // clock_model.hpp is a plain array bound to that order; this fill site is
  // where the binding is asserted.
  static_assert(static_cast<size_t>(exec::InstClass::Count) == 9, "TimingAnnexCosts is bound to the 9 InstClass entries");
  TimingAnnexCosts c;
  const auto at = [&c](exec::InstClass cls) -> uint32_t& { return c.by_class[static_cast<size_t>(cls)]; };
  at(exec::InstClass::Fp16) = static_cast<uint32_t>(annex.opcode_latency_fp[0]);   // no donor fp16 table: the fp ADD slot
  at(exec::InstClass::Fp32) = static_cast<uint32_t>(annex.opcode_latency_fp[0]);
  at(exec::InstClass::Fp64) = static_cast<uint32_t>(annex.opcode_latency_dp[0]);
  at(exec::InstClass::Integer) = static_cast<uint32_t>(annex.opcode_latency_int[0]);
  at(exec::InstClass::BitConvert) = 1;   // absent in the donor: today's charge
  at(exec::InstClass::Control) = 1;      // absent in the donor: today's charge
  at(exec::InstClass::Memory) = static_cast<uint32_t>(annex.memory_latency_l1);
  at(exec::InstClass::Tensor) = static_cast<uint32_t>(annex.opcode_latency_tensor);
  at(exec::InstClass::Misc) = 1;         // absent as a class: today's charge
  return c;
}

TimingAnnexCosts ones_costs() {
  TimingAnnexCosts c;
  for (auto& v : c.by_class) v = 1;
  return c;
}

bool timing_annex_switched_on(const exec::LaunchEnv& env) {
  return env.timing_annex && !(env.timing_annex[0] == '0' && env.timing_annex[1] == '\0');
}

bool apply_timing_annex(const std::string& profile_id, const exec::LaunchEnv& env, exec::LaunchConfig& cfg) {
  if (!timing_annex_switched_on(env)) return false;
  cfg.timing_annex = true;
  cfg.timing_costs = ones_costs();
  if (const char* yaml = embedded_profile_yaml(profile_id)) {
    if (const auto annex = parse_timing_annex(yaml, profile_id)) cfg.timing_costs = costs_of(*annex);
  }
  return true;
}

}  // namespace vgpu::turbo
