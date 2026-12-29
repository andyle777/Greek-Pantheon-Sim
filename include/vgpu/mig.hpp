// Multi-Instance GPU (MIG) partitions of the A100 and H100 profiles: which
// GPU instance profiles a card offers, the instances that exist on it, and the
// MIG devices (compute instances) a CUDA program can be shown.
//
// The profile figures are DOCUMENTED or inferred, never measured here (no card
// of ours has run MIG): nvidia/docs/mig.md says which is which.
//
// State is one file per GPU in the machine's runtime directory, beside the
// telemetry and the volatile ECC counts: every process of a session sees it,
// and a new machine starts with MIG off.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vgpu::mig {

inline constexpr unsigned kComputeSlices = 7;  // of one GPU
inline constexpr unsigned kMemorySlices = 8;

struct GpuProfile {
  unsigned id;            // nvidia-smi's profile ID (19, 14, 9, ...)
  unsigned nvml;          // NVML_GPU_INSTANCE_PROFILE_*
  const char* name;       // "1g.5gb"
  unsigned slices;        // compute slices
  unsigned memory_slices; // of kMemorySlices
  unsigned sms;
  uint64_t memory_mib;
  unsigned instances;     // how many a card holds
  unsigned start_step;    // placements start at multiples of this
  unsigned dec, enc, ce, jpeg, ofa;
  unsigned first_gi;      // the lowest GPU instance ID instances of it take
};

struct ComputeInstance {
  unsigned id, slices, start;
};
struct GpuInstance {
  unsigned id, profile, start;  // profile: GpuProfile::id
  std::vector<ComputeInstance> compute;
};
struct State {
  bool enabled = false;
  bool touched = false;  // MIG mode has been set on this GPU in this machine
  std::vector<GpuInstance> gpu;
};

// One compute instance, as CUDA and NVML see a MIG device.
struct MigDevice {
  unsigned gi, ci;
  std::string name;  // "3g.20gb", or "1c.3g.20gb" for a part of an instance
  std::string uuid;  // "MIG-...": stable for a GPU, GI and CI
  uint64_t memory_bytes;  // the GPU instance's: its compute instances share it
  unsigned sms;
  unsigned gi_slices, ci_slices;
};

enum class Status { Ok, NotSupported, NotFound, NotEnabled, NoRoom, InUse, Invalid };

// The GPU instance profiles of a device profile id ("nvidia/a100"); empty for
// a card without MIG.
const std::vector<GpuProfile>& profiles(const std::string& device_id);
// The device profile id of a device's marketing name, for the tools that see
// only telemetry. Empty for a card without MIG.
std::string device_id_for_name(const std::string& model);
const GpuProfile* find_profile(const std::string& device_id, unsigned profile_id);

State load(const std::string& gpu_uuid);
// The MIG devices of a GPU, in GI then CI order.
std::vector<MigDevice> devices(const std::string& device_id, const std::string& gpu_uuid);

// Each changes the GPU's state file under a lock. `busy` questions (a process
// on the instance) are the caller's, which has the telemetry.
Status set_mode(const std::string& device_id, const std::string& gpu_uuid, bool enabled);
// start: a memory slice, or -1 for the first free placement.
Status create_gpu_instance(const std::string& device_id, const std::string& gpu_uuid, unsigned profile_id,
                           int start, unsigned* gi);
Status destroy_gpu_instance(const std::string& gpu_uuid, unsigned gi);  // InUse while it has compute instances
Status create_compute_instance(const std::string& device_id, const std::string& gpu_uuid, unsigned gi,
                               unsigned slices, unsigned* ci);
Status destroy_compute_instance(const std::string& gpu_uuid, unsigned gi, unsigned ci);
// Free placements (memory slice starts) a profile has on the GPU as it is now.
std::vector<unsigned> free_placements(const std::string& device_id, const State& state, const GpuProfile& p);
unsigned remaining(const std::string& device_id, const State& state, const GpuProfile& p);

// NVML_COMPUTE_INSTANCE_PROFILE_* of `slices` compute slices, and back.
unsigned compute_profile_id(unsigned slices);
unsigned compute_profile_slices(unsigned profile_id);  // 0: no such profile
// "1c.3g.20gb", or the GPU instance's name when the slices are all of it.
std::string compute_name(const GpuProfile& p, unsigned slices);
// The SMs of `slices` of an instance's compute slices.
unsigned compute_sms(const GpuProfile& p, unsigned slices);

}  // namespace vgpu::mig
