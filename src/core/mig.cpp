#include "vgpu/mig.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "vgpu/telemetry.hpp"

namespace vgpu::mig {

namespace {

// Columns: id, nvml, name, compute slices, memory slices, SMs, MiB, instances,
// placement step, DEC, ENC, CE, JPEG, OFA, first GI ID.
// A100 40GB: NVIDIA's MIG user guide, its `nvidia-smi mig -lgip` and -lgipp
// listings (documented).
const std::vector<GpuProfile> kA100_40 = {
    {19, 0, "1g.5gb", 1, 1, 14, 4864, 7, 1, 0, 0, 1, 0, 0, 7},
    {20, 7, "1g.5gb+me", 1, 1, 14, 4864, 1, 1, 1, 0, 1, 1, 1, 7},
    {15, 9, "1g.10gb", 1, 2, 14, 9856, 4, 2, 1, 0, 1, 0, 0, 3},
    {14, 1, "2g.10gb", 2, 2, 28, 9856, 3, 2, 1, 0, 2, 0, 0, 3},
    {9, 2, "3g.20gb", 3, 4, 42, 19968, 2, 4, 2, 0, 3, 0, 0, 1},
    {5, 3, "4g.20gb", 4, 4, 56, 19968, 1, 4, 2, 0, 4, 0, 0, 1},
    {0, 4, "7g.40gb", 7, 8, 98, 40192, 1, 8, 5, 0, 7, 1, 1, 0},
};
// A100 80GB: names and fractions documented; SMs and engines are the 40GB
// part's (same GA100), memory twice its (inferred).
const std::vector<GpuProfile> kA100_80 = {
    {19, 0, "1g.10gb", 1, 1, 14, 9728, 7, 1, 0, 0, 1, 0, 0, 7},
    {20, 7, "1g.10gb+me", 1, 1, 14, 9728, 1, 1, 1, 0, 1, 1, 1, 7},
    {15, 9, "1g.20gb", 1, 2, 14, 19712, 4, 2, 1, 0, 1, 0, 0, 3},
    {14, 1, "2g.20gb", 2, 2, 28, 19712, 3, 2, 1, 0, 2, 0, 0, 3},
    {9, 2, "3g.40gb", 3, 4, 42, 39936, 2, 4, 2, 0, 3, 0, 0, 1},
    {5, 3, "4g.40gb", 4, 4, 56, 39936, 1, 4, 2, 0, 4, 0, 0, 1},
    {0, 4, "7g.80gb", 7, 8, 98, 80384, 1, 8, 5, 0, 7, 1, 1, 0},
};
// H100 SXM5 80GB: names and fractions documented (user guide); SMs and MiB of
// 1g.10gb, 2g.20gb and 3g.40gb documented (NVIDIA GPU Operator's MIG labels);
// the other rows' SMs and MiB inferred from those. Engine counts are not
// recorded (zero).
const std::vector<GpuProfile> kH100_80 = {
    {19, 0, "1g.10gb", 1, 1, 16, 9984, 7, 1, 0, 0, 0, 0, 0, 7},
    {20, 7, "1g.10gb+me", 1, 1, 16, 9984, 1, 1, 0, 0, 0, 0, 0, 7},
    {15, 9, "1g.20gb", 1, 2, 16, 20096, 4, 2, 0, 0, 0, 0, 0, 3},
    {14, 1, "2g.20gb", 2, 2, 32, 20096, 3, 2, 0, 0, 0, 0, 0, 3},
    {9, 2, "3g.40gb", 3, 4, 60, 40320, 2, 4, 0, 0, 0, 0, 0, 1},
    {5, 3, "4g.40gb", 4, 4, 64, 40320, 1, 4, 0, 0, 0, 0, 0, 1},
    {0, 4, "7g.80gb", 7, 8, 132, 80640, 1, 8, 0, 0, 0, 0, 0, 0},
};

struct Card {
  const char* id;
  const char* model;
  const std::vector<GpuProfile>* profiles;
};
const Card kCards[] = {
    {"nvidia/a100", "NVIDIA A100-SXM4-80GB", &kA100_80},
    {"nvidia/a100-80gb-pcie", "NVIDIA A100 80GB PCIe", &kA100_80},
    {"nvidia/a100-sxm4-40gb", "NVIDIA A100-SXM4-40GB", &kA100_40},
    {"nvidia/h100", "NVIDIA H100 80GB HBM3", &kH100_80},
};

std::string state_path(const std::string& uuid) { return telemetry::default_path() + "/mig-" + uuid; }

State parse(std::istream& in) {
  State s;
  std::string line, word;
  while (std::getline(in, line)) {
    std::istringstream l(line);
    l >> word;
    if (word == "enabled") {
      int v = 0;
      l >> v;
      s.enabled = v != 0;
      s.touched = true;
    } else if (word == "gi") {
      GpuInstance g{};
      if (l >> g.id >> g.profile >> g.start) s.gpu.push_back(g);
    } else if (word == "ci") {
      unsigned gi = 0;
      ComputeInstance c{};
      if (l >> gi >> c.id >> c.slices >> c.start)
        for (GpuInstance& g : s.gpu)
          if (g.id == gi) g.compute.push_back(c);
    }
  }
  return s;
}

// Loads, lets `change` edit, and replaces the file whole, under the GPU's lock.
template <class F>
Status edit(const std::string& uuid, F change) {
  const std::string path = state_path(uuid);
  ::mkdir(telemetry::default_path().c_str(), 0700);
  const int lock = ::open((path + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
  if (lock < 0) return Status::Invalid;
  ::flock(lock, LOCK_EX);
  State s = load(uuid);
  Status r = change(s);
  if (r == Status::Ok) {
    const std::string tmp = path + ".tmp";
    {
      std::ofstream out(tmp, std::ios::trunc);
      out << "enabled " << (s.enabled ? 1 : 0) << '\n';
      for (const GpuInstance& g : s.gpu) {
        out << "gi " << g.id << ' ' << g.profile << ' ' << g.start << '\n';
        for (const ComputeInstance& c : g.compute)
          out << "ci " << g.id << ' ' << c.id << ' ' << c.slices << ' ' << c.start << '\n';
      }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) r = Status::Invalid;
  }
  ::close(lock);
  return r;
}

GpuInstance* find_gi(State& s, unsigned gi) {
  for (GpuInstance& g : s.gpu)
    if (g.id == gi) return &g;
  return nullptr;
}

std::string mig_uuid(const std::string& gpu_uuid, unsigned gi, unsigned ci) {
  const std::string key = gpu_uuid + "/" + std::to_string(gi) + "/" + std::to_string(ci);
  uint64_t a = 1469598103934665603ull, b = 0x9E3779B97F4A7C15ull;
  for (const char c : key) {
    a = (a ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    b = (b ^ static_cast<unsigned char>(c)) * 0x100000001B5ull;
  }
  char out[48];
  std::snprintf(out, sizeof out, "MIG-%08x-%04x-5%03x-%04x-%012llx", static_cast<unsigned>(a >> 32),
                static_cast<unsigned>(a >> 16) & 0xFFFF, static_cast<unsigned>(a) & 0x0FFF,
                0x8000 | (static_cast<unsigned>(b >> 48) & 0x3FFF),
                static_cast<unsigned long long>(b & 0xFFFFFFFFFFFFull));
  return out;
}

}  // namespace

const std::vector<GpuProfile>& profiles(const std::string& device_id) {
  static const std::vector<GpuProfile> none;
  for (const Card& c : kCards)
    if (device_id == c.id) return *c.profiles;
  return none;
}

std::string device_id_for_name(const std::string& model) {
  for (const Card& c : kCards)
    if (model == c.model) return c.id;
  return "";
}

const GpuProfile* find_profile(const std::string& device_id, unsigned profile_id) {
  for (const GpuProfile& p : profiles(device_id))
    if (p.id == profile_id) return &p;
  return nullptr;
}

State load(const std::string& gpu_uuid) {
  std::ifstream in(state_path(gpu_uuid));
  return in ? parse(in) : State{};
}

unsigned compute_profile_id(unsigned slices) {
  switch (slices) {
    case 1: return 0;
    case 2: return 1;
    case 3: return 2;
    case 4: return 3;
    default: return 4;
  }
}
unsigned compute_profile_slices(unsigned profile_id) {
  static const unsigned slices[] = {1, 2, 3, 4, 7};
  return profile_id < 5 ? slices[profile_id] : 0;
}
std::string compute_name(const GpuProfile& p, unsigned slices) {
  return slices == p.slices ? std::string(p.name) : std::to_string(slices) + "c." + p.name;
}
unsigned compute_sms(const GpuProfile& p, unsigned slices) { return p.sms * slices / p.slices; }

std::vector<MigDevice> devices(const std::string& device_id, const std::string& gpu_uuid) {
  std::vector<MigDevice> out;
  State s = load(gpu_uuid);
  if (!s.enabled) return out;
  std::sort(s.gpu.begin(), s.gpu.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
  for (const GpuInstance& g : s.gpu) {
    const GpuProfile* p = find_profile(device_id, g.profile);
    if (!p) continue;
    for (const ComputeInstance& c : g.compute)
      out.push_back({g.id, c.id, compute_name(*p, c.slices), mig_uuid(gpu_uuid, g.id, c.id),
                     p->memory_mib << 20, compute_sms(*p, c.slices), p->slices, c.slices});
  }
  return out;
}

Status set_mode(const std::string& device_id, const std::string& gpu_uuid, bool enabled) {
  if (profiles(device_id).empty()) return Status::NotSupported;
  return edit(gpu_uuid, [&](State& s) {
    s.enabled = enabled;
    if (!enabled) s.gpu.clear();
    return Status::Ok;
  });
}

std::vector<unsigned> free_placements(const std::string& device_id, const State& s, const GpuProfile& p) {
  std::vector<unsigned> out;
  bool memory[kMemorySlices] = {};
  unsigned compute = 0, same = 0;
  for (const GpuInstance& g : s.gpu) {
    const GpuProfile* q = find_profile(device_id, g.profile);
    if (!q) continue;
    for (unsigned i = g.start; i < g.start + q->memory_slices && i < kMemorySlices; ++i) memory[i] = true;
    compute += q->slices;
    if (q->id == p.id) ++same;
  }
  if (compute + p.slices > kComputeSlices || same >= p.instances) return out;
  // The last memory slice is reachable only by an instance that takes half or
  // all of them: a 1g or 2g instance starts below 7 (the user guide's -lgipp).
  const unsigned end = p.memory_slices >= 4 ? kMemorySlices : kComputeSlices - (p.memory_slices == 2 ? 1 : 0);
  for (unsigned at = 0; at + p.memory_slices <= end; at += p.start_step) {
    bool free = true;
    for (unsigned i = at; i < at + p.memory_slices; ++i) free = free && !memory[i];
    if (free) out.push_back(at);
  }
  return out;
}

unsigned remaining(const std::string& device_id, const State& state, const GpuProfile& p) {
  State s = state;
  unsigned n = 0;
  for (std::vector<unsigned> at = free_placements(device_id, s, p); !at.empty();
       at = free_placements(device_id, s, p), ++n)
    s.gpu.push_back({1000 + n, p.id, at.front(), {}});
  return n;
}

Status create_gpu_instance(const std::string& device_id, const std::string& gpu_uuid, unsigned profile_id,
                           int start, unsigned* gi) {
  const GpuProfile* p = find_profile(device_id, profile_id);
  if (!p) return profiles(device_id).empty() ? Status::NotSupported : Status::NotFound;
  return edit(gpu_uuid, [&](State& s) {
    if (!s.enabled) return Status::NotEnabled;
    const std::vector<unsigned> at = free_placements(device_id, s, *p);
    if (at.empty()) return Status::NoRoom;
    unsigned where = at.front();
    if (start >= 0) {
      if (std::find(at.begin(), at.end(), static_cast<unsigned>(start)) == at.end()) return Status::NoRoom;
      where = static_cast<unsigned>(start);
    }
    unsigned id = p->first_gi;
    while (find_gi(s, id)) ++id;
    s.gpu.push_back({id, p->id, where, {}});
    if (gi) *gi = id;
    return Status::Ok;
  });
}

Status destroy_gpu_instance(const std::string& gpu_uuid, unsigned gi) {
  return edit(gpu_uuid, [&](State& s) {
    for (auto it = s.gpu.begin(); it != s.gpu.end(); ++it)
      if (it->id == gi) {
        if (!it->compute.empty()) return Status::InUse;
        s.gpu.erase(it);
        return Status::Ok;
      }
    return Status::NotFound;
  });
}

Status create_compute_instance(const std::string& device_id, const std::string& gpu_uuid, unsigned gi,
                               unsigned slices, unsigned* ci) {
  return edit(gpu_uuid, [&](State& s) {
    GpuInstance* g = find_gi(s, gi);
    const GpuProfile* p = g ? find_profile(device_id, g->profile) : nullptr;
    if (!p) return Status::NotFound;
    if (slices == 0 || slices > p->slices) return Status::Invalid;
    bool used[kComputeSlices] = {};
    for (const ComputeInstance& c : g->compute)
      for (unsigned i = c.start; i < c.start + c.slices && i < kComputeSlices; ++i) used[i] = true;
    for (unsigned at = 0; at + slices <= p->slices; ++at) {
      bool free = true;
      for (unsigned i = at; i < at + slices; ++i) free = free && !used[i];
      if (!free) continue;
      unsigned id = 0;
      while (std::any_of(g->compute.begin(), g->compute.end(), [&](const auto& c) { return c.id == id; })) ++id;
      g->compute.push_back({id, slices, at});
      if (ci) *ci = id;
      return Status::Ok;
    }
    return Status::NoRoom;
  });
}

Status destroy_compute_instance(const std::string& gpu_uuid, unsigned gi, unsigned ci) {
  return edit(gpu_uuid, [&](State& s) {
    if (GpuInstance* g = find_gi(s, gi))
      for (auto it = g->compute.begin(); it != g->compute.end(); ++it)
        if (it->id == ci) {
          g->compute.erase(it);
          return Status::Ok;
        }
    return Status::NotFound;
  });
}

}  // namespace vgpu::mig
