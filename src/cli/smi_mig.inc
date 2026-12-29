// `nvidia-smi -mig` and `nvidia-smi mig ...` (included by smi.cpp), in the
// forms NVIDIA's MIG user guide shows. Profiles and state: vgpu/mig.hpp.
namespace {

namespace mig = vgpu::mig;
using vgpu::telemetry::DeviceSample;

void print_mig_list(const DeviceSample& d) {
  unsigned n = 0;
  for (const auto& m : mig::devices(mig::device_id_for_name(d.name), d.uuid))
    std::printf("  MIG %-11s Device %2u: (UUID: %s)\n", m.name.c_str(), n++, m.uuid.c_str());
}

int set_mig_mode(bool on, const std::string& id_spec) {
  vgpu::telemetry::Shared snap{};
  if (!read_machine(&snap)) return 1;
  std::vector<uint32_t> sel;
  if (!select_devices(snap, id_spec, &sel)) {
    std::printf("No devices were found\n");
    return 6;
  }
  int rc = 0;
  for (uint32_t i : sel) {
    const auto& d = snap.devices[i];
    const std::string id = mig::device_id_for_name(d.name);
    const char* why = nullptr;
    if (id.empty()) why = "Not Supported";
    else if (d.proc_count) why = "In use by another client";
    else if (mig::set_mode(id, d.uuid, on) != mig::Status::Ok) why = "Unknown Error";
    if (why) {
      std::printf("Unable to %s MIG Mode for GPU %s: %s\n", on ? "enable" : "disable", d.bus_id, why);
      rc = id.empty() ? 3 : 19;
    } else {
      std::printf("%s MIG Mode for GPU %s\n", on ? "Enabled" : "Disabled", d.bus_id);
    }
  }
  std::printf("All done.\n");
  return rc;
}

const char* mig_reason(mig::Status s) {
  switch (s) {
    case mig::Status::NoRoom: return "Insufficient Resources";
    case mig::Status::InUse: return "In use by another client";
    case mig::Status::NotFound: return "Not Found";
    case mig::Status::NotEnabled:
    case mig::Status::NotSupported: return "Not Supported";
    default: return "Invalid Argument";
  }
}

// A profile by its ID or its name, with or without "MIG ".
const mig::GpuProfile* profile_named(const std::string& id, std::string token) {
  if (token.rfind("MIG ", 0) == 0) token.erase(0, 4);
  for (const auto& p : mig::profiles(id))
    if (token == std::to_string(p.id) || token == p.name) return &p;
  return nullptr;
}
// Compute slices of a compute instance profile in an instance of `p`: an ID, or a name.
unsigned compute_named(const mig::GpuProfile& p, std::string token) {
  if (token.rfind("MIG ", 0) == 0) token.erase(0, 4);
  for (unsigned n = 1; n <= p.slices; ++n)
    if (mig::compute_profile_slices(mig::compute_profile_id(n)) == n &&
        (token == std::to_string(mig::compute_profile_id(n)) || token == mig::compute_name(p, n)))
      return n;
  return 0;
}

bool mig_process(const DeviceSample& d, unsigned gi, int ci) {
  for (uint32_t i = 0; i < d.proc_count && i < vgpu::telemetry::kMaxProcs; ++i)
    if (d.procs[i].mig_gi == gi + 1 && (ci < 0 || d.procs[i].mig_ci == static_cast<unsigned>(ci) + 1)) return true;
  return false;
}

int cmd_mig(const std::vector<std::string>& args) {
  std::string action, spec, id_spec;
  int only_gi = -1, only_ci = -1;
  bool with_ci = false;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto value = [&](std::string* out) {
      if (i + 1 >= args.size() || args[i + 1].rfind("-", 0) == 0) return false;
      *out = args[++i];
      return true;
    };
    std::string v;
    unsigned long n = 0;
    if (a == "-i" || a == "--id") {
      if (!value(&id_spec)) return std::printf("Option %s needs a value\n", a.c_str()), 2;
    } else if (a == "-gi" || a == "--gpu-instance-id" || a == "-ci" || a == "--compute-instance-id") {
      if (!value(&v) || v.find_first_not_of("0123456789") != std::string::npos || v.size() > 3)
        return std::printf("Option %s needs an instance ID\n", a.c_str()), 2;
      n = std::stoul(v);
      (a == "-gi" || a == "--gpu-instance-id" ? only_gi : only_ci) = static_cast<int>(n);
    } else if (a == "-C" || a == "--default-compute-instance") {
      with_ci = true;
    } else if (a == "-lgip" || a == "-lgipp" || a == "-lgi" || a == "-dgi" || a == "-lcip" || a == "-lci" || a == "-dci") {
      action = a;
    } else if (a == "-cgi" || a == "-cci") {
      action = a;
      // The profile list may hold names with spaces, comma-separated.
      if (!value(&spec) && a == "-cgi") return std::printf("-cgi needs a profile ID or name\n"), 2;
    } else {
      std::printf("Option \"%s\" is not recognized.\n", a.c_str());
      return 2;
    }
  }
  if (action.empty()) return std::printf("usage: nvidia-smi mig [-i GPU] -lgip|-lgipp|-cgi LIST [-C]|-lgi|-dgi|-lcip|-cci [LIST]|-lci|-dci\n"), 2;
  vgpu::telemetry::Shared snap{};
  if (!read_machine(&snap)) return 1;
  std::vector<uint32_t> sel;
  if (!select_devices(snap, id_spec, &sel)) {
    std::printf("No devices were found\n");
    return 6;
  }
  std::vector<std::string> wanted;
  for (size_t at = 0; at < spec.size();) {
    const size_t comma = std::min(spec.find(',', at), spec.size());
    wanted.push_back(spec.substr(at, comma - at));
    at = comma + 1;
  }
  int rc = 0, found = 0;
  for (uint32_t g : sel) {
    const DeviceSample& d = snap.devices[g];
    const std::string id = mig::device_id_for_name(d.name);
    const mig::State state = id.empty() ? mig::State{} : mig::load(d.uuid);
    if (!state.enabled) continue;
    if (!found++) {
      if (action == "-lgip")
        std::printf("| GPU  Name             ID    Instances   Memory   P2P   SM   DEC  ENC  CE  JPEG  OFA |\n"
                    "|                                        Free/Total   GiB                                 |\n");
      if (action == "-lgi") std::printf("| GPU  Name             Profile ID  Instance ID  Placement Start:Size |\n");
      if (action == "-lcip") std::printf("| GPU  GI  Name                Profile ID  Free/Total  SM |\n");
      if (action == "-lci") std::printf("| GPU  GI  Name                Profile ID  Instance ID  Placement Start:Size |\n");
    }
    if (action == "-lgip") {
      for (const auto& p : mig::profiles(id))
        std::printf("|%4u  MIG %-12s %3u   %5u/%-5u %7.2f   No  %4u %5u %4u %3u %5u %4u |\n", g, p.name, p.id,
                    mig::remaining(id, state, p), p.instances, static_cast<double>(p.memory_mib) / 1024.0, p.sms, p.dec,
                    p.enc, p.ce, p.jpeg, p.ofa);
    } else if (action == "-lgipp") {
      for (const auto& p : mig::profiles(id)) {
        std::printf("GPU %2u Profile ID %2u Placements: {", g, p.id);
        const char* sep = "";
        for (unsigned at : mig::free_placements(id, mig::State{}, p)) std::printf("%s%u", sep, at), sep = ",";
        std::printf("}:%u\n", p.memory_slices);
      }
    } else if (action == "-cgi") {
      for (const std::string& w : wanted) {
        const mig::GpuProfile* p = profile_named(id, w);
        unsigned gi = 0, ci = 0;
        const mig::Status s = p ? mig::create_gpu_instance(id, d.uuid, p->id, -1, &gi) : mig::Status::NotFound;
        if (s != mig::Status::Ok) {
          std::printf("Unable to create a GPU instance on GPU %2u using profile %s: %s\n", g, w.c_str(), mig_reason(s));
          rc = 1;
          continue;
        }
        std::printf("Successfully created GPU instance ID %2u on GPU %2u using profile MIG %s (ID %2u)\n", gi, g,
                    p->name, p->id);
        if (with_ci && mig::create_compute_instance(id, d.uuid, gi, p->slices, &ci) == mig::Status::Ok)
          std::printf("Successfully created compute instance ID %2u on GPU %2u GPU instance ID %2u using profile MIG %s (ID %2u)\n",
                      ci, g, gi, p->name, mig::compute_profile_id(p->slices));
      }
    } else {
      // The rest work instance by instance.
      for (const mig::GpuInstance& inst : state.gpu) {
        if (only_gi >= 0 && inst.id != static_cast<unsigned>(only_gi)) continue;
        const mig::GpuProfile* p = mig::find_profile(id, inst.profile);
        if (!p) continue;
        unsigned used = 0;
        for (const auto& c : inst.compute) used += c.slices;
        if (action == "-lgi") {
          std::printf("|%4u  MIG %-14s %6u %12u %12u:%u |\n", g, p->name, p->id, inst.id, inst.start, p->memory_slices);
        } else if (action == "-lcip") {
          for (unsigned n = 1; n <= p->slices; ++n)
            if (mig::compute_profile_slices(mig::compute_profile_id(n)) == n)
              std::printf("|%4u %3u  MIG %-18s %4u %8u/%-3u %3u |\n", g, inst.id, mig::compute_name(*p, n).c_str(),
                          mig::compute_profile_id(n), (p->slices - used) / n, p->slices / n, mig::compute_sms(*p, n));
        } else if (action == "-lci") {
          for (const auto& c : inst.compute)
            std::printf("|%4u %3u  MIG %-18s %4u %11u %12u:%u |\n", g, inst.id, mig::compute_name(*p, c.slices).c_str(),
                        mig::compute_profile_id(c.slices), c.id, c.start, c.slices);
        } else if (action == "-cci") {
          std::vector<std::string> list = wanted;
          if (list.empty()) list.push_back(std::to_string(mig::compute_profile_id(p->slices)));
          for (const std::string& w : list) {
            const unsigned n = compute_named(*p, w);
            unsigned ci = 0;
            const mig::Status s = n ? mig::create_compute_instance(id, d.uuid, inst.id, n, &ci) : mig::Status::Invalid;
            if (s != mig::Status::Ok) {
              std::printf("Unable to create a compute instance on GPU %2u GPU instance ID %2u using profile %s: %s\n", g,
                          inst.id, w.c_str(), mig_reason(s));
              rc = 1;
              continue;
            }
            std::printf("Successfully created compute instance ID %2u on GPU %2u GPU instance ID %2u using profile MIG %s (ID %2u)\n",
                        ci, g, inst.id, mig::compute_name(*p, n).c_str(), mig::compute_profile_id(n));
          }
        } else if (action == "-dci") {
          for (const auto& c : inst.compute) {
            if (only_ci >= 0 && c.id != static_cast<unsigned>(only_ci)) continue;
            const mig::Status s = mig_process(d, inst.id, static_cast<int>(c.id))
                                      ? mig::Status::InUse
                                      : mig::destroy_compute_instance(d.uuid, inst.id, c.id);
            if (s == mig::Status::Ok)
              std::printf("Successfully destroyed compute instance ID %2u from GPU %2u GPU instance ID %2u\n", c.id, g, inst.id);
            else
              std::printf("Unable to destroy compute instance ID %2u from GPU %2u GPU instance ID %2u: %s\n", c.id, g,
                          inst.id, mig_reason(s)), rc = 1;
          }
        } else if (action == "-dgi") {
          const mig::Status s = mig::destroy_gpu_instance(d.uuid, inst.id);
          if (s == mig::Status::Ok)
            std::printf("Successfully destroyed GPU instance ID %2u from GPU %2u\n", inst.id, g);
          else
            std::printf("Unable to destroy GPU instance ID %2u from GPU %2u: %s\n", inst.id, g, mig_reason(s)), rc = 1;
        }
      }
    }
  }
  if (!found) {
    std::printf("No MIG-enabled devices found.\n");
    return 6;
  }
  return rc;
}

}  // namespace
