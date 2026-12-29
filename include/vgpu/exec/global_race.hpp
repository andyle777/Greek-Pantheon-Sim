// VGPU_RACE on global memory: two blocks of one launch touching the same byte with nothing ordering them, at least one writing.
// One instance per launch, shared by nothing else; both engines feed it (src/sass/exec.cpp, src/exec/interpreter.cpp).
//
// Nothing orders two blocks but what they synchronise on, so this is happens-before with a clock per block:
//   * a fence (membar.gl / sys, __threadfence) takes a snapshot of what the block has done and seen;
//   * a synchronising write -- an atomic, or a volatile / release store -- publishes that snapshot on its word;
//   * a synchronising read -- an atomic, or a volatile / acquire load -- takes in what its word has published.
// Synchronising accesses do not conflict with each other. Where the rule had to lean, it leans towards silence: a reader needs no
// fence of its own, a fence by any warp covers the block, a store that leaves the bytes as they were is not reported (unless
// VGPU_RACE=2), and only two readers of a byte are remembered.
#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace vgpu::exec {

class GlobalRaces {
 public:
  struct Conflict {
    const char* what = nullptr;   // "write-write race", "write-read race", "read-write race"
    uint64_t address = 0;         // the first byte in conflict
    uint32_t other = 0;           // the other block, by linear id
  };

  // `silent`: a plain store of the bytes already there. Returns true, with `out` filled, on the first conflicting byte.
  bool access(uint32_t block, uint64_t addr, uint32_t bytes, bool write, bool sync, bool silent, Conflict* out) {
    std::lock_guard<std::mutex> lock(mutex_);
    Block& me = blocks_[block];
    if (sync && !write) {
      for (uint64_t w = addr >> 2; w <= (addr + bytes - 1) >> 2; ++w)
        if (const auto it = published_.find(w); it != published_.end()) join(me.seen, it->second);
    }
    bool found = false;
    const Stamp now{block + 1, me.clock};
    for (uint64_t a = addr; a < addr + bytes; ++a) {
      auto it = words_.find(a >> 2);
      if (it == words_.end()) {
        if (words_.size() >= kMaxWords) continue;   // past the cap, new words are not watched
        it = words_.emplace(a >> 2, Word{}).first;
      }
      Byte& b = it->second[a & 3];
      const auto racing = [&](const Stamp& s) {
        if (!s.block || s.block == now.block) return false;
        const auto seen = me.seen.find(s.block - 1);
        return seen == me.seen.end() || seen->second < s.clock;
      };
      const auto report = [&](const char* what, const Stamp& s) {
        if (!found && out) *out = {what, a, s.block - 1};
        found = true;
      };
      if (!silent) {
        if (!sync && racing(b.atomic)) report(write ? "write-write race" : "write-read race", b.atomic);
        if (racing(b.write) && !(b.write_silent && !write)) report(write ? "write-write race" : "write-read race", b.write);
        if (write)
          for (const Stamp& r : b.reads)
            if (racing(r)) report("read-write race", r);
      }
      if (write) {
        if (sync) {
          b.atomic = now;
        } else if (!silent || !b.write.block || b.write_silent) {   // (a store that changed nothing does not hide one that did)
          b.write = now;
          b.write_silent = silent;
        }
      } else if (!sync) {
        // This block's slot, else a free one or one whose reader is ordered before this; else the reader is not remembered.
        Stamp* slot = nullptr;
        for (Stamp& r : b.reads)
          if (r.block == now.block) slot = &r;
        for (Stamp& r : b.reads)
          if (!slot && !racing(r)) slot = &r;
        if (slot) *slot = now;
      }
    }
    if (sync && write && !me.released.empty())
      for (uint64_t w = addr >> 2; w <= (addr + bytes - 1) >> 2; ++w) join(published_[w], me.released);
    return found;
  }

  // A device- or system-wide memory fence by a thread of `block`.
  void fence(uint32_t block) {
    std::lock_guard<std::mutex> lock(mutex_);
    Block& me = blocks_[block];
    me.released = me.seen;
    me.released[block] = me.clock++;   // what the block does from here on is not covered
  }

  // A barrier across blocks (a cluster's sync): each has seen what all of them had done.
  template <class Ids>
  void barrier(const Ids& ids) {
    std::lock_guard<std::mutex> lock(mutex_);
    Clocks all;
    for (const uint32_t id : ids) {
      Block& b = blocks_[id];
      join(all, b.seen);
      all[id] = b.clock++;
    }
    for (const uint32_t id : ids) join(blocks_[id].seen, all);
  }

 private:
  using Clocks = std::unordered_map<uint32_t, uint32_t>;   // block -> the latest of its clock values seen
  struct Block {
    uint32_t clock = 1;
    Clocks seen, released;
  };
  struct Stamp {
    uint32_t block = 0;   // linear id + 1; 0: none
    uint32_t clock = 0;
  };
  struct Byte {
    Stamp write, atomic;
    std::array<Stamp, 2> reads;
    bool write_silent = false;
  };
  using Word = std::array<Byte, 4>;
  static constexpr size_t kMaxWords = size_t{1} << 21;   // 8 MiB of device memory watched

  static void join(Clocks& into, const Clocks& from) {
    for (const auto& [block, clock] : from) {
      uint32_t& c = into[block];
      if (c < clock) c = clock;
    }
  }

  std::mutex mutex_;
  std::unordered_map<uint32_t, Block> blocks_;
  std::unordered_map<uint64_t, Word> words_;
  std::unordered_map<uint64_t, Clocks> published_;   // by 4-byte word
};

}  // namespace vgpu::exec
