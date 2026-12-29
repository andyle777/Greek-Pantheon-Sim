// VGPU_WEAK_MEMORY: plain global stores reach other threads late and out of order (PTX engine; docs/config.md).
//
// The PTX memory model lets a thread's writes to different addresses become visible to other threads in any order
// unless a fence, a barrier or a release forces one. Here a plain store waits in this buffer for a few warp turns,
// chosen by the seed, and every other warp reads the old value until it lands. What keeps the outcomes legal:
//   - entries whose bytes overlap land in the order they were made (per-location coherence);
//   - a warp reads its own stores: a load or atomic first lands what of its own overlaps it;
//   - a fence, barrier, release and every other instruction that could order or touch memory first lands all of the
//     warp's entries (stronger than PTX needs, which is always allowed);
//   - an entry lands after a bounded number of turns, so a spin on a flag ends, and all land when the grid ends.
// Landing is one write to the one device memory, so two other warps never disagree on the order.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace vgpu::exec {

class WeakMemory {
 public:
  using Write = std::function<void(uint64_t addr, uint32_t size, uint64_t value)>;
  static constexpr uint64_t kMaxDelay = 32;     // warp turns
  static constexpr size_t kMaxPending = 256;    // older entries land first beyond this

  WeakMemory(uint64_t seed, Write write) : state_(seed), write_(std::move(write)) {}

  void put(uint64_t writer, uint64_t addr, uint32_t size, uint64_t value) {
    pending_.push_back({writer, addr, size, value, now_ + 1 + next() % kMaxDelay, false});
    if (pending_.size() > kMaxPending) {
      pending_.front().land = true;
      land_marked();
    }
  }
  // One warp turn has begun: lands what is due.
  void tick() {
    ++now_;
    for (Entry& e : pending_) e.land = e.due <= now_;
    land_marked();
  }
  // `writer`'s entries, all of them.
  void flush_writer(uint64_t writer) {
    for (Entry& e : pending_) e.land = e.writer == writer;
    land_marked();
  }
  // `writer`'s entries that share a byte with [addr, addr + size).
  void flush_overlap(uint64_t writer, uint64_t addr, uint32_t size) {
    for (Entry& e : pending_) e.land = e.writer == writer && overlaps(e, addr, size);
    land_marked();
  }
  void flush_all() {
    for (Entry& e : pending_) e.land = true;
    land_marked();
  }
  size_t pending() const { return pending_.size(); }

 private:
  struct Entry {
    uint64_t writer, addr;
    uint32_t size;
    uint64_t value, due;
    bool land;
  };
  static bool overlaps(const Entry& e, uint64_t addr, uint32_t size) { return e.addr < addr + size && addr < e.addr + e.size; }
  uint64_t next() {   // splitmix64
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  // Lands the marked entries, oldest first, after marking every older entry that overlaps a marked one.
  void land_marked() {
    bool any = false;
    for (size_t i = pending_.size(); i-- > 0;) {
      if (!pending_[i].land) continue;
      any = true;
      for (size_t j = 0; j < i; ++j)
        if (overlaps(pending_[j], pending_[i].addr, pending_[i].size)) pending_[j].land = true;
    }
    if (!any) return;
    size_t keep = 0;
    for (size_t i = 0; i < pending_.size(); ++i) {
      if (pending_[i].land) write_(pending_[i].addr, pending_[i].size, pending_[i].value);
      else pending_[keep++] = pending_[i];
    }
    pending_.resize(keep);
  }

  uint64_t state_, now_ = 0;
  Write write_;
  std::vector<Entry> pending_;
};

}  // namespace vgpu::exec
