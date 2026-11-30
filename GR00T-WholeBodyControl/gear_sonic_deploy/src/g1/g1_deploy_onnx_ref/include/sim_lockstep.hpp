#pragma once

// Optional simulation-only protocol. These fields are reserved in the Unitree
// HG IDL; never enable this protocol on a physical robot interface.
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sonic_sim {
constexpr uint32_t kMagic = 0x534F4E31;  // SON1
constexpr uint32_t kPolicyStep = 1;

inline void ValidateOptions(bool enabled, const std::string& interface, bool disable_crc) {
  if (enabled && (interface != "lo" || !disable_crc)) {
    throw std::invalid_argument("--sim-lockstep requires interface lo and --disable-crc-check");
  }
}

inline uint64_t Sequence(const std::array<uint32_t, 4>& reserve) {
  if (reserve[0] != kMagic || reserve[3] != kPolicyStep) return 0;
  return static_cast<uint64_t>(reserve[1]) | (static_cast<uint64_t>(reserve[2]) << 32);
}

inline std::array<uint32_t, 4> Acknowledge(uint64_t sequence) {
  if (sequence == 0) return {};
  return {kMagic, static_cast<uint32_t>(sequence), static_cast<uint32_t>(sequence >> 32), kPolicyStep};
}

// Owned only by the control thread. Duplicate heartbeats, old/out-of-order
// messages, and untagged physical LowState messages never advance inference.
class StepGate {
 public:
  bool TryConsume(const std::array<uint32_t, 4>& reserve) {
    const uint64_t sequence = Sequence(reserve);
    if (sequence == 0 || sequence <= last_sequence_) return false;
    last_sequence_ = sequence;
    return true;
  }
  uint64_t last_sequence() const { return last_sequence_; }

 private:
  uint64_t last_sequence_ = 0;
};
}  // namespace sonic_sim
