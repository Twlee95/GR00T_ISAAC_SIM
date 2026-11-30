#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string_view>

#include "sim_smpl_ready.hpp"

namespace sonic_sim {
constexpr uint32_t kAsyncMagic = 0x534F4E32;  // SON2
constexpr uint32_t kAsyncInferenceComplete = 1;

enum class RequestedReference { None, Streamed, Planner };

inline void ValidateAsyncOptions(bool enabled, bool lockstep, std::string_view interface,
                                 bool disable_crc, std::string_view input_type) {
  if (enabled && (lockstep || interface != "lo" || !disable_crc || input_type != "zmq_manager")) {
    throw std::invalid_argument(
        "--sim-async-startup requires lo, --disable-crc-check and --input-type zmq_manager, without --sim-lockstep");
  }
}

inline bool SelectedReferenceMatches(RequestedReference requested, std::string_view name, int mode,
                                     bool play, int frames, int frame, int joints, int poses) {
  const bool type_matches = (requested == RequestedReference::Streamed && name == "streamed") ||
                            (requested == RequestedReference::Planner && name == "planner_motion");
  return type_matches && ReferenceReady(name, mode, play, frames, frame, joints, poses);
}

inline uint64_t AsyncInferenceTimestamp(std::chrono::steady_clock::time_point sample_start) {
  // On Linux steady_clock uses the same CLOCK_MONOTONIC epoch as Python's
  // monotonic_ns(), including when the policy child is replaced on Reset.
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      sample_start.time_since_epoch()).count();
}

inline std::array<uint32_t, 4> AsyncInferenceReserve(uint64_t sequence) {
  return {kAsyncMagic, static_cast<uint32_t>(sequence), static_cast<uint32_t>(sequence >> 32),
          sequence == 0 ? 0u : kAsyncInferenceComplete};
}
}  // namespace sonic_sim
