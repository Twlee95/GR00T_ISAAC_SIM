#pragma once
#include <string_view>

namespace sonic_sim {
// Selected reference, not a network receipt or a requested input mode.  Both
// official SONIC paths are valid simulation references: mode 2 is the streamed
// 24-joint SMPL path, while planner_motion uses the joint/VR3-point encoders.
inline bool ReferenceReady(std::string_view name, int mode, bool play,
                           int frames, int frame, int joints, int poses) {
  const bool cursor_ready = play && frames > 0 && frame >= 0 && frame < frames;
  if (!cursor_ready) return false;
  if (name == "streamed") {
    return mode == 2 && joints == 24 && poses == 21;
  }
  return name == "planner_motion" && (mode == 0 || mode == 1);
}

inline bool SmplReferenceReady(std::string_view name, int mode, bool play,
                               int frames, int frame, int joints, int poses) {
  return name == "streamed" &&
         ReferenceReady(name, mode, play, frames, frame, joints, poses);
}
}  // namespace sonic_sim
