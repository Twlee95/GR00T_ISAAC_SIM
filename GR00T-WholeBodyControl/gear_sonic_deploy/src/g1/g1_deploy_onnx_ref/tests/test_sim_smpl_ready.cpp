#include "../include/sim_smpl_ready.hpp"
#include <cassert>
int main() {
  using sonic_sim::ReferenceReady;
  using sonic_sim::SmplReferenceReady;
  assert(SmplReferenceReady("streamed", 2, true, 5, 0, 24, 21));
  assert(SmplReferenceReady("streamed", 2, true, 5, 4, 24, 21));
  assert(!SmplReferenceReady("temporary_motion", 2, true, 5, 0, 24, 21));
  assert(!SmplReferenceReady("streamed", 0, true, 5, 0, 24, 21));
  assert(!SmplReferenceReady("streamed", 2, false, 5, 0, 24, 21));
  assert(!SmplReferenceReady("streamed", 2, true, 0, 0, 24, 21));
  assert(!SmplReferenceReady("streamed", 2, true, 5, -1, 24, 21));
  assert(!SmplReferenceReady("streamed", 2, true, 5, 5, 24, 21));
  assert(!SmplReferenceReady("streamed", 2, true, 5, 0, 0, 21));
  assert(!SmplReferenceReady("streamed", 2, true, 5, 0, 24, 0));
  assert(ReferenceReady("planner_motion", 0, true, 64, 0, 0, 0));
  assert(ReferenceReady("planner_motion", 1, true, 64, 63, 0, 0));
  assert(!ReferenceReady("planner_motion", 2, true, 64, 0, 24, 21));
  assert(!ReferenceReady("planner_motion", 1, false, 64, 0, 0, 0));
  assert(!ReferenceReady("planner_motion", 1, true, 0, 0, 0, 0));
  assert(!ReferenceReady("forward_lunge", 0, true, 64, 0, 0, 0));
}
