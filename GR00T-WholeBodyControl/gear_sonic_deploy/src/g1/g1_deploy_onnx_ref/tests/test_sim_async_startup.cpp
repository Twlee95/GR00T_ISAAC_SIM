#include "math_utils.hpp"
#include "sim_async_startup.hpp"
#include "state_logger.hpp"

#include <cassert>

void TestInferenceProtocol() {
  using namespace sonic_sim;
  const auto inactive = AsyncInferenceReserve(0);
  assert((inactive == std::array<uint32_t, 4>{0x534F4E32u, 0u, 0u, 0u}));
  const auto complete = AsyncInferenceReserve(0xFEDCBA9876543210ULL);
  assert((complete == std::array<uint32_t, 4>{0x534F4E32u, 0x76543210u, 0xFEDCBA98u, 1u}));
  const auto first = std::chrono::steady_clock::now();
  const auto second = first + std::chrono::nanoseconds(25);
  assert(AsyncInferenceTimestamp(first) > 0);
  assert(AsyncInferenceTimestamp(second) - AsyncInferenceTimestamp(first) == 25);

  ValidateAsyncOptions(false, true, "eth0", false, "keyboard");
  ValidateAsyncOptions(true, false, "lo", true, "zmq_manager");
  const auto valid = [](bool lockstep, std::string_view interface, bool disable_crc, std::string_view input) {
    try {
      ValidateAsyncOptions(true, lockstep, interface, disable_crc, input);
      return true;
    } catch (const std::invalid_argument&) {
      return false;
    }
  };
  assert(!valid(true, "lo", true, "zmq_manager"));
  assert(!valid(false, "eth0", true, "zmq_manager"));
  assert(!valid(false, "lo", false, "zmq_manager"));
  assert(!valid(false, "lo", true, "keyboard"));
}

void TestReferenceSelection() {
  using sonic_sim::RequestedReference;
  using sonic_sim::SelectedReferenceMatches;
  assert(SelectedReferenceMatches(RequestedReference::Streamed, "streamed", 2, true, 6, 0, 24, 21));
  assert(SelectedReferenceMatches(RequestedReference::Planner, "planner_motion", 0, true, 6, 0, 0, 0));
  assert(SelectedReferenceMatches(RequestedReference::Planner, "planner_motion", 1, true, 6, 0, 0, 0));
  assert(!SelectedReferenceMatches(RequestedReference::None, "streamed", 2, true, 6, 0, 24, 21));
  assert(!SelectedReferenceMatches(RequestedReference::Streamed, "temporary_motion", 0, true, 6, 0, 24, 21));
  assert(!SelectedReferenceMatches(RequestedReference::Streamed, "streamed", 0, true, 6, 0, 24, 21));
  assert(!SelectedReferenceMatches(RequestedReference::Streamed, "streamed", 2, false, 6, 0, 24, 21));
  assert(!SelectedReferenceMatches(RequestedReference::Streamed, "planner_motion", 1, true, 6, 0, 0, 0));
  assert(!SelectedReferenceMatches(RequestedReference::Planner, "streamed", 2, true, 6, 0, 24, 21));
}

void AppendState(StateLogger& logger, double q_value) {
  std::array<double, 1> q{q_value};
  const std::array<double, 4> upright{1.0, 0.0, 0.0, 0.0};
  const std::span<double> empty;
  logger.LogFullState(upright, {}, {}, upright, {}, {}, q, empty, empty, empty, empty, empty,
                      empty, empty, empty, empty, empty, empty);
}

void TestObservationHistory() {
  StateLogger backfilled("", 10, 1, 1, 0.02, false, {}, true);
  StateLogger legacy("", 10, 1, 1, 0.02, false);
  AppendState(backfilled, 0.125);
  AppendState(legacy, 0.125);
  const std::array<double, 3> world_gravity{0.0, 0.0, -1.0};
  const auto initial = backfilled.GetLatest(10, 0.02, false);
  assert(initial.size() == 10);
  for (const auto& entry : initial) {
    assert(quat_rotate_d(quat_conjugate_d(entry.base_quat), world_gravity) == world_gravity);
    assert(entry.body_q.at(0) == 0.125);
  }
  const auto legacy_initial = legacy.GetLatest(10, 0.02, false);
  assert(legacy_initial.front().base_quat[0] == 0.0);
  assert(legacy_initial.back().base_quat[0] == 1.0);
  AppendState(backfilled, 0.25);
  const auto second = backfilled.GetLatest(10, 0.02, false);
  for (size_t i = 0; i < 9; ++i) {
    assert(second.at(i).body_q.at(0) == 0.125);
  }
  assert(second.back().body_q.at(0) == 0.25);
}

int main() {
  TestInferenceProtocol();
  TestReferenceSelection();
  TestObservationHistory();
}
