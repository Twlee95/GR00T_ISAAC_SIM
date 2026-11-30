#include "../include/sim_lockstep.hpp"
#include <cassert>
#include <iostream>

int main() {
  sonic_sim::ValidateOptions(false, "eth0", false);
  sonic_sim::ValidateOptions(true, "lo", true);
  for (const auto& config : {std::pair<std::string, bool>{"eth0", true}, {"lo", false}}) {
    bool rejected = false;
    try { sonic_sim::ValidateOptions(true, config.first, config.second); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  sonic_sim::StepGate gate;
  assert(!gate.TryConsume({}));
  assert(!gate.TryConsume({sonic_sim::kMagic, 1, 0, 0}));
  assert(!gate.TryConsume({sonic_sim::kMagic, 1, 0, 2}));
  assert(!gate.TryConsume({sonic_sim::kMagic, 0, 0, 1}));
  assert(gate.TryConsume(sonic_sim::Acknowledge(1)));
  for (int i = 0; i < 1000; ++i) assert(!gate.TryConsume(sonic_sim::Acknowledge(1)));
  assert(gate.last_sequence() == 1);
  assert(gate.TryConsume(sonic_sim::Acknowledge(2)));
  assert(!gate.TryConsume(sonic_sim::Acknowledge(1)));
  const uint64_t wide = (uint64_t{0x12345678} << 32) | 0x87654321;
  assert(sonic_sim::Sequence(sonic_sim::Acknowledge(wide)) == wide);
  assert(gate.TryConsume(sonic_sim::Acknowledge(wide)));
  assert(!gate.TryConsume(sonic_sim::Acknowledge(wide - 1)));
  assert(gate.last_sequence() == wide);
  std::cout << "sim lockstep options,64-bit roundtrip,duplicate/out-of-order gates PASS\n";
}
