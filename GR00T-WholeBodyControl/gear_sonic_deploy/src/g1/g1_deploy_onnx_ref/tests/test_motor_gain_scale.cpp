#include "../include/motor_gain_scale.hpp"
#include <cassert>

int main() {
  std::array<float, 29> baseline;
  baseline.fill(2.0f);
  const auto scaled = ScaleMotorGains(baseline, "4,10=1.5");
  for (size_t i = 0; i < baseline.size(); ++i) {
    assert(scaled[i] == ((i == 4 || i == 10) ? 3.0f : 2.0f));
    assert(baseline[i] == 2.0f);
  }
  for (const auto* invalid : {"4,10", "=1.5", "4,=1.5", "4,,10=1.5", "29=1.5",
                             "-1=1.5", "4x=1.5", "4,4=1.5", "4=0", "4=-1",
                             "4=nan", "4=inf", "4=1.5x"}) {
    bool rejected = false;
    try {
      ScaleMotorGains(baseline, invalid);
    } catch (const std::exception&) {
      rejected = true;
    }
    assert(rejected);
  }
}
