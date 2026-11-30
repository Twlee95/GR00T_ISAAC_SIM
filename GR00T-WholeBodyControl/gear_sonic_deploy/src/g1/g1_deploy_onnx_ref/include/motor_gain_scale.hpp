#pragma once

#include <array>
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

inline std::array<float, 29> ScaleMotorGains(
    const std::array<float, 29>& baseline, const std::string& specification) {
  const auto separator = specification.find('=');
  if (separator == std::string::npos) {
    throw std::invalid_argument("Expected motor indices=scale, e.g. 4,10=1.5");
  }
  const auto scale_text = specification.substr(separator + 1);
  size_t consumed = 0;
  const float scale = std::stof(scale_text, &consumed);
  if (consumed != scale_text.size() || !std::isfinite(scale) || scale <= 0) {
    throw std::invalid_argument("Motor gain scale must be positive and finite");
  }
  auto result = baseline;
  std::set<int> indices;
  std::stringstream stream(specification.substr(0, separator));
  std::string token;
  if (separator == 0 || specification[separator - 1] == ',') {
    throw std::invalid_argument("Motor indices cannot be empty");
  }
  while (std::getline(stream, token, ',')) {
    const int index = std::stoi(token, &consumed);
    if (consumed != token.size() || index < 0 || index >= 29 || !indices.insert(index).second) {
      throw std::invalid_argument("Motor indices must be unique integers in 0..28");
    }
    result[index] *= scale;
    if (!std::isfinite(result[index])) {
      throw std::invalid_argument("Scaled motor gain overflow");
    }
  }
  return result;
}
