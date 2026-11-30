#pragma once

// Opt-in, bounded diagnostics for the loopback simulator only. Configuration
// happens before subscriber/control threads start; disabled hooks take no locks.
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <nlohmann/json.hpp>

namespace sonic_sim {
struct PolicyIoTraceSampleGate {
  size_t count = 0;
  std::chrono::steady_clock::time_point last{};
  bool Take(std::chrono::steady_clock::time_point now) {
    if (count >= 60 || (count && now - last < std::chrono::seconds(1))) return false;
    last = now;
    ++count;
    return true;
  }
};

class PolicyIoTrace {
 public:
  using Json = nlohmann::json;
  enum Stage { Policy = 0, Receipt = 1 };
  static PolicyIoTrace& Instance() { static PolicyIoTrace trace; return trace; }

  void Configure(bool lockstep, const std::string& interface, bool disable_crc) {
    const char* path = std::getenv("SONIC_IO_TRACE_POLICY_FILE");
    if (!path || !*path) return;
    if (!lockstep || interface != "lo" || !disable_crc || path[0] != '/') {
      std::cerr << "[SIM-IO-TRACE] ignored: requires --sim-lockstep, lo, --disable-crc-check and absolute output path\n";
      return;
    }
    // Never overwrite an earlier trace, follow an existing symlink, or create
    // parent directories. The launcher supplies a fresh diagnostics directory.
    file_ = std::fopen(path, "wx");
    if (!file_) {
      std::cerr << "[SIM-IO-TRACE] could not exclusively create " << path << '\n';
      return;
    }
    enabled_.store(true, std::memory_order_release);
    std::cout << "[SIM-IO-TRACE] " << path << " (policy: first + every 50th request; receipts: 1 Hz; max 60 per stage)\n";
  }

  bool Enabled() const { return enabled_.load(std::memory_order_acquire); }
  bool Sample(Stage stage) {
    if (!Enabled()) return false;
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    return gates_[stage].Take(now);
  }
  bool SamplePolicy(uint64_t sequence) {
    if (!Enabled()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    auto& gate = gates_[Policy];
    // Deterministic sequence selection matches the simulator receiver trace.
    // At the fixed 50 Hz control rate this is nominally one sample per second.
    if (gate.count >= 60 || (gate.count && sequence % 50 != 0)) return false;
    ++gate.count;
    return true;
  }

  static int64_t UnixNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
  }
  static int64_t MonotonicNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  void Write(Json record) {
    if (!Enabled()) return;
    record["schema"] = "sonic_sim_policy_io_v1";
    record["simulation_only"] = true;
    record["unix_ns"] = UnixNs();
    record["monotonic_ns"] = MonotonicNs();
    // The policy builds with -ffast-math. Check IEEE exponent bits explicitly
    // because std::isfinite inside the JSON library can be optimized away.
    ReplaceNonfinite(record);
    const std::string line = record.dump(-1, ' ', false, Json::error_handler_t::replace) + '\n';
    std::lock_guard<std::mutex> lock(mutex_);
    if (std::fwrite(line.data(), 1, line.size(), file_) != line.size() || std::fflush(file_) != 0) {
      enabled_.store(false, std::memory_order_release);
      std::cerr << "[SIM-IO-TRACE] write failed; diagnostics disabled\n";
    }
  }

  template <typename T>
  static Json Numbers(const void* data, size_t bytes, bool swap) {
    Json values = Json::array();
    const auto* source = static_cast<const unsigned char*>(data);
    for (size_t offset = 0; offset + sizeof(T) <= bytes; offset += sizeof(T)) {
      T value;
      unsigned char raw[sizeof(T)];
      for (size_t i = 0; i < sizeof(T); ++i) raw[i] = source[offset + (swap ? sizeof(T) - 1 - i : i)];
      std::memcpy(&value, raw, sizeof(T));
      values.push_back(value);
    }
    return values;
  }

  // Invoked only after the real subscriber validated the header and bounds.
  // Receipt is not proof that the streaming merger or policy used this packet.
  template <typename Header, typename Buffers>
  void DecodedReceipt(const std::string& topic, const Header& header, const Buffers& buffers) {
    // Manager command/planner subscribers use this decoder too. Reserve the
    // bounded receipt samples for actual motion/token packets.
    bool motion_payload = false;
    for (const auto& field : header.fields) {
      if (field.name == "smpl_joints" || field.name == "smpl_pose" ||
          field.name == "joint_pos" || field.name == "token_state") motion_payload = true;
    }
    if (!motion_payload) return;
    if (!Sample(Receipt)) return;
    Json record = {{"stage", "zmq_decoded_receipt"}, {"topic", topic},
                   {"protocol_version", header.version}, {"count", header.count},
                   {"endian", header.endian}, {"request_sequence", nullptr},
                   {"policy_consumption", "unavailable: receipt is before motion merge/selection"},
                   {"fields", Json::array()}};
    for (size_t i = 0; i < header.fields.size() && i < buffers.size(); ++i) {
      const auto& field = header.fields[i];
      const auto& buffer = buffers[i];
      Json entry = {{"name", field.name}, {"dtype", field.dtype}, {"shape", field.shape}, {"bytes", buffer.size}};
      // Bound unexpected/malformed huge payload diagnostics independently of
      // the existing receiver. Normal SMPL windows are far below this limit.
      if (buffer.size > 1024 * 1024) {
        entry["values"] = nullptr;
        entry["unavailable_reason"] = "field exceeds 1 MiB diagnostic limit";
      } else if (field.dtype == "f32") entry["values"] = Numbers<float>(buffer.data, buffer.size, header.NeedsByteSwap());
      else if (field.dtype == "f64") entry["values"] = Numbers<double>(buffer.data, buffer.size, header.NeedsByteSwap());
      else if (field.dtype == "i64") entry["values"] = Numbers<int64_t>(buffer.data, buffer.size, header.NeedsByteSwap());
      else if (field.dtype == "i32") entry["values"] = Numbers<int32_t>(buffer.data, buffer.size, header.NeedsByteSwap());
      else if (field.dtype == "i16") entry["values"] = Numbers<int16_t>(buffer.data, buffer.size, header.NeedsByteSwap());
      else if (field.dtype == "i8") entry["values"] = Numbers<int8_t>(buffer.data, buffer.size, false);
      else if (field.dtype == "u8" || field.dtype == "bool") entry["values"] = Numbers<uint8_t>(buffer.data, buffer.size, false);
      else { entry["values"] = nullptr; entry["unavailable_reason"] = "unsupported diagnostic dtype"; }
      record["fields"].push_back(std::move(entry));
    }
    Write(std::move(record));
  }

 private:
  static void ReplaceNonfinite(Json& value) {
    if (value.is_number_float()) {
      const double number = value.get<double>();
      uint64_t bits;
      std::memcpy(&bits, &number, sizeof(bits));
      if ((bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000)) value = nullptr;
    } else if (value.is_array() || value.is_object()) {
      for (auto& child : value) ReplaceNonfinite(child);
    }
  }
  std::atomic<bool> enabled_{false};
  std::mutex mutex_;
  std::array<PolicyIoTraceSampleGate, 2> gates_{};
  FILE* file_ = nullptr;
  ~PolicyIoTrace() { if (file_) std::fclose(file_); }
};
}  // namespace sonic_sim
