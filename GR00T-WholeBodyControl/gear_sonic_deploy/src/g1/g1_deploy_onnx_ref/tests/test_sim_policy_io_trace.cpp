#include "../include/sim_policy_io_trace.hpp"
#include <cassert>
#include <fstream>
#include <limits>
#include <unistd.h>
#include <vector>

// Pure diagnostics test: no DDS, GPU, robot, or running policy needed.
int main() {
  using Trace = sonic_sim::PolicyIoTrace;
  sonic_sim::PolicyIoTraceSampleGate gate;
  auto start = std::chrono::steady_clock::time_point{};
  for (int i = 0; i < 60; ++i) {
    assert(gate.Take(start + std::chrono::seconds(i)));
    assert(!gate.Take(start + std::chrono::seconds(i) + std::chrono::milliseconds(999)));
  }
  assert(!gate.Take(start + std::chrono::seconds(120)));

  auto& trace = Trace::Instance();
  unsetenv("SONIC_IO_TRACE_POLICY_FILE");
  trace.Configure(true, "lo", true);
  assert(!trace.Enabled());
  char directory[] = "/tmp/sonic-policy-io-test-XXXXXX";
  assert(mkdtemp(directory));
  const std::string path = std::string(directory) + "/policy.jsonl";
  setenv("SONIC_IO_TRACE_POLICY_FILE", path.c_str(), 1);
  trace.Configure(false, "lo", true);
  trace.Configure(true, "eth0", true);
  trace.Configure(true, "lo", false);
  assert(!trace.Enabled());
  assert(access(path.c_str(), F_OK) != 0);

  // Existing output is never overwritten, including a symlink.
  const std::string existing = std::string(directory) + "/existing.jsonl";
  { std::ofstream output(existing); output << "preserve"; }
  assert(symlink(existing.c_str(), path.c_str()) == 0);
  trace.Configure(true, "lo", true);
  assert(!trace.Enabled());
  { std::ifstream input(existing); std::string data; input >> data; assert(data == "preserve"); }
  assert(unlink(path.c_str()) == 0);

  trace.Configure(true, "lo", true);
  assert(trace.Enabled());
  assert(trace.SamplePolicy(19));
  assert(!trace.SamplePolicy(20));
  assert(trace.SamplePolicy(50));
  assert(!trace.SamplePolicy(51));
  for (int i = 2; i <= 59; ++i) assert(trace.SamplePolicy(i * 50));
  assert(!trace.SamplePolicy(3000));
  trace.Write({{"stage", "policy_iteration"}, {"request_sequence", 19},
               {"decoder_raw_action_f32", std::vector<float>{1.0f, -0.25f}},
               {"nonfinite", std::vector<double>{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}}});

  struct Field { std::string name, dtype; std::vector<size_t> shape; };
  struct Header {
    int version = 2, count = 1;
    std::string endian = "be";
    std::vector<Field> fields = {{"frame_index", "i32", {1}}, {"smpl_joints", "f32", {1, 1, 3}}};
    bool NeedsByteSwap() const { return true; }
  } header;
  struct Buffer { const void* data; size_t size; };
  const unsigned char frame[] = {0, 0, 0, 42};
  const unsigned char values[] = {0x3f, 0x80, 0, 0, 0xbf, 0x80, 0, 0, 0x40, 0, 0, 0};
  auto command = header;
  command.fields = {{"command", "i32", {1}}};
  trace.DecodedReceipt("command", command, std::vector<Buffer>{{frame, sizeof(frame)}});
  trace.DecodedReceipt("pose", header, std::vector<Buffer>{{frame, sizeof(frame)}, {values, sizeof(values)}});
  // A second receipt inside the 1 Hz window must not add a line.
  trace.DecodedReceipt("pose", header, std::vector<Buffer>{{frame, sizeof(frame)}, {values, sizeof(values)}});

  std::ifstream input(path);
  std::string line;
  assert(static_cast<bool>(std::getline(input, line)));
  auto record = Trace::Json::parse(line);
  assert(record["request_sequence"] == 19);
  assert(record["decoder_raw_action_f32"] == Trace::Json::array({1.0, -0.25}));
  assert(record["simulation_only"] == true);
  assert(record["nonfinite"] == Trace::Json::array({nullptr, nullptr}));
  assert(static_cast<bool>(std::getline(input, line)));
  record = Trace::Json::parse(line);
  assert(record["request_sequence"].is_null());
  assert(record["fields"][0]["values"] == Trace::Json::array({42}));
  assert(record["fields"][1]["values"] == Trace::Json::array({1.0, -1.0, 2.0}));
  assert(!std::getline(input, line));
  assert(unlink(path.c_str()) == 0);
  assert(unlink(existing.c_str()) == 0);
  assert(rmdir(directory) == 0);
  std::cout << "Policy I/O diagnostics gates, receipt decode, JSONL, and no-overwrite tests passed\n";
}
