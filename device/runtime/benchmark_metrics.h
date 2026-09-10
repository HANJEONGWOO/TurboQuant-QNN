// Opt-in host-side instrumentation. No QNN profiling or model arithmetic changes.
#ifndef TQ_BENCHMARK_METRICS_H_
#define TQ_BENCHMARK_METRICS_H_
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <unistd.h>

namespace tqbench {
struct Cpu {
  uint64_t user_ns = 0, system_ns = 0;
};
struct Io {
  uint64_t read_bytes = 0, minor_faults = 0, major_faults = 0;
};
inline Io io() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("benchmark rusage unavailable");
  Io result;
  result.minor_faults = static_cast<uint64_t>(usage.ru_minflt);
  result.major_faults = static_cast<uint64_t>(usage.ru_majflt);
  std::ifstream input("/proc/self/io");
  std::string name;
  uint64_t value;
  while (input >> name >> value) {
    if (name == "read_bytes:") { result.read_bytes = value; return result; }
  }
  throw std::runtime_error("benchmark storage IO counter unavailable");
}
inline Cpu cpu() {
  rusage value{};
  if (getrusage(RUSAGE_SELF, &value) != 0)
    throw std::runtime_error("benchmark getrusage failed");
  auto ns = [](const timeval& t) {
    return static_cast<uint64_t>(t.tv_sec) * UINT64_C(1000000000) +
           static_cast<uint64_t>(t.tv_usec) * UINT64_C(1000);
  };
  return {ns(value.ru_utime), ns(value.ru_stime)};
}
inline uint64_t thread_cpu_ns() {
  timespec value{};
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0)
    throw std::runtime_error("benchmark thread clock failed");
  return static_cast<uint64_t>(value.tv_sec) * UINT64_C(1000000000) +
         static_cast<uint64_t>(value.tv_nsec);
}
struct Memory {
  uint64_t rss_kib = 0, hwm_kib = 0;
};
inline Memory memory() {
  std::ifstream input("/proc/self/status");
  std::string line;
  Memory result;
  bool rss = false, hwm = false;
  while (std::getline(input, line)) {
    std::istringstream fields(line);
    std::string name, unit;
    uint64_t value = 0;
    if (!(fields >> name >> value >> unit)) continue;
    if (name == "VmRSS:") { result.rss_kib = value; rss = unit == "kB"; }
    if (name == "VmHWM:") { result.hwm_kib = value; hwm = unit == "kB"; }
  }
  if (!rss || !hwm) throw std::runtime_error("benchmark memory counters unavailable");
  return result;
}
struct Peak {
  uint64_t rss_kib = 0, hwm_kib = 0, samples = 0;
};
class Metrics {
 public:
  explicit Metrics(uint64_t interval_ms) : interval_ms_(interval_ms), phase_cpu_(cpu()),
      phase_start_(std::chrono::steady_clock::now()) {
    if (interval_ms < 100 || interval_ms > 10000)
      throw std::runtime_error("benchmark sample interval must be 100..10000 ms");
    sample();
    worker_ = std::thread([this] {
      try {
        const uint64_t start = thread_cpu_ns();
        std::unique_lock<std::mutex> lock(mutex_);
        while (!condition_.wait_for(lock, std::chrono::milliseconds(interval_ms_),
                                    [this] { return stopped_; })) sample();
        sampler_cpu_ns_ = thread_cpu_ns() - start;
      } catch (const std::exception& error) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = error.what();
      }
    });
  }
  ~Metrics() { stop(); }
  Metrics(const Metrics&) = delete;
  Metrics& operator=(const Metrics&) = delete;
  void phase(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!error_.empty()) throw std::runtime_error(error_);
    sample();
    const Cpu now = cpu();
    const auto end = std::chrono::steady_clock::now();
    std::cout << "BENCH_PHASE phase=" << phase_ << " wall_ns="
              << std::chrono::duration_cast<std::chrono::nanoseconds>(end - phase_start_).count()
              << " cpu_user_ns=" << now.user_ns - phase_cpu_.user_ns
              << " cpu_system_ns=" << now.system_ns - phase_cpu_.system_ns
              << " pid=" << getpid() << '\n';
    phase_ = name; phase_cpu_ = now; phase_start_ = end;
    sample();
  }
  void finish() {
    phase("cleanup");
    stop();
    if (!error_.empty()) throw std::runtime_error(error_);
    for (const auto& item : peaks_) {
      std::cout << "BENCH_MEMORY phase=" << item.first
                << " sampled_peak_rss_kib=" << item.second.rss_kib
                << " lifetime_hwm_kib=" << item.second.hwm_kib
                << " samples=" << item.second.samples
                << " interval_ms=" << interval_ms_ << " pid=" << getpid() << '\n';
    }
    std::cout << "BENCH_MONITOR sampler_cpu_ns=" << sampler_cpu_ns_
              << " interval_ms=" << interval_ms_ << " pid=" << getpid() << '\n';
  }
 private:
  void sample() {
    const Memory value = memory();
    Peak& peak = peaks_[phase_];
    peak.rss_kib = std::max(peak.rss_kib, value.rss_kib);
    peak.hwm_kib = std::max(peak.hwm_kib, value.hwm_kib);
    ++peak.samples;
  }
  void stop() {
    { std::lock_guard<std::mutex> lock(mutex_); stopped_ = true; }
    condition_.notify_all();
    if (worker_.joinable()) worker_.join();
  }
  uint64_t interval_ms_, sampler_cpu_ns_ = 0;
  Cpu phase_cpu_;
  std::chrono::steady_clock::time_point phase_start_;
  std::string phase_ = "prepare", error_;
  std::map<std::string, Peak> peaks_;
  std::mutex mutex_;
  std::condition_variable condition_;
  bool stopped_ = false;
  std::thread worker_;
};
}  // namespace tqbench
#endif
