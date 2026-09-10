#include "runtime/benchmark_metrics.h"
#include <vector>
int main() {
  tqbench::Metrics metrics(100);
  metrics.phase("inference");
  std::vector<unsigned char> data(4 * 1024 * 1024, 3);
  uint64_t sum = 0;
  for (auto value : data) sum += value;
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  metrics.phase("postrun");
  metrics.finish();
  return sum == 12 * 1024 * 1024 ? 0 : 1;
}
