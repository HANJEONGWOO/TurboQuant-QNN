// Explicit, bounded QNN retention policy. It is not a RAM or residency promise:
// the SDK may evict retained graphs under pressure; profile actual reloads.
#ifndef TQ_GRAPH_RESIDENCY_H_
#define TQ_GRAPH_RESIDENCY_H_
#include "QnnContext.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tqresidency {
struct Policy {
  bool enabled = false;
  bool decode_only = true;
  uint32_t graphs_per_context = 1;
  uint32_t context_limit = 1;
};
inline Policy policy;

inline std::vector<const char*> select(const std::vector<std::string>& names,
                                        bool decode, uint32_t eligible_index) {
  std::vector<const char*> result;
  if (policy.enabled && (!policy.decode_only || decode) &&
      eligible_index < policy.context_limit) {
    const size_t count = std::min(names.size(), static_cast<size_t>(policy.graphs_per_context));
    for (size_t i = 0; i < count; ++i) result.push_back(names[i].c_str());
  }
  result.push_back(nullptr);
  return result;
}
}  // namespace tqresidency
#endif
