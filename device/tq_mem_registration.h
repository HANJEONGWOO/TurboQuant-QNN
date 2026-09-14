// Runtime-only registration ablations. Logical bindings/layout do not change;
// batching reduces QNN API calls, while rolling bounds live slot handles.
#ifndef TQ_MEM_REGISTRATION_H_
#define TQ_MEM_REGISTRATION_H_
#include "QnnInterface.h"
#include "QnnMem.h"
#include "HTP/QnnHtpMem.h"
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tqmem {
inline bool batched = false;
// Experimental integrated-decoder M=1 policy. Eager remains the default;
// rolling bounds live current-slot handles, not cumulative registration work.
inline bool slot_registration_rolling = false;
inline uint64_t batch_calls = 0, batch_handles = 0;
struct Item {
  int fd; uint64_t total, offset;
  uint32_t rank; uint32_t* dims; Qnn_DataType_t type;
};
inline std::vector<Qnn_MemHandle_t> register_batch(const QNN_INTERFACE_VER_TYPE& q,
                                                 Qnn_ContextHandle_t context,
                                                 const std::vector<Item>& items) {
  if (items.empty() || items.size() > 256) throw std::runtime_error("invalid registration batch size");
  std::vector<QnnMemHtp_Descriptor_t> custom(items.size());
  std::vector<Qnn_MemDescriptor_t> descriptors(items.size());
  std::vector<Qnn_MemHandle_t> handles(items.size(), nullptr);
  for (size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.fd < 0 || item.offset >= item.total || item.rank == 0 || item.dims == nullptr)
      throw std::runtime_error("invalid registration descriptor");
    custom[i].type = QNN_HTP_MEM_SHARED_BUFFER; custom[i].size = item.total;
    custom[i].sharedBufferConfig.fd = item.fd; custom[i].sharedBufferConfig.offset = item.offset;
    descriptors[i].memShape.numDim = item.rank; descriptors[i].memShape.dimSize = item.dims;
    descriptors[i].dataType = item.type; descriptors[i].memType = QNN_MEM_TYPE_CUSTOM;
    descriptors[i].customInfo = &custom[i];
  }
  ++batch_calls;
  const auto status = q.memRegister(context, descriptors.data(), static_cast<uint32_t>(items.size()), handles.data());
  bool valid = status == QNN_SUCCESS;
  for (const auto handle : handles) valid = valid && handle != nullptr;
  if (!valid) {
    // QNN documents atomic failure with all handles NULL. Defensive cleanup
    // also covers a backend violating that contract; never retry as scalar.
    for (auto handle : handles) if (handle != nullptr) (void)q.memDeRegister(&handle, 1);
    throw std::runtime_error("QNN batched memRegister failed (no scalar fallback)");
  }
  batch_handles += items.size();
  return handles; // caller must adopt all handles without throwing
}
}
#endif
