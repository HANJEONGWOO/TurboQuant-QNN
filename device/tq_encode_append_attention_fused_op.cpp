// One-op layer-fused TurboQuant TQ4 Encode-and-Append + packed attention.
//
// The existing all-head encode and direct-packed attention kernels are called
// inside one QHPI kernel invocation.  Both kernels partition work by KV head,
// so a slice encodes every current K/V vector that it subsequently consumes;
// no inter-slice barrier or dense K/V materialization is required.
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"

#include <cstdint>

extern "C" uint32_t tqKvEncodeAppendAllHeadTq4Impl(
    QHPI_RuntimeHandle*, uint32_t, QHPI_Tensor**, uint32_t,
    const QHPI_Tensor* const*);
extern "C" uint32_t tqDecodeAttentionTq4Impl(
    QHPI_RuntimeHandle*, uint32_t, QHPI_Tensor**, uint32_t,
    const QHPI_Tensor* const*);

extern "C" uint32_t tqEncodeAppendAttentionTq4Impl(
    QHPI_RuntimeHandle* runtime, uint32_t num_outputs, QHPI_Tensor** outputs,
    uint32_t num_inputs, const QHPI_Tensor* const* inputs) {
  // Inputs: Q, K-new, V-new, six TQ4 transforms, position, graph-local layer,
  // sequence length, query-head selector. Outputs: four persistent KV planes
  // and the FP32 attention context.
  if (num_inputs != 13 || num_outputs != 5) return 1;

  const QHPI_Tensor* append_inputs[] = {
      inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
      inputs[6], inputs[7], inputs[8], inputs[9]};
  QHPI_Tensor* append_outputs[] = {
      outputs[0], outputs[1], outputs[2], outputs[3]};
  const uint32_t append_status = tqKvEncodeAppendAllHeadTq4Impl(
      runtime, 4, append_outputs, 9, append_inputs);
  if (append_status != QHPI_Success) return append_status;

  const QHPI_Tensor* attention_inputs[] = {
      inputs[0], outputs[0], outputs[1], outputs[2], outputs[3],
      inputs[3], inputs[4], inputs[5], inputs[6], inputs[7], inputs[8],
      inputs[10], inputs[9], inputs[11], inputs[12]};
  QHPI_Tensor* attention_outputs[] = {outputs[4]};
  return tqDecodeAttentionTq4Impl(runtime, 1, attention_outputs, 15,
                                  attention_inputs);
}

static QHPI_Tensor_Signature_v1 fused_inputs[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Int32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};

static QHPI_Tensor_Signature_v1 fused_outputs[] = {
    {QHPI_QUInt8, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_QUInt8, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only},
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};

static QHPI_Kernel_v1 fused_kernel = {
    .function_name = THIS_PKG_NAME_STR "::tqEncodeAppendAttentionTq4Impl",
    .function = tqEncodeAppendAttentionTq4Impl,
    .resources = QHPI_RESOURCE_HVX,
    .source_destructive = false,
    .multithreaded = true,
    .variable_inputs = false,
    .variable_outputs = false,
    .min_inputs = 13,
    .input_signature = fused_inputs,
    .min_outputs = 5,
    .output_signature = fused_outputs,
    .cost_function = nullptr,
    .sync_block_size = 0,
    .precomputed_data_size = 0,
    .do_precomputation_function = nullptr,
    .function_with_precomputed_data = nullptr};

static QHPI_OpInfo_v1 fused_op = {
    .name = THIS_PKG_NAME_STR "::TqEncodeAppendAttentionTq4",
    .num_kernels = 1,
    .kernels = &fused_kernel,
    .early_rewrite = nullptr,
    .shape_required = nullptr,
    .shape_legalized = nullptr,
    .build_tile = nullptr,
    .late_rewrite = nullptr};

void register_tq_encode_append_attention_ops() {
  qhpi_register_ops_v1(1, &fused_op, THIS_PKG_NAME_STR);
}
