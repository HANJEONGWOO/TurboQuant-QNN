// =============================================================================
// TqKvAppendFp16 -- Phase-3B HTP custom op: the FP16 KV packing kernel.
//
// Byte-exact counterpart of the CPU FP16 store in tq_store_vector_cpu
// (device/runtime/turboquant_full_model.cpp, TQ_KV_ENCODING_FLOAT16):
//     out[i] = float_to_half( clamp(in[i], +/-65504) )
// No transform, no metadata -- the FP16 encoding is a bounded fp16 store.
//
// The op is a dense elementwise fp32->fp16 kernel. The application places its
// fp16 output directly into a KV-cache slot by registering the graph output
// tensor as an HTP shared-buffer memhandle at
//     packed_{k,v}_offset + layer*layer_stride + head*head_stride
//                         + (position+row)*token_bytes
// (QnnMemHtp_Descriptor_t.sharedBufferConfig.offset), so the HTP writes the
// slot in-place with no staging copy (see device/tq_htp_kv_append_probe.cpp).
//
// Built into the QHPI example op-package as examples.OpPackage::TqKvAppendFp16.
// =============================================================================
#include "HTP/core/intrinsics.h"
#include "HTP/core/qhpi.h"
#include "qhpi_example_utils.h"

extern "C" {
uint32_t tqKvAppendFp16Impl(QHPI_RuntimeHandle *, uint32_t /*num_outputs*/,
                            QHPI_Tensor **outputs, uint32_t /*num_inputs*/,
                            const QHPI_Tensor *const *inputs) {
  Flat4<float> in(inputs[0]);       // fp32 source (head-normalized/RoPE'd K or V)
  Flat4<Float16> out(outputs[0]);   // IEEE fp16 destination
  QHPI_Shape s = qhpi_tensor_shape(inputs[0]);
  const uint32_t B = (uint32_t)s.dims[0], H = (uint32_t)s.dims[1];
  const uint32_t W = (uint32_t)s.dims[2], D = (uint32_t)s.dims[3];
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t h = 0; h < H; ++h) {
      for (uint32_t w = 0; w < W; ++w) {
        for (uint32_t d = 0; d < D; ++d) {
          // Raw access (get_raw), NOT operator()=, which would quantize the
          // value with the tensor step size. For an IEEE fp16 tensor the correct
          // store is Float16(float) round-to-nearest-even, matching the CPU
          // float_to_half in tq_store_vector_cpu.
          float v = in.get_raw(b, h, w, d);
          // clamp to the fp16 finite range BEFORE conversion (== CPU reference);
          // real head-normalized / RoPE'd K/V never reach this range.
          v = v < -65504.0f ? -65504.0f : (v > 65504.0f ? 65504.0f : v);
          out.get_raw(b, h, w, d) = Float16(v);
        }
      }
    }
  }
  return QHPI_Success;
}
}

// fp32 in / fp16 out, both Flat4 in DDR (the KV-cache memhandle is DDR-resident).
static QHPI_Tensor_Signature_v1 tq_kv_append_fp16_in[] = {
    {QHPI_Float32, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};
static QHPI_Tensor_Signature_v1 tq_kv_append_fp16_out[] = {
    {QHPI_Float16, QHPI_Layout_Flat4, QHPI_Storage_Direct, QHPI_MemLoc_DDR_Only}};

static QHPI_Kernel_v1 tq_kv_append_fp16_kernels[] = {
    {.function_name = THIS_PKG_NAME_STR "::tqKvAppendFp16Impl",
     .function = tqKvAppendFp16Impl,
     .resources = QHPI_RESOURCE_HVX,
     .source_destructive = false,
     .multithreaded = false,
     .variable_inputs = false,
     .variable_outputs = false,
     .min_inputs = 1,
     .input_signature = tq_kv_append_fp16_in,
     .min_outputs = 1,
     .output_signature = tq_kv_append_fp16_out,
     .cost_function = nullptr,
     .sync_block_size = 0,
     .precomputed_data_size = 0,
     .do_precomputation_function = nullptr,
     .function_with_precomputed_data = nullptr}};

static QHPI_OpInfo_v1 tq_kv_append_fp16_ops[] = {
    {.name = THIS_PKG_NAME_STR "::TqKvAppendFp16",
     .num_kernels = 1,
     .kernels = tq_kv_append_fp16_kernels,
     .early_rewrite = nullptr,
     .shape_required = nullptr,
     .shape_legalized = nullptr,
     .build_tile = nullptr,
     .late_rewrite = nullptr}};

void register_tq_kv_append_fp16_ops() {
  qhpi_register_ops_v1(1, tq_kv_append_fp16_ops, THIS_PKG_NAME_STR);
}
