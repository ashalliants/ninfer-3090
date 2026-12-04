// linear_pair decode instances whose first weight is Q8_0 (ggml_pair.cuh).
#include "ops/linear/ggml/ggml_pair.cuh"

NINFER_GGML_PAIR_INSTANCES(ninfer::QType::GGML_Q8_0);

namespace ninfer::ops::detail {

// Qwen4-35B-A3B's Q8_0 pairs at K = 2048 (ggml_shapes.h kGgmlPairShapesQ8).
void ggml_mmvq_pair_q8_k2048(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x,
                             __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2, std::int32_t t,
                             cudaStream_t stream) {
    ggml_pair_launch_t<QType::GGML_Q8_0, QType::GGML_Q8_0, kGgmlPairQ8K>(w1, w2, x, out1, out2, n1, n2, t, stream);
}

} // namespace ninfer::ops::detail
