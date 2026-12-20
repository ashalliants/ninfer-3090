// BF16 causal routes for the [128,32,2] geometry (Muse Glimmer 1.5), global and sliding-window.
#include "ops/softmax_attention/dense/causal_cache/bf16/launch_impl.cuh"

namespace ninfer::ops::detail {

NINFER_BF16_KV_DECLARE_GEOMETRY(, CausalD128H32Kv2);

} // namespace ninfer::ops::detail
