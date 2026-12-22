// BF16 causal routes for the D128 geometries: [128,32,2] (Muse Glimmer 1.5, global and
// sliding-window) and [128,48,8] (Nanbeige4.3-3B, global only).
#include "ops/softmax_attention/dense/causal_cache/bf16/launch_impl.cuh"

namespace ninfer::ops::detail {

NINFER_BF16_KV_DECLARE_GEOMETRY(, CausalD128H32Kv2);
NINFER_BF16_KV_DECLARE_GEOMETRY(, CausalD128H48Kv8);

} // namespace ninfer::ops::detail
