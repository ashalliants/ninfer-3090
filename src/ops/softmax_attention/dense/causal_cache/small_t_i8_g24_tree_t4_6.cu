// ninfer::ops - INT8-family small-T partial-kernel slice: 27B geometry, T=4..6, draft-tree masks.
#include "ops/softmax_attention/dense/causal_cache/small_t_i8_launch.cuh"

namespace ninfer::ops::detail {

void causal_small_t_i8_g24_tree_t4(const SmallTI8SliceArgs& args) {
    small_t_i8_tree_slice<CausalD256H24Kv4, 4>(args);
}

void causal_small_t_i8_g24_tree_t5(const SmallTI8SliceArgs& args) {
    small_t_i8_tree_slice<CausalD256H24Kv4, 5>(args);
}

void causal_small_t_i8_g24_tree_t6(const SmallTI8SliceArgs& args) {
    small_t_i8_tree_slice<CausalD256H24Kv4, 6>(args);
}

} // namespace ninfer::ops::detail
