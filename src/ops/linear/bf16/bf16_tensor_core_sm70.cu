// sm_70 opt-in: BF16 linears on the FP16 tensor cores (ops/linear/common/sm70_tensor_core.h). The
// BF16 weight converts to FP16 exactly under its row's power of two.
#include "ops/linear/bf16/bf16_tensor_core_sm70.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/linear/common/sm70_tensor_core.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

bool bf16_tensor_core_linear(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                             cudaStream_t stream) {
    if (out.dtype != DType::BF16 || x.dtype != DType::BF16 || !sm70_tensor_core_admits(w.n, w.k, x.ne[1])) {
        return false;
    }
    Sm70Staging st{};
    if (workspace == nullptr) { return sm70_staging(nullptr, w.n, w.k, x.ne[1], st); } // false, reported
    const auto scope = workspace->scope();
    if (!sm70_staging(workspace, w.n, w.k, x.ne[1], st)) { return false; }
    sm70_tensor_core_cast_x(w.qdata, w.k, w.n, st.weight, st.weight_inverse, stream);
    sm70_tensor_core_gemm(st, w.n, w.k, x.data, x.ne[1], out.data, false, stream);
    return true;
}

} // namespace ninfer::ops::detail
