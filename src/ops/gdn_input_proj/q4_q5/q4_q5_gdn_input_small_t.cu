#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"

#include "core/device.h"
#include "ops/common/small_t_split_store.cuh"
#include "ops/linear/q4/q4_ksplit_mma.cuh"
#include "ops/linear/q5/q5_small_t_mma.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kQkRows     = 4096;
constexpr std::int32_t kValueRows  = 6144;
constexpr std::int32_t kZRows      = 6144;
constexpr std::int32_t kValueZRows = kValueRows + kZRows;
constexpr std::int32_t kHidden     = 5120;

std::int32_t leading_dimension(const Tensor& t) {
    return static_cast<std::int32_t>(t.nb[1] / sizeof(__nv_bfloat16));
}

struct GdnQkGeometry {
    static constexpr int kInputRows    = kHidden;
    static constexpr int kGroupsPerRow = kHidden / 64;
};

template <int XCols, int Stages, int KWarps = 8, int SideSlabs = 1>
void launch_value_z(const Tensor& x, const Weight& w, Tensor& value, Tensor& z,
                    cudaStream_t stream) {
    // value_z rows [0, 6144) are the GDN value projection and [6144, 12288) its z gate.
    const SmallTSplitStore epilogue{static_cast<__nv_bfloat16*>(value.data),
                                    static_cast<__nv_bfloat16*>(z.data),
                                    leading_dimension(value),
                                    leading_dimension(z),
                                    kValueRows,
                                    x.ne[1]};
    q5_small_t_mma_launch<kValueZRows, kHidden, XCols, Stages, SmallTSplitStore, KWarps, 1,
                          SideSlabs>(stream, static_cast<const __nv_bfloat16*>(x.data),
                                     static_cast<const std::uint8_t*>(w.qdata),
                                     static_cast<const std::uint8_t*>(w.qhigh),
                                     static_cast<const std::uint8_t*>(w.scales), epilogue, x.ne[1]);
}

template <int TileCols, int KWarps, int Stages, int SideGroups = 1>
void launch_qk(const Tensor& x, const Weight& w, Tensor& qk, cudaStream_t stream) {
    const SmallTSplitStore epilogue{static_cast<__nv_bfloat16*>(qk.data),
                                    static_cast<__nv_bfloat16*>(qk.data),
                                    leading_dimension(qk),
                                    leading_dimension(qk),
                                    kQkRows,
                                    x.ne[1]};
    q4_ksplit_mma_launch<GdnQkGeometry, TileCols, TileCols, SmallTSplitStore, Q4KSplitIdentityRows,
                         true, KWarps, Stages, 1, 2, SideGroups>(
        kQkRows / SmallTLayout<KWarps>::kRowsPerCta, stream,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), static_cast<__nv_bfloat16*>(qk.data), epilogue,
        Q4KSplitIdentityRows{}, x.ne[1]);
}

} // namespace

void q4_q5_gdn_input_small_t_launch(const Tensor& x, const Weight& qk_weight,
                                    const Weight& value_z_weight, Tensor& qk, Tensor& value,
                                    Tensor& z, cudaStream_t stream) {
    if (x.ne[1] < 1 || x.ne[1] > 32) {
        throw std::invalid_argument("Q4/Q5 GDN input small-T MMA requires T in [1,32]");
    }
    if (x.ne[0] != kHidden || qk_weight.n != kQkRows || value_z_weight.n != kValueZRows ||
        qk_weight.padded_shape[1] != kHidden || value_z_weight.padded_shape[1] != kHidden) {
        throw std::invalid_argument("Q4/Q5 GDN input small-T MMA: unsupported shape");
    }
    // Tiles share each staged activation slab (KWarps 4 or 2), and "side 4" fetches the scales and
    // high bits for four slabs at once. One kernel, cold L2, medians of 11 from two runs, us:
    //
    //                      T   kwarps 8          kwarps 4, s2 (side 1 / side 4)   kwarps 2, s2
    //   value_z [12288]    4   56.3-57.3 (s2)    61.4-62.5 / 59.4-61.4
    //   value_z [12288]    8   67.6              62.5-63.5 / 62.5-63.5
    //   value_z [12288]   16   79.9-80.9         75.8-76.8 / 73.7-74.8
    //   value_z [12288]   32                     122.9 (s1) / 127.0 (s1)          114.7-115.7
    //   query_key [4096]   8   21.5              20.5 / 20.5
    //   query_key [4096]  16                     25.6 / 24.6
    //   query_key [4096]  32                     38.9-39.9 / 39.9                 42.0
    const int columns = x.ne[1];
    if (columns <= 4) {
        launch_value_z<4, 2>(x, value_z_weight, value, z, stream);
    } else if (columns <= 8) {
        launch_value_z<8, 2, 4, 4>(x, value_z_weight, value, z, stream);
    } else if (columns <= 16) {
        launch_value_z<16, 2, 4, 4>(x, value_z_weight, value, z, stream);
    } else {
        launch_value_z<32, 2, 2>(x, value_z_weight, value, z, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    if (columns <= 8) {
        launch_qk<8, 4, 2>(x, qk_weight, qk, stream);
    } else if (columns <= 16) {
        launch_qk<16, 4, 2, 4>(x, qk_weight, qk, stream);
    } else {
        launch_qk<32, 4, 2>(x, qk_weight, qk, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
