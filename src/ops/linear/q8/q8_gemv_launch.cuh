#pragma once
#include "core/device.h"
#include "ops/common/math.h"
#include "ops/linear/q8/q8_a16_gemv.cuh"

namespace ninfer::ops::detail {
template <class Schedule, class Output, class Epilogue>
void launch_q8_a16_gemv(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    validate_q8_operands(operands);
    if (operands.tokens != 1 || operands.k % 8 != 0)
        throw std::invalid_argument("Q8 GEMV requires T=1 and K aligned to 8");
    if constexpr (Schedule::kStaticK > 0) {
        if (operands.k != Schedule::kStaticK || operands.padded_k != Schedule::kStaticK)
            throw std::invalid_argument(
                "Q8 GEMV static K requires matching, padding-free operands");
    }
    const auto launch = [&]<bool FullRows>() {
        q8_a16_gemv_kernel<Schedule, FullRows>
            <<<div_up(operands.rows, Schedule::kBlockRows), Schedule::kThreads, 0, stream>>>(
                operands, output, epilogue);
        CUDA_CHECK(cudaGetLastError());
    };
    if (operands.rows % Schedule::kBlockRows == 0)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

#if defined(NINFER_SM70)
template <int K, int Rows, class Output, class Epilogue>
void launch_q8_decode_columns(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                              cudaStream_t stream) {
    validate_q8_operands(operands);
    if (operands.k != K || operands.padded_k != K || operands.rows % Rows ||
        operands.tokens < 2 || operands.tokens > 8)
        throw std::invalid_argument("invalid Q8 decode column geometry");
    constexpr int columns = 4;
    q8_decode_columns_kernel<K, Rows, columns>
        <<<dim3(operands.rows / Rows, div_up(operands.tokens, columns)), Rows * 32, 0, stream>>>(
            operands, output, epilogue);
    CUDA_CHECK(cudaGetLastError());
}
#endif
} // namespace ninfer::ops::detail
