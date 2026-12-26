#include "ninfer/ops/draft_tree.h"

#include "ops/candidate_selector/bf16/candidate_selector_path_kernels.h"
#include "ops/candidate_selector/bf16/draft_tree_kernels.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kCandidates = 16;
constexpr std::int32_t kRank       = 256;

[[noreturn]] void refuse(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string(op) + ": " + what);
}

// A [n0,n1] I32/I64 matrix whose rows of n0 elements are contiguous (a narrowed round frame views
// its leading elements this way).
void require_matrix(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, const char* op,
                    const char* label) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != 1 ||
        t.ne[3] != 1 || !t.is_contiguous()) {
        refuse(op, std::string("invalid ") + label);
    }
}

void require_batch(std::int32_t batch, const char* op) {
    if (batch < 1 || batch > 8) refuse(op, "B must be in [1,8]");
}

} // namespace

std::size_t candidate_selector_tree_workspace_bytes(std::int32_t k, std::int32_t batch) {
    if (k < 1 || k > 15) refuse("candidate_selector_tree", "K must be in [1,15]");
    require_batch(batch, "candidate_selector_tree");
    return static_cast<std::size_t>(kCandidates) * kCandidates * k * batch * sizeof(float) + 256;
}

void candidate_selector_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const Tensor& current_extents,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                             Tensor& parents, Tensor& ancestor_masks, Tensor& rope_positions,
                             Tensor& tree_rows, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op = "candidate_selector_tree";
    const std::int32_t k     = candidate_ids.ne[1];
    const std::int32_t batch = candidate_ids.ne[2];
    if (k < 1 || k > 15) refuse(op, "K must be in [1,15]");
    require_batch(batch, op);
    if (candidate_ids.dtype != DType::I32 || candidate_ids.ne[0] != kCandidates ||
        !candidate_ids.is_contiguous() || unary_scores.dtype != DType::FP32 ||
        unary_scores.ne[0] != kCandidates || unary_scores.ne[1] != k || unary_scores.ne[2] != batch ||
        projected_hidden.dtype != DType::BF16 || projected_hidden.ne[0] != kRank ||
        projected_hidden.ne[1] != k || projected_hidden.ne[2] != batch ||
        predecessor_codebook.ne[0] != kRank || successor_codebook.ne[0] != kRank ||
        predecessor_codebook.ne[1] != successor_codebook.ne[1] ||
        // candidate_selector_path's registered vocabularies: Qwen3.5's 248320 rows, Glimmer's 202048.
        (predecessor_codebook.ne[1] != 248320 && predecessor_codebook.ne[1] != 202048) ||
        configs == nullptr) {
        refuse(op, "inputs must be those of candidate_selector_path");
    }
    require_matrix(anchors, DType::I32, batch, 1, op, "anchors");
    require_matrix(base_positions, DType::I32, batch, 1, op, "base_positions");
    require_matrix(current_extents, DType::I32, batch, 1, op, "current_extents");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    if (proposal_q.dtype != DType::FP32 || proposal_q.ne[0] != kCandidates || proposal_q.ne[1] != k ||
        proposal_q.ne[2] != batch || !proposal_q.is_contiguous()) {
        refuse(op, "invalid proposal_q");
    }
    require_matrix(parents, DType::I32, k, batch, op, "parents");
    require_matrix(ancestor_masks, DType::I64, k + 1, batch, op, "ancestor_masks");
    require_matrix(rope_positions, DType::I32, k + 1, batch, op, "rope_positions");
    require_matrix(tree_rows, DType::I32, batch, 1, op, "tree_rows");
    auto scope   = workspace.scope();
    Tensor edges = workspace.alloc(DType::FP32, {kCandidates, kCandidates, k, batch});
    detail::candidate_selector_tree_launch(
        candidate_ids, unary_scores, projected_hidden, anchors, predecessor_codebook,
        successor_codebook, base_positions, current_extents, configs, drafts, proposal_q, parents,
        ancestor_masks, rope_positions, tree_rows, static_cast<float*>(edges.data), stream);
}

void draft_tree_linearize(const Tensor& tree_rows, const Tensor& parents,
                          const Tensor& current_extents, Tensor& drafts, Tensor& target_tokens,
                          Tensor& path, std::int32_t token_domain, cudaStream_t stream) {
    constexpr const char* op = "draft_tree_linearize";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || k >= kDraftTreeMaximumColumns) refuse(op, "K must be in [1,63]");
    require_batch(batch, op);
    if (token_domain < 2) refuse(op, "token_domain must be at least 2");
    require_matrix(tree_rows, DType::I32, batch, 1, op, "tree_rows");
    require_matrix(parents, DType::I32, k, batch, op, "parents");
    require_matrix(current_extents, DType::I32, batch, 1, op, "current_extents");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_matrix(target_tokens, DType::I32, k + 1, batch, op, "target_tokens");
    require_matrix(path, DType::I32, k + 1, batch, op, "path");
    detail::draft_tree_linearize_launch(
        {static_cast<const std::int32_t*>(tree_rows.data),
         static_cast<const std::int32_t*>(parents.data),
         static_cast<const std::int32_t*>(current_extents.data),
         static_cast<std::int32_t*>(drafts.data), static_cast<std::int32_t*>(target_tokens.data),
         static_cast<std::int32_t*>(path.data), token_domain, k},
        batch, stream);
}

void draft_tree_compact_columns(const Tensor& path, const Tensor& rows, Tensor& values,
                                cudaStream_t stream) {
    constexpr const char* op = "draft_tree_compact_columns";
    const std::int32_t width = path.ne[0];
    const std::int32_t batch = path.ne[1];
    if (width < 1 || width > kDraftTreeMaximumColumns) refuse(op, "W must be in [1,64]");
    require_batch(batch, op);
    require_matrix(path, DType::I32, width, batch, op, "path");
    if (rows.data != nullptr) require_matrix(rows, DType::I32, batch, 1, op, "rows");
    if (values.data == nullptr || dtype_size(values.dtype) != 2 || values.ne[1] < width ||
        values.nb[0] != 2 || values.ne[3] != 1) {
        refuse(op, "values must be a [D,W,R] tensor of 2-byte elements with contiguous columns");
    }
    if (rows.data == nullptr && values.ne[2] < batch) refuse(op, "values has fewer rows than path");
    const detail::DraftTreeCompactArgs args{static_cast<const std::int32_t*>(path.data),
                                            static_cast<const std::int32_t*>(rows.data),
                                            values.data,
                                            values.ne[0],
                                            static_cast<std::int64_t>(values.nb[1]),
                                            static_cast<std::int64_t>(values.nb[2]),
                                            width};
    const bool vector = values.ne[0] % 8 == 0 && reinterpret_cast<std::uintptr_t>(values.data) % 16 == 0 &&
                        values.nb[1] % 16 == 0 && values.nb[2] % 16 == 0;
    detail::draft_tree_compact_launch(args, batch, vector, stream);
}

void kv_cache_compact_tree(std::span<const PagedKVBatchLayerView> layers, const Tensor& path,
                           const Tensor& base_positions, const Tensor& kv_table_rows,
                           cudaStream_t stream) {
    constexpr const char* op = "kv_cache_compact_tree";
    const std::int32_t width = path.ne[0];
    const std::int32_t batch = path.ne[1];
    if (layers.empty() || layers.size() > detail::kKvCompactMaximumLayers) {
        refuse(op, "between 1 and 64 layers");
    }
    if (width < 1 || width > kDraftTreeMaximumColumns) refuse(op, "W must be in [1,64]");
    require_batch(batch, op);
    require_matrix(path, DType::I32, width, batch, op, "path");
    require_matrix(base_positions, DType::I32, batch, 1, op, "base_positions");
    require_matrix(kv_table_rows, DType::I32, batch, 1, op, "kv_table_rows");
    detail::KvCompactTreeArgs args{};
    for (std::size_t l = 0; l < layers.size(); ++l) {
        const auto& layer = layers[l];
        const bool bf16   = layer.storage == KvCacheStorage::BFloat16;
        const bool k8i4   = layer.storage == KvCacheStorage::Int8KeyInt4Value;
        const bool rk4v4  = layer.storage == KvCacheStorage::RotatedLloyd4KeyInt4Value;
        if ((!bf16 && !k8i4 && !rk4v4) || layer.head_dim != 128 || layer.num_kv_heads != 2 ||
            layer.block_tables.data == nullptr || layer.block_tables.dtype != DType::I32 ||
            !layer.block_tables.is_contiguous() || layer.block_tables.ne[0] <= 0 ||
            layer.k_pages.data == nullptr || layer.v_pages.data == nullptr) {
            refuse(op, "every layer must be a BF16 or D128 k8i4/rk4v4 [128, 2 heads] cache over "
                       "an int32 block table");
        }
        if (bf16) {
            if (layer.k_pages.dtype != DType::BF16 || layer.v_pages.dtype != DType::BF16) {
                refuse(op, "BF16 layers need BF16 K/V planes");
            }
            args.storages[l] = detail::kKvCompactStorageBf16;
        } else {
            const bool dtype_ok =
                layer.k_pages.dtype == (k8i4 ? DType::I8 : DType::U8) &&
                layer.v_pages.dtype == DType::U8 && layer.k_scale_pages.data != nullptr &&
                layer.v_scale_pages.data != nullptr &&
                layer.k_scale_pages.dtype == DType::FP16 &&
                layer.v_scale_pages.dtype == DType::FP16;
            if (!dtype_ok) {
                refuse(op, "k8i4/rk4v4 layers need code planes and FP16 scale planes");
            }
            args.storages[l]       = k8i4 ? detail::kKvCompactStorageK8I4
                                          : detail::kKvCompactStorageRk4V4;
            args.k_scale_planes[l] = layer.k_scale_pages.data;
            args.v_scale_planes[l] = layer.v_scale_pages.data;
        }
        args.k_planes[l]      = layer.k_pages.data;
        args.v_planes[l]      = layer.v_pages.data;
        args.tables[l]        = static_cast<const std::int32_t*>(layer.block_tables.data);
        args.table_strides[l] = layer.block_tables.ne[0];
    }
    args.table_rows     = static_cast<const std::int32_t*>(kv_table_rows.data);
    args.base_positions = static_cast<const std::int32_t*>(base_positions.data);
    args.path           = static_cast<const std::int32_t*>(path.data);
    args.width          = width;
    detail::kv_cache_compact_tree_launch(args, static_cast<int>(layers.size()), batch, stream);
}

} // namespace ninfer::ops
