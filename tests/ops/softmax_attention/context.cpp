#include "ninfer/ops/softmax_attention.h"

#include "core/arena.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kD       = 128;
constexpr int kQHeads  = 32;
constexpr int kKVHeads = 8;
constexpr int kPage    = 64;
constexpr float kScale = 0.08838834764831844055f;
constexpr ops::AttentionHeadGeometry kGeometry{kD, kQHeads, kKVHeads};

constexpr ReductionCriterion kContextQueryBf16Criterion{
    .relative_l2                     = 2.95e-3,
    .gross_absolute                  = 3e-4,
    .gross_relative_to_max_reference = kBf16GrossRelativeFloor,
};

std::size_t q_index(int d, int q_head, int token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(q_head) +
                static_cast<std::size_t>(kQHeads) * static_cast<std::size_t>(token));
}

std::size_t query_kv_index(int d, int kv_head, int token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(kv_head) +
                static_cast<std::size_t>(kKVHeads) * static_cast<std::size_t>(token));
}

std::size_t context_index(int d, int kv_head, int position, int padded_context) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(position) +
                static_cast<std::size_t>(padded_context) * static_cast<std::size_t>(kv_head));
}

enum class MappingPattern {
    Identity,
    Offset,
    Fragmented,
};

std::vector<std::int32_t> page_mapping(int logical_pages, MappingPattern pattern) {
    std::vector<std::int32_t> mapping(static_cast<std::size_t>(logical_pages));
    for (int page = 0; page < logical_pages; ++page) {
        switch (pattern) {
        case MappingPattern::Identity:
            mapping[static_cast<std::size_t>(page)] = page;
            break;
        case MappingPattern::Offset:
            mapping[static_cast<std::size_t>(page)] = logical_pages + page;
            break;
        case MappingPattern::Fragmented:
            mapping[static_cast<std::size_t>(page)] = 2 * page + 1;
            break;
        }
    }
    return mapping;
}

const char* mapping_name(MappingPattern pattern) {
    switch (pattern) {
    case MappingPattern::Identity:
        return "identity";
    case MappingPattern::Offset:
        return "offset";
    case MappingPattern::Fragmented:
        return "fragmented";
    }
    return "unknown";
}

std::size_t physical_context_index(int d, int kv_head, int position, int physical_page,
                                   int physical_pages) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(position % kPage) +
                static_cast<std::size_t>(kPage) *
                    (static_cast<std::size_t>(physical_page) +
                     static_cast<std::size_t>(physical_pages) * static_cast<std::size_t>(kv_head)));
}

void scatter_context_mapping(std::vector<float>& physical, const std::vector<float>& logical,
                             int logical_stride, int storage_capacity,
                             const std::vector<std::int32_t>& mapping, int physical_pages) {
    for (int position = 0; position < storage_capacity; ++position) {
        const int physical_page = mapping[static_cast<std::size_t>(position / kPage)];
        for (int kv_head = 0; kv_head < kKVHeads; ++kv_head) {
            for (int d = 0; d < kD; ++d) {
                physical[physical_context_index(d, kv_head, position, physical_page,
                                                physical_pages)] =
                    logical[context_index(d, kv_head, position, logical_stride)];
            }
        }
    }
}

std::vector<float> scatter_context(const std::vector<float>& logical, int logical_stride,
                                   int storage_capacity, int physical_pages,
                                   const std::vector<std::int32_t>& mapping, std::uint32_t seed) {
    std::vector<float> physical(static_cast<std::size_t>(kD) * kPage * kKVHeads * physical_pages);
    fill_uniform(physical, seed, -0.9f, 0.9f);
    round_to_bf16(physical);
    scatter_context_mapping(physical, logical, logical_stride, storage_capacity, mapping,
                            physical_pages);
    return physical;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

void context_attention_oracle(const std::vector<float>& q, const std::vector<float>& query_k,
                              const std::vector<float>& query_v,
                              const std::vector<float>& context_k,
                              const std::vector<float>& context_v, int tokens, int context_length,
                              int valid_columns, int padded_context, std::vector<double>& out) {
    out.assign(static_cast<std::size_t>(kD) * kQHeads * tokens, 0.0);
    const int key_count = context_length + valid_columns;
    naive_dense_softmax_attention(
        kGeometry, valid_columns, key_count, static_cast<double>(kScale),
        [&](int d, int head, int token) { return static_cast<double>(q[q_index(d, head, token)]); },
        [&](int d, int head, int key) {
            return key < context_length
                       ? static_cast<double>(context_k[context_index(d, head, key, padded_context)])
                       : static_cast<double>(
                             query_k[query_kv_index(d, head, key - context_length)]);
        },
        [&](int d, int head, int key) {
            return key < context_length
                       ? static_cast<double>(context_v[context_index(d, head, key, padded_context)])
                       : static_cast<double>(
                             query_v[query_kv_index(d, head, key - context_length)]);
        },
        [](int, int) { return true; },
        [&](int d, int head, int token, double value) { out[q_index(d, head, token)] = value; });
}

PagedKVBatchLayerView make_context_view(DeviceBuffer& k, DeviceBuffer& v,
                                        DeviceBuffer& block_tables, int logical_pages,
                                        int physical_pages, int table_rows = 1) {
    return {
        .k_pages      = Tensor(k.p, DType::BF16, {kD, kPage, physical_pages, kKVHeads}),
        .v_pages      = Tensor(v.p, DType::BF16, {kD, kPage, physical_pages, kKVHeads}),
        .block_tables = Tensor(block_tables.p, DType::I32, {logical_pages, table_rows}),
        .head_dim     = kD,
        .num_kv_heads = kKVHeads,
        .storage      = KvCacheStorage::BFloat16,
    };
}

enum class InputProfile {
    Random,
    QueryVisibility,
};

int run_case(int tokens, int context_length, InputProfile profile = InputProfile::Random,
             int envelope_max = -1, MappingPattern mapping_pattern = MappingPattern::Identity,
             int valid_columns = -1, bool sparse_envelope_storage = false) {
    if (envelope_max < 0) envelope_max = context_length;
    if (valid_columns < 0) valid_columns = tokens;
    const int max_context      = std::max({context_length, envelope_max, 1});
    const int populated_rows   = std::max(context_length, 1);
    const int populated_pages  = (populated_rows + kPage - 1) / kPage;
    const int logical_pages    = (max_context + kPage - 1) / kPage;
    const int logical_capacity = logical_pages * kPage;
    const int logical_stride =
        ((sparse_envelope_storage ? populated_rows : max_context) + 127) / 128 * 128;
    const int physical_pages  = 2 * (sparse_envelope_storage ? populated_pages : logical_pages) + 1;
    const std::size_t q_count = static_cast<std::size_t>(kD) * kQHeads * tokens;
    const std::size_t query_kv_count = static_cast<std::size_t>(kD) * kKVHeads * tokens;
    const std::size_t logical_context_count =
        static_cast<std::size_t>(kD) * logical_stride * kKVHeads;
    const std::size_t physical_context_count =
        static_cast<std::size_t>(kD) * kPage * kKVHeads * physical_pages;

    std::vector<float> q(q_count);
    std::vector<float> query_k(query_kv_count);
    std::vector<float> query_v(query_kv_count);
    std::vector<float> context_k(logical_context_count);
    std::vector<float> context_v(logical_context_count);

    const auto seed = static_cast<unsigned>(tokens * 131 + context_length * 17);
    fill_uniform(q, 1001u + seed, -0.35f, 0.35f);
    fill_uniform(query_k, 2003u + seed, -0.4f, 0.4f);
    fill_uniform(query_v, 3001u + seed, -0.8f, 0.8f);
    fill_uniform(context_k, 4001u + seed, -0.4f, 0.4f);
    fill_uniform(context_v, 5003u + seed, -0.8f, 0.8f);

    if (profile == InputProfile::QueryVisibility) {
        std::fill(q.begin(), q.end(), 0.0f);
        std::fill(query_k.begin(), query_k.end(), 0.0f);
        std::fill(query_v.begin(), query_v.end(), 0.0f);
        std::fill(context_k.begin(), context_k.end(), 0.0f);
        std::fill(context_v.begin(), context_v.end(), 0.0f);
        for (int kv_head = 0; kv_head < kKVHeads; ++kv_head) {
            for (int d = 0; d < kD; ++d) { query_v[query_kv_index(d, kv_head, tokens - 1)] = 1.0f; }
        }
    }

    round_to_bf16(q);
    round_to_bf16(query_k);
    round_to_bf16(query_v);
    round_to_bf16(context_k);
    round_to_bf16(context_v);

    std::vector<double> reference;
    context_attention_oracle(q, query_k, query_v, context_k, context_v, tokens, context_length,
                             valid_columns, logical_stride, reference);

    std::vector<std::int32_t> mapping = page_mapping(logical_pages, mapping_pattern);
    if (sparse_envelope_storage) { std::fill(mapping.begin() + populated_pages, mapping.end(), 0); }
    if (context_length == 0 && envelope_max == 0) {
        mapping[0] = std::numeric_limits<std::int32_t>::max();
    }
    const int scattered_rows = sparse_envelope_storage ? populated_rows : logical_capacity;
    const std::vector<float> physical_k =
        context_length == 0 && envelope_max == 0
            ? std::vector<float>(static_cast<std::size_t>(kD) * kPage * kKVHeads * physical_pages,
                                 0.25f)
            : scatter_context(context_k, logical_stride, scattered_rows, physical_pages, mapping,
                              6007u + seed);
    const std::vector<float> physical_v =
        context_length == 0 && envelope_max == 0
            ? std::vector<float>(static_cast<std::size_t>(kD) * kPage * kKVHeads * physical_pages,
                                 -0.5f)
            : scatter_context(context_v, logical_stride, scattered_rows, physical_pages, mapping,
                              7001u + seed);

    const auto q_expected         = bf16_bits(q);
    const auto query_k_expected   = bf16_bits(query_k);
    const auto query_v_expected   = bf16_bits(query_v);
    const auto context_k_expected = bf16_bits(physical_k);
    const auto context_v_expected = bf16_bits(physical_v);
    const std::vector<int> length_expected{context_length};
    const std::vector<int> valid_expected{valid_columns};
    const std::vector<int> table_row_expected{0};

    DeviceBuffer d_q         = to_device(q_expected);
    DeviceBuffer d_query_k   = to_device(query_k_expected);
    DeviceBuffer d_query_v   = to_device(query_v_expected);
    DeviceBuffer d_context_k = to_device(context_k_expected);
    DeviceBuffer d_context_v = to_device(context_v_expected);
    DeviceBuffer d_table     = to_device(mapping);
    DeviceBuffer d_length    = to_device_i32(length_expected);
    DeviceBuffer d_valid     = to_device_i32(valid_expected);
    DeviceBuffer d_table_row = to_device_i32(table_row_expected);
    GuardedDeviceBuffer d_out(q_count * sizeof(std::uint16_t));
    d_out.fill(0x7f);

    Tensor q_tensor(d_q.p, DType::BF16, {kD, kQHeads, tokens, 1});
    Tensor query_k_tensor(d_query_k.p, DType::BF16, {kD, kKVHeads, tokens, 1});
    Tensor query_v_tensor(d_query_v.p, DType::BF16, {kD, kKVHeads, tokens, 1});
    Tensor length_tensor(d_length.p, DType::I32, {1});
    Tensor valid_tensor(d_valid.p, DType::I32, {1});
    Tensor table_row_tensor(d_table_row.p, DType::I32, {1});
    Tensor out_tensor(d_out.data(), DType::BF16, {kD, kQHeads, tokens, 1});
    PagedKVBatchLayerView context =
        make_context_view(d_context_k, d_context_v, d_table, logical_pages, physical_pages);
    const ops::ContextAttentionExecutionEnvelope envelope{0,
                                                          static_cast<std::uint32_t>(envelope_max)};
    const std::size_t workspace_bytes = ops::context_softmax_attention_workspace_capacity_bytes(
        kGeometry, envelope, tokens, tokens, 1);
    DeviceArena workspace(workspace_bytes);

    ops::context_softmax_attention(q_tensor, query_k_tensor, query_v_tensor, length_tensor,
                                   valid_tensor, table_row_tensor, kGeometry, kScale, context,
                                   envelope, workspace, out_tensor, nullptr);
    cuda_synchronize();

    std::string label = "context_softmax_attention T=" + std::to_string(tokens) +
                        " V=" + std::to_string(valid_columns) +
                        " L=" + std::to_string(context_length) +
                        " mapping=" + mapping_name(mapping_pattern);
    if (envelope_max != context_length) {
        label += " envelope=[0," + std::to_string(envelope_max) + "]";
    }
    if (sparse_envelope_storage) label += " sparse-envelope-storage";
    if (profile == InputProfile::QueryVisibility) label += " query-visibility";

    int failures =
        valid_columns == 0
            ? verify_exact(label.c_str(), from_device<std::uint16_t>(d_out.data(), q_count),
                           std::vector<std::uint16_t>(q_count, 0))
            : verify_reduction(label.c_str(), from_device_bf16(d_out.data(), q_count), reference,
                               kContextQueryBf16Criterion);
    failures += d_out.verify_guards((label + " output guards").c_str());
    failures += verify_exact((label + " q unchanged").c_str(),
                             from_device<std::uint16_t>(d_q, q_count), q_expected);
    failures +=
        verify_exact((label + " query k unchanged").c_str(),
                     from_device<std::uint16_t>(d_query_k, query_kv_count), query_k_expected);
    failures +=
        verify_exact((label + " query v unchanged").c_str(),
                     from_device<std::uint16_t>(d_query_v, query_kv_count), query_v_expected);
    failures += verify_exact((label + " context k unchanged").c_str(),
                             from_device<std::uint16_t>(d_context_k, physical_context_count),
                             context_k_expected);
    failures += verify_exact((label + " context v unchanged").c_str(),
                             from_device<std::uint16_t>(d_context_v, physical_context_count),
                             context_v_expected);
    failures += verify_exact((label + " block table unchanged").c_str(),
                             from_device<std::int32_t>(d_table, mapping.size()), mapping);
    failures += verify_exact((label + " context length unchanged").c_str(),
                             from_device<int>(d_length, 1), length_expected);
    failures += verify_exact((label + " valid columns unchanged").c_str(),
                             from_device<int>(d_valid, 1), valid_expected);
    failures += verify_exact((label + " table row unchanged").c_str(),
                             from_device<int>(d_table_row, 1), table_row_expected);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int graph_mapping_replay_case() {
    constexpr int tokens            = 1;
    constexpr int context_length    = 65;
    constexpr int logical_pages     = 2;
    constexpr int logical_capacity  = logical_pages * kPage;
    constexpr int physical_pages    = 6;
    constexpr int logical_stride    = 128;
    const std::size_t q_count       = static_cast<std::size_t>(kD) * kQHeads * tokens;
    const std::size_t query_count   = static_cast<std::size_t>(kD) * kKVHeads * tokens;
    const std::size_t context_count = static_cast<std::size_t>(kD) * logical_stride * kKVHeads;
    const std::size_t physical_count =
        static_cast<std::size_t>(kD) * kPage * kKVHeads * physical_pages;

    std::vector<float> q(q_count);
    std::vector<float> query_k(query_count);
    std::vector<float> query_v(query_count);
    std::vector<float> context_k(context_count);
    std::vector<float> context_v(context_count);
    fill_uniform(q, 11003u, -0.35f, 0.35f);
    fill_uniform(query_k, 12007u, -0.4f, 0.4f);
    fill_uniform(query_v, 13001u, -0.8f, 0.8f);
    fill_uniform(context_k, 14009u, -0.4f, 0.4f);
    fill_uniform(context_v, 15013u, -0.8f, 0.8f);
    round_to_bf16(q);
    round_to_bf16(query_k);
    round_to_bf16(query_v);
    round_to_bf16(context_k);
    round_to_bf16(context_v);

    const std::array<std::array<std::int32_t, logical_pages>, 3> replay_mappings{
        std::array<std::int32_t, logical_pages>{0, 1},
        std::array<std::int32_t, logical_pages>{2, 3},
        std::array<std::int32_t, logical_pages>{5, 4},
    };
    std::vector<float> physical_k(physical_count);
    std::vector<float> physical_v(physical_count);
    for (const auto& replay_mapping : replay_mappings) {
        const std::vector<std::int32_t> mapping(replay_mapping.begin(), replay_mapping.end());
        scatter_context_mapping(physical_k, context_k, logical_stride, logical_capacity, mapping,
                                physical_pages);
        scatter_context_mapping(physical_v, context_v, logical_stride, logical_capacity, mapping,
                                physical_pages);
    }

    std::vector<double> reference;
    context_attention_oracle(q, query_k, query_v, context_k, context_v, tokens, context_length,
                             tokens, logical_stride, reference);

    DeviceBuffer d_q         = to_device(bf16_bits(q));
    DeviceBuffer d_query_k   = to_device(bf16_bits(query_k));
    DeviceBuffer d_query_v   = to_device(bf16_bits(query_v));
    DeviceBuffer d_context_k = to_device(bf16_bits(physical_k));
    DeviceBuffer d_context_v = to_device(bf16_bits(physical_v));
    DeviceBuffer d_table     = to_device<std::int32_t>({0, 1});
    DeviceBuffer d_length    = to_device_i32({context_length});
    DeviceBuffer d_valid     = to_device_i32({tokens});
    DeviceBuffer d_table_row = to_device_i32({0});
    GuardedDeviceBuffer d_out(q_count * sizeof(std::uint16_t));
    Tensor q_tensor(d_q.p, DType::BF16, {kD, kQHeads, tokens, 1});
    Tensor query_k_tensor(d_query_k.p, DType::BF16, {kD, kKVHeads, tokens, 1});
    Tensor query_v_tensor(d_query_v.p, DType::BF16, {kD, kKVHeads, tokens, 1});
    Tensor length_tensor(d_length.p, DType::I32, {1});
    Tensor valid_tensor(d_valid.p, DType::I32, {1});
    Tensor table_row_tensor(d_table_row.p, DType::I32, {1});
    Tensor out_tensor(d_out.data(), DType::BF16, {kD, kQHeads, tokens, 1});
    PagedKVBatchLayerView context =
        make_context_view(d_context_k, d_context_v, d_table, logical_pages, physical_pages);
    constexpr ops::ContextAttentionExecutionEnvelope envelope{0, context_length};
    DeviceArena workspace(ops::context_softmax_attention_workspace_capacity_bytes(
        kGeometry, envelope, tokens, tokens, 1));

    cudaStream_t stream        = nullptr;
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda_check(cudaStreamCreate(&stream), "create context-attention stream");
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "begin context-attention capture");
    ops::context_softmax_attention(q_tensor, query_k_tensor, query_v_tensor, length_tensor,
                                   valid_tensor, table_row_tensor, kGeometry, kScale, context,
                                   envelope, workspace, out_tensor, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end context-attention capture");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "instantiate context-attention graph");

    int failures = 0;
    for (const auto& replay_mapping : replay_mappings) {
        d_table.copy_from_host(replay_mapping.data(), sizeof(replay_mapping));
        cuda_check(cudaGraphLaunch(executable, stream), "launch context-attention graph");
        cuda_synchronize(stream);
        const std::vector<std::int32_t> mapping(replay_mapping.begin(), replay_mapping.end());
        const std::string label =
            "context_softmax_attention graph mapping=" + std::to_string(mapping[0]) + "," +
            std::to_string(mapping[1]);
        failures += verify_reduction(label.c_str(), from_device_bf16(d_out.data(), q_count),
                                     reference, kContextQueryBf16Criterion);
        failures += verify_exact((label + " block table unchanged").c_str(),
                                 from_device<std::int32_t>(d_table, mapping.size()), mapping);
    }

    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    failures += d_out.verify_guards("context-attention graph output guards");
    return failures;
}

// [128,32,2] (group 16) global profile: non-causal draft slots over paged BF16 context.
constexpr int kG2KVHeads = 2;
constexpr ops::AttentionHeadGeometry kG2Geometry{kD, kQHeads, kG2KVHeads};

std::size_t query_kv_index_g2(int d, int kv_head, int token) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(kv_head) +
                static_cast<std::size_t>(kG2KVHeads) * static_cast<std::size_t>(token));
}

std::size_t physical_context_index_g2(int d, int kv_head, int position, int physical_page,
                                      int physical_pages) {
    return static_cast<std::size_t>(d) +
           static_cast<std::size_t>(kD) *
               (static_cast<std::size_t>(position % kPage) +
                static_cast<std::size_t>(kPage) *
                    (static_cast<std::size_t>(physical_page) +
                     static_cast<std::size_t>(physical_pages) * static_cast<std::size_t>(kv_head)));
}

int run_case_g2(int tokens, const std::vector<int>& lengths, const std::vector<int>& valids,
                int envelope_max, float scale, bool fragmented) {
    const int batch                = static_cast<int>(lengths.size());
    const int max_length           = *std::max_element(lengths.begin(), lengths.end());
    const int logical_pages        = std::max(1, (std::max(envelope_max, max_length) + kPage - 1) / kPage);
    const int logical_capacity     = logical_pages * kPage;
    const int pages_stride         = 2 * logical_pages + 1;
    const int physical_pages       = batch * pages_stride + 1;
    const std::size_t row_q        = static_cast<std::size_t>(kD) * kQHeads * tokens;
    const std::size_t row_kv       = static_cast<std::size_t>(kD) * kG2KVHeads * tokens;
    const std::size_t row_context  = static_cast<std::size_t>(kD) * logical_capacity * kG2KVHeads;
    const std::size_t physical_cnt = static_cast<std::size_t>(kD) * kPage * kG2KVHeads * physical_pages;

    std::vector<float> q(row_q * batch), query_k(row_kv * batch), query_v(row_kv * batch);
    std::vector<float> logical_k(row_context * batch), logical_v(row_context * batch);
    const auto seed = static_cast<unsigned>(tokens * 131 + max_length * 17 + batch * 7919);
    fill_uniform(q, 31001u + seed, -0.35f, 0.35f);
    fill_uniform(query_k, 32003u + seed, -0.4f, 0.4f);
    fill_uniform(query_v, 33007u + seed, -0.8f, 0.8f);
    fill_uniform(logical_k, 34009u + seed, -0.4f, 0.4f);
    fill_uniform(logical_v, 35011u + seed, -0.8f, 0.8f);
    round_to_bf16(q);
    round_to_bf16(query_k);
    round_to_bf16(query_v);
    round_to_bf16(logical_k);
    round_to_bf16(logical_v);

    // Per-batch page mapping: batch rows occupy disjoint physical page ranges.
    std::vector<std::vector<std::int32_t>> mappings(static_cast<std::size_t>(batch));
    std::vector<std::int32_t> block_tables(static_cast<std::size_t>(logical_pages * batch));
    std::vector<int> table_rows(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        mappings[static_cast<std::size_t>(b)].resize(static_cast<std::size_t>(logical_pages));
        table_rows[static_cast<std::size_t>(b)] = batch - 1 - b;
        for (int p = 0; p < logical_pages; ++p) {
            const int mapped = b * pages_stride + (fragmented ? 2 * p + 1 : p);
            mappings[static_cast<std::size_t>(b)][static_cast<std::size_t>(p)] = mapped;
            block_tables[static_cast<std::size_t>(table_rows[b] * logical_pages + p)] = mapped;
        }
    }

    std::vector<float> physical_k(physical_cnt), physical_v(physical_cnt);
    fill_uniform(physical_k, 36013u + seed, -0.9f, 0.9f);
    fill_uniform(physical_v, 37019u + seed, -0.9f, 0.9f);
    round_to_bf16(physical_k);
    round_to_bf16(physical_v);
    for (int b = 0; b < batch; ++b) {
        for (int position = 0; position < logical_capacity; ++position) {
            const int phys = mappings[static_cast<std::size_t>(b)]
                                     [static_cast<std::size_t>(position / kPage)];
            for (int kv = 0; kv < kG2KVHeads; ++kv) {
                for (int d = 0; d < kD; ++d) {
                    const std::size_t src = static_cast<std::size_t>(d) +
                                            static_cast<std::size_t>(kD) *
                                                (static_cast<std::size_t>(position) +
                                                 static_cast<std::size_t>(logical_capacity) * kv) +
                                            static_cast<std::size_t>(b) * row_context;
                    const std::size_t dst =
                        physical_context_index_g2(d, kv, position, phys, physical_pages);
                    physical_k[dst] = logical_k[src];
                    physical_v[dst] = logical_v[src];
                }
            }
        }
    }

    // FP64 oracle: every live query attends all of [0,L) ++ [0,V) (non-causal).
    std::vector<double> expected(row_q * batch, 0.0);
    for (int b = 0; b < batch; ++b) {
        if (valids[static_cast<std::size_t>(b)] <= 0) { continue; }
        const int length = lengths[static_cast<std::size_t>(b)];
        const int valid  = valids[static_cast<std::size_t>(b)];
        std::vector<double> row_expected(row_q, 0.0);
        naive_dense_softmax_attention(
            kG2Geometry, valid, length + valid, static_cast<double>(scale),
            [&](int d, int head, int token) {
                return static_cast<double>(
                    q[q_index(d, head, token) + static_cast<std::size_t>(b) * row_q]);
            },
            [&](int d, int head, int key) {
                return key < length
                           ? static_cast<double>(logical_k[static_cast<std::size_t>(d) +
                                                           static_cast<std::size_t>(kD) *
                                                               (static_cast<std::size_t>(key) +
                                                                static_cast<std::size_t>(logical_capacity) * head) +
                                                           static_cast<std::size_t>(b) * row_context])
                           : static_cast<double>(
                                 query_k[query_kv_index_g2(d, head, key - length) +
                                         static_cast<std::size_t>(b) * row_kv]);
            },
            [&](int d, int head, int key) {
                return key < length
                           ? static_cast<double>(logical_v[static_cast<std::size_t>(d) +
                                                           static_cast<std::size_t>(kD) *
                                                               (static_cast<std::size_t>(key) +
                                                                static_cast<std::size_t>(logical_capacity) * head) +
                                                           static_cast<std::size_t>(b) * row_context])
                           : static_cast<double>(
                                 query_v[query_kv_index_g2(d, head, key - length) +
                                         static_cast<std::size_t>(b) * row_kv]);
            },
            [](int, int) { return true; },
            [&](int d, int head, int token, double value) {
                row_expected[q_index(d, head, token)] = value;
            });
        for (int t = 0; t < valid; ++t) {
            const std::size_t off = static_cast<std::size_t>(t) * kD * kQHeads;
            std::copy_n(row_expected.begin() + static_cast<std::ptrdiff_t>(off),
                        static_cast<std::ptrdiff_t>(kD) * kQHeads,
                        expected.begin() + static_cast<std::ptrdiff_t>(
                                               static_cast<std::size_t>(b) * row_q + off));
        }
    }
    const bool all_zero = std::all_of(valids.begin(), valids.end(), [](int v) { return v <= 0; });

    DeviceBuffer d_q = to_device(bf16_bits(q));
    DeviceBuffer d_query_k = to_device(bf16_bits(query_k));
    DeviceBuffer d_query_v = to_device(bf16_bits(query_v));
    DeviceBuffer d_context_k = to_device(bf16_bits(physical_k));
    DeviceBuffer d_context_v = to_device(bf16_bits(physical_v));
    DeviceBuffer d_table = to_device(block_tables);
    DeviceBuffer d_length = to_device_i32(lengths);
    DeviceBuffer d_valid = to_device_i32(valids);
    DeviceBuffer d_table_row = to_device_i32(table_rows);
    GuardedDeviceBuffer d_out(row_q * batch * sizeof(std::uint16_t));
    d_out.fill(0x7f);

    Tensor q_tensor(d_q.p, DType::BF16, {kD, kQHeads, tokens, batch});
    Tensor query_k_tensor(d_query_k.p, DType::BF16, {kD, kG2KVHeads, tokens, batch});
    Tensor query_v_tensor(d_query_v.p, DType::BF16, {kD, kG2KVHeads, tokens, batch});
    Tensor length_tensor(d_length.p, DType::I32, {batch});
    Tensor valid_tensor(d_valid.p, DType::I32, {batch});
    Tensor table_row_tensor(d_table_row.p, DType::I32, {batch});
    Tensor out_tensor(d_out.data(), DType::BF16, {kD, kQHeads, tokens, batch});
    PagedKVBatchLayerView context{
        .k_pages      = Tensor(d_context_k.p, DType::BF16, {kD, kPage, physical_pages, kG2KVHeads}),
        .v_pages      = Tensor(d_context_v.p, DType::BF16, {kD, kPage, physical_pages, kG2KVHeads}),
        .block_tables = Tensor(d_table.p, DType::I32, {logical_pages, batch}),
        .head_dim     = kD,
        .num_kv_heads = kG2KVHeads,
        .storage      = KvCacheStorage::BFloat16,
    };
    const ops::ContextAttentionExecutionEnvelope envelope{0,
                                                          static_cast<std::uint32_t>(envelope_max)};
    const std::size_t workspace_bytes = ops::context_softmax_attention_workspace_capacity_bytes(
        kG2Geometry, envelope, tokens, tokens, batch);
    DeviceArena workspace(workspace_bytes);
    ops::context_softmax_attention(q_tensor, query_k_tensor, query_v_tensor, length_tensor,
                                   valid_tensor, table_row_tensor, kG2Geometry, scale, context,
                                   envelope, workspace, out_tensor, nullptr);
    cuda_synchronize();

    std::string label = "context_softmax_attention [128,32,2] T=" + std::to_string(tokens) +
                        " B=" + std::to_string(batch) +
                        " L=" + std::to_string(max_length) +
                        (fragmented ? " fragmented" : " identity");
    int failures =
        all_zero ? verify_exact(label.c_str(), from_device<std::uint16_t>(d_out.data(), row_q * batch),
                                std::vector<std::uint16_t>(row_q * batch, 0))
                 : verify_reduction(label.c_str(),
                                    from_device_bf16(d_out.data(), row_q * batch), expected,
                                    kContextQueryBf16Criterion);
    failures += d_out.verify_guards((label + " output guards").c_str());
    failures += verify_exact((label + " q unchanged").c_str(),
                             from_device<std::uint16_t>(d_q, row_q * batch), bf16_bits(q));
    failures += verify_exact((label + " context k unchanged").c_str(),
                             from_device<std::uint16_t>(d_context_k, physical_cnt),
                             bf16_bits(physical_k));
    failures += verify_exact((label + " block table unchanged").c_str(),
                             from_device<std::int32_t>(d_table, block_tables.size()), block_tables);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int g2_rejection_cases() {
    int failures = 0;
    constexpr ops::ContextAttentionExecutionEnvelope envelope{0, 0};
    try {
        (void)ops::context_softmax_attention_workspace_capacity_bytes(kG2Geometry, envelope, 1, 8, 1);
        std::cerr << "context_softmax_attention [128,32,2] accepted T=8\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    const std::size_t interval = ops::context_softmax_attention_workspace_capacity_bytes(
        kG2Geometry, {0, 4096}, 1, 7, 1);
    const std::size_t at_max = ops::context_softmax_attention_workspace_capacity_bytes(
        kG2Geometry, {0, 4096}, 7, 7, 1);
    if (interval != at_max) {
        std::cerr << "context_softmax_attention [128,32,2] interval capacity != T=7 capacity\n";
        ++failures;
    }

    // Host-side validation rejections on otherwise well-formed views (nothing launches).
    DeviceBuffer d_q = to_device(std::vector<std::uint16_t>(4096, 0));
    DeviceBuffer d_kv = to_device(std::vector<std::uint16_t>(512, 0));
    DeviceBuffer d_i32 = to_device_i32({0});
    const auto attempt = [&](const Tensor& q_t, float scale, int context_kv_heads) {
        Tensor qk(d_kv.p, DType::BF16, {kD, kG2KVHeads, q_t.ne[2], 1});
        Tensor length_t(d_i32.p, DType::I32, {1});
        PagedKVBatchLayerView context{
            .k_pages      = Tensor(d_kv.p, DType::BF16, {kD, kPage, 1, context_kv_heads}),
            .v_pages      = Tensor(d_kv.p, DType::BF16, {kD, kPage, 1, context_kv_heads}),
            .block_tables = Tensor(d_i32.p, DType::I32, {1, 1}),
            .head_dim     = kD,
            .num_kv_heads = context_kv_heads,
            .storage      = KvCacheStorage::BFloat16,
        };
        DeviceArena workspace(4096);
        Tensor out_t(d_q.p, DType::BF16, {kD, kQHeads, q_t.ne[2], 1});
        ops::context_softmax_attention(q_t, qk, qk, length_t, length_t, length_t, kG2Geometry, scale,
                                       context, envelope, workspace, out_t, nullptr);
    };
    const Tensor q7(d_q.p, DType::BF16, {kD, kQHeads, 7, 1});
    const Tensor q8(d_q.p, DType::BF16, {kD, kQHeads, 8, 1});
    try {
        attempt(q8, kScale, kG2KVHeads);
        std::cerr << "context_softmax_attention [128,32,2] accepted T=8 call\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        attempt(q7, 0.0f, kG2KVHeads);
        std::cerr << "context_softmax_attention [128,32,2] accepted zero scale\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    try {
        attempt(q7, kScale, kKVHeads);
        std::cerr << "context_softmax_attention [128,32,2] accepted 8-KV context\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    return failures;
}

int batch_table_case() {
    constexpr int tokens            = 2;
    constexpr int batch             = 2;
    constexpr int logical_pages     = 2;
    constexpr int logical_capacity  = logical_pages * kPage;
    constexpr int physical_pages    = 6;
    const std::size_t row_q_count   = static_cast<std::size_t>(kD) * kQHeads * tokens;
    const std::size_t row_kv_count  = static_cast<std::size_t>(kD) * kKVHeads * tokens;
    const std::size_t logical_count = static_cast<std::size_t>(kD) * logical_capacity * kKVHeads;
    const std::size_t physical_count =
        static_cast<std::size_t>(kD) * kPage * kKVHeads * physical_pages;

    std::vector<float> q(row_q_count * batch);
    std::vector<float> query_k(row_kv_count * batch);
    std::vector<float> query_v(row_kv_count * batch);
    std::vector<float> logical_k(logical_count * batch);
    std::vector<float> logical_v(logical_count * batch);
    std::vector<float> physical_k(physical_count);
    std::vector<float> physical_v(physical_count);
    fill_uniform(q, 16001u, -0.35f, 0.35f);
    fill_uniform(query_k, 17011u, -0.4f, 0.4f);
    fill_uniform(query_v, 18013u, -0.8f, 0.8f);
    fill_uniform(logical_k, 19001u, -0.4f, 0.4f);
    fill_uniform(logical_v, 20011u, -0.8f, 0.8f);
    fill_uniform(physical_k, 21001u, -0.9f, 0.9f);
    fill_uniform(physical_v, 22003u, -0.9f, 0.9f);
    round_to_bf16(q);
    round_to_bf16(query_k);
    round_to_bf16(query_v);
    round_to_bf16(logical_k);
    round_to_bf16(logical_v);
    round_to_bf16(physical_k);
    round_to_bf16(physical_v);

    const std::vector<std::int32_t> block_tables{0, 2, 5, 3};
    for (int row = 0; row < batch; ++row) {
        const std::vector<float> row_k(
            logical_k.begin() + static_cast<std::ptrdiff_t>(row * logical_count),
            logical_k.begin() + static_cast<std::ptrdiff_t>((row + 1) * logical_count));
        const std::vector<float> row_v(
            logical_v.begin() + static_cast<std::ptrdiff_t>(row * logical_count),
            logical_v.begin() + static_cast<std::ptrdiff_t>((row + 1) * logical_count));
        const std::vector<std::int32_t> mapping(
            block_tables.begin() + static_cast<std::ptrdiff_t>(row * logical_pages),
            block_tables.begin() + static_cast<std::ptrdiff_t>((row + 1) * logical_pages));
        scatter_context_mapping(physical_k, row_k, logical_capacity, logical_capacity, mapping,
                                physical_pages);
        scatter_context_mapping(physical_v, row_v, logical_capacity, logical_capacity, mapping,
                                physical_pages);
    }

    const std::vector<std::int32_t> lengths{65, 1};
    const std::vector<std::int32_t> valid{2, 1};
    const std::vector<std::int32_t> table_rows{1, 0};
    DeviceBuffer d_q          = to_device(bf16_bits(q));
    DeviceBuffer d_query_k    = to_device(bf16_bits(query_k));
    DeviceBuffer d_query_v    = to_device(bf16_bits(query_v));
    DeviceBuffer d_context_k  = to_device(bf16_bits(physical_k));
    DeviceBuffer d_context_v  = to_device(bf16_bits(physical_v));
    DeviceBuffer d_tables     = to_device(block_tables);
    DeviceBuffer d_lengths    = to_device(lengths);
    DeviceBuffer d_valid      = to_device(valid);
    DeviceBuffer d_table_rows = to_device(table_rows);
    GuardedDeviceBuffer d_out(row_q_count * batch * sizeof(std::uint16_t));
    d_out.fill(0x7f);

    Tensor q_tensor(d_q.p, DType::BF16, {kD, kQHeads, tokens, batch});
    Tensor query_k_tensor(d_query_k.p, DType::BF16, {kD, kKVHeads, tokens, batch});
    Tensor query_v_tensor(d_query_v.p, DType::BF16, {kD, kKVHeads, tokens, batch});
    Tensor length_tensor(d_lengths.p, DType::I32, {batch});
    Tensor valid_tensor(d_valid.p, DType::I32, {batch});
    Tensor table_row_tensor(d_table_rows.p, DType::I32, {batch});
    Tensor out_tensor(d_out.data(), DType::BF16, {kD, kQHeads, tokens, batch});
    auto context =
        make_context_view(d_context_k, d_context_v, d_tables, logical_pages, physical_pages, batch);
    constexpr ops::ContextAttentionExecutionEnvelope envelope{0, 65};

    std::vector<double> expected(row_q_count * batch);
    for (int b = 0; b < batch; ++b) {
        const auto q_begin     = q.begin() + static_cast<std::ptrdiff_t>(b * row_q_count);
        const auto kv_begin    = query_k.begin() + static_cast<std::ptrdiff_t>(b * row_kv_count);
        const int selected_row = table_rows[static_cast<std::size_t>(b)];
        const auto context_begin =
            logical_k.begin() + static_cast<std::ptrdiff_t>(selected_row * logical_count);
        const std::vector<float> row_q(q_begin, q_begin + row_q_count);
        const std::vector<float> row_query_k(kv_begin, kv_begin + row_kv_count);
        const auto query_v_begin = query_v.begin() + static_cast<std::ptrdiff_t>(b * row_kv_count);
        const std::vector<float> row_query_v(query_v_begin, query_v_begin + row_kv_count);
        const std::vector<float> row_context_k(context_begin, context_begin + logical_count);
        const auto context_v_begin =
            logical_v.begin() + static_cast<std::ptrdiff_t>(selected_row * logical_count);
        const std::vector<float> row_context_v(context_v_begin, context_v_begin + logical_count);
        std::vector<double> row_expected;
        context_attention_oracle(row_q, row_query_k, row_query_v, row_context_k, row_context_v,
                                 tokens, lengths[static_cast<std::size_t>(b)],
                                 valid[static_cast<std::size_t>(b)], logical_capacity,
                                 row_expected);
        std::copy(row_expected.begin(), row_expected.end(),
                  expected.begin() + static_cast<std::ptrdiff_t>(b * row_q_count));
    }

    DeviceArena workspace(ops::context_softmax_attention_workspace_capacity_bytes(
        kGeometry, envelope, tokens, tokens, batch));
    ops::context_softmax_attention(q_tensor, query_k_tensor, query_v_tensor, length_tensor,
                                   valid_tensor, table_row_tensor, kGeometry, kScale, context,
                                   envelope, workspace, out_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_reduction("context_softmax_attention B=2 mixed lengths and table rows",
                                    from_device_bf16(d_out.data(), row_q_count * batch), expected,
                                    kContextQueryBf16Criterion);
    failures += d_out.verify_guards("context-attention B=2 output guards");
    return failures;
}

} // namespace

int run_softmax_attention_context_tests() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }

    int failures = 0;
    constexpr ops::ContextAttentionExecutionEnvelope capacity_envelope{0, 196609};
    const std::size_t interval = ops::context_softmax_attention_workspace_capacity_bytes(
        kGeometry, capacity_envelope, 1, 16, 1);
    const std::size_t witness = std::max(ops::context_softmax_attention_workspace_capacity_bytes(
                                             kGeometry, capacity_envelope, 8, 8, 1),
                                         ops::context_softmax_attention_workspace_capacity_bytes(
                                             kGeometry, capacity_envelope, 16, 16, 1));
    if (interval != witness) {
        std::cerr << "context-attention interval capacity missed a token-band endpoint\n";
        ++failures;
    }
    try {
        (void)ops::context_softmax_attention_workspace_capacity_bytes(kGeometry, capacity_envelope,
                                                                      9, 8, 1);
        std::cerr << "context-attention accepted an invalid token interval\n";
        ++failures;
    } catch (const std::invalid_argument&) {}
    failures += run_case(1, 0);
    failures += run_case(2, 1);
    failures += run_case(1, 63);
    failures += run_case(2, 64, InputProfile::Random, -1, MappingPattern::Offset);
    failures += run_case(4, 65, InputProfile::Random, -1, MappingPattern::Fragmented);
    failures += run_case(8, 95, InputProfile::Random, 4096, MappingPattern::Fragmented);
    failures += run_case(16, 65, InputProfile::Random, 65537, MappingPattern::Fragmented, 16, true);
    failures += run_case(16, 257);
    failures += run_case(1, 4096, InputProfile::Random, -1, MappingPattern::Fragmented);
    failures += run_case(4, 0, InputProfile::QueryVisibility);
    failures += run_case(8, 0, InputProfile::Random, 0, MappingPattern::Identity, 0);
    failures += run_case(8, 65, InputProfile::Random, 65, MappingPattern::Fragmented, 0);
    failures += graph_mapping_replay_case();
    failures += batch_table_case();
    failures += run_case_g2(1, {0}, {1}, 0, kScale, false);
    failures += run_case_g2(7, {0}, {7}, 0, kScale, false);
    failures += run_case_g2(3, {65}, {2}, 65, kScale, true);
    failures += run_case_g2(7, {130}, {7}, 130, kScale, true);
    failures += run_case_g2(5, {257}, {5}, 16384, kScale, true);
    failures += run_case_g2(6, {63}, {4}, 63, kScale, false);
    failures += run_case_g2(2, {0}, {0}, 0, kScale, false);
    failures += run_case_g2(4, {1, 64}, {3, 1}, 64, 0.05f, true);
    failures += g2_rejection_cases();

    if (failures != 0) {
        std::cerr << "context_softmax_attention failures=" << failures << '\n';
        return 1;
    }
    std::cout << "context_softmax_attention: PASS\n";
    return 0;
}
