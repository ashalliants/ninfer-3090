#pragma once

// Written for NInfer-3090 (Mistral 5 NemoChonk bring-up). The pattern follows src/models/dsv4/weights.h.
//
// NemoChonk's logical parameters as the converter names them (tools/convert/nemochonk.py; the table in
// docs/maintainer/nemochonk-model.md). A block has its mixer's weights (GDP or DSA) and, when it has an FFN, the
// FFN reader/writer and either the dense FFN or the MoE. The routed experts of a MoE block are one
// mxfp4_up_down_record_v1 bank, left in the artifact file and served by the expert cache. Every weight is BF16
// except the router biases (FP32) and the expert banks (MXFP4 records). The MXFP8 linears (DSA projections,
// the indexer query, the dense and shared FFNs) are stored as their MXFP8 values in BF16.

#include "core/weight_view.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::nemochonk {

struct WeightId {
    std::size_t index                          = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<std::size_t>::max(); }
};

struct BoundWeight {
    std::string name;
    WeightView view; // empty for a bank left in the file
};

// A read of the wide residual: sigmoid-weighted stream mix [S] and its RMSNorm [D].
struct ReaderWeights {
    WeightId logit, norm;
};

// A write: per-stream write and retention logits [S].
struct WriterWeights {
    WeightId write_logit, retention_logit;
};

struct GdpWeights {
    WeightId query, key, value, gate, decay, beta, output; // [rows, D] BF16; output [D, H dv]
    WeightId query_conv, key_conv, value_conv;             // [rows, K]
    WeightId a_log, dt_bias, output_norm;                  // [H], [H], [H dv]
};

struct DsaWeights {
    WeightId query, key, value, output; // MXFP8 values in BF16
    WeightId index_query;               // MXFP8 values, [heads x 128, D]
    WeightId index_key, index_weights;  // BF16 [128, D], [heads, D]
    WeightId index_query_norm, index_query_norm_bias, index_key_norm, index_key_norm_bias;
};

struct DenseFfnWeights {
    WeightId up, down; // MXFP8 values
};

struct MoeWeights {
    ReaderWeights shortcut; // shortcut_read_logit, shortcut_norm: the pre-mixer read the router and experts take
    WeightId router;        // BF16 [E, D]
    WeightId router_bias;   // FP32 [E]
    WeightId latent_down, latent_norm, latent_up;
    WeightId shared_up, shared_down; // MXFP8 values
    WeightId experts;                // mxfp4_up_down_record_v1 [E, latent, intermediate], left in the file
};

struct BlockWeights {
    ReaderWeights attention_read;
    WriterWeights attention_write;
    std::optional<GdpWeights> gdp;
    std::optional<DsaWeights> dsa;
    std::optional<ReaderWeights> ffn_read;
    std::optional<WriterWeights> ffn_write;
    std::optional<DenseFfnWeights> dense;
    std::optional<MoeWeights> moe;
};

// The MTP draft layer (tools/nemochonk/reference.py, class MTP): the input projection of [norm(embed(next));
// norm(h)], its own DSA attention and MoE with no wide residual (moe.shortcut.logit is invalid: the router and
// experts read a plain RMSNorm of the layer's input), the final norm. Its routed experts are one more bank, after
// the MoE blocks'.
struct MtpWeights {
    WeightId embed_norm, hidden_norm, projection; // projection: MXFP8 values [D, 2D]
    WeightId attention_norm, ffn_norm, final_norm;
    DsaWeights dsa;
    MoeWeights moe;
};

struct TextWeights {
    WeightId token_embedding;
    WeightId output_head;
    ReaderWeights readout; // readout_logit and final_norm
    std::vector<BlockWeights> blocks;
    std::optional<MtpWeights> mtp; // bound only when the load asks for it
};

} // namespace ninfer::models::nemochonk
