#include "models/qwen3_5/load/bindings.h"

namespace ninfer::models::qwen3_5::loading {

void bind_dflash2(Bindings& b, DraftWeights& weights, const DraftConfig& config,
                  const TextConfig& target) {
    const auto& extra = config.dflash2.value();
    const auto h      = target.hidden_size;
    if (extra.dspine) {
        const auto& d = *extra.dspine;
        DSpineWeights bridge;
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const auto p = "dflash2/bridge/" + std::to_string(i) + "/";
            bridge.read.push_back(b.direct(p + "read", {d.code_size, h}));
            bridge.write.push_back(b.direct(p + "write", {h, d.rank}));
        }
        bridge.gate             = b.direct("dflash2/bridge/gate", {d.rank, d.code_size});
        bridge.predecessor_gate = b.direct("dflash2/bridge/predecessor_gate", {d.rank, d.code_size});
        bridge.prev             = b.direct("dflash2/bridge/prev", {d.rank, d.code_size});
        bridge.gate_bias        = b.direct("dflash2/bridge/gate_bias", {d.rank});
        bridge.codebook         = b.direct("dflash2/bridge/codebook", {target.vocab_size, d.code_size});
        bridge.tg               = b.direct("dflash2/bridge/tg", {target.vocab_size, d.rank});
        bridge.tsv = b.direct("dflash2/bridge/tsv", {target.vocab_size, 2ULL * d.rank});
        weights.dspine = std::move(bridge);
        return;
    }
    const auto rows =
        artifact::checked_mul(2ULL * extra.conv_kernel_size, h / extra.conv_group_size,
                              "DFlash2 dynamic projection rows");
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        const auto p           = "dflash2/layers/" + std::to_string(i) + "/";
        const auto convolution = [&](const std::string& name) {
            return DynamicConvWeights{
                b.direct(p + name + "/base_kernel", {2, extra.conv_kernel_size, h}),
                b.parameter(p + name + "/kernel_projection", {rows, h}, {p + name + "_input"})};
        };
        weights.layers[i].attention_conv = convolution("attention_conv");
        weights.layers[i].mlp_conv       = convolution("mlp_conv");
    }
    weights.selector =
        SelectorWeights{b.parameter("dflash2/candidate_selector/hidden_projection",
                                    {extra.selector_rank, h}, {"dflash2/final_hidden"}),
                        b.direct("dflash2/candidate_selector/predecessor_codebook",
                                 {target.vocab_size, extra.selector_rank}),
                        b.direct("dflash2/candidate_selector/successor_codebook",
                                 {target.vocab_size, extra.selector_rank})};
}

} // namespace ninfer::models::qwen3_5::loading
