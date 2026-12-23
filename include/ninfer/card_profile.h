#pragma once

// Every host-side choice that differs between the graphics cards this fork is tuned on, one table per card.
//
// A build serves one card (CMAKE_CUDA_ARCHITECTURES), so the choice is made at compile time: read
// kCardProfile in a constant expression or an `if constexpr`. Prefer that to `#if defined(NINFER_SM70)` in host code: both
// branches are then compiled in every build, so a change made with only one card to hand cannot break
// the other card's code. `#if` stays right for device code whose instructions the other card lacks.
//
// Device code cannot read a struct's members here; the constants kernels share with their launchers keep
// their own names (kQsaColumnInvariantTokens, ...) and take their value from this table.
//
// A route table with one row per column band lives beside its Op's measurements instead
// (q4_q5_gdn_input_routes.h, q4_q5_attn_input_routes.h).

#include <cstdint>

namespace ninfer {

struct CardProfile {
    // --- Defaults a user can override -------------------------------------------------------------
    // EngineOptions::prefill_cublas and ::verify_a8 (types.h), NINFER_DRAFT_A8 (draft_a8.h) and
    // --spec dspark's draft count (speculative_options.h); the reasons are beside each.
    bool prefill_cublas;
    bool verify_a8;
    bool draft_a8;
    std::uint32_t dspark_draft_tokens;

    // --- Linear routes ----------------------------------------------------------------------------
    // The card has no BF16 or INT8 tensor cores, so mma.sync is emulated (ops/common/volta_compat.cuh)
    // and small calls take the streaming GEMV (ops/linear/common/stream_gemv.cuh) before the
    // measured tables' tensor-core schedules.
    bool stream_small_t;
    // Ternary calls of 2 to this many tokens take the SIMT route, and T = 1 the GEMV; 0: tensor cores.
    std::int32_t ternary_simt_tokens;
    // The width from which LinearPolicy::AllowPrefillCublasNarrow admits the cuBLAS prefill route; 0: no
    // narrower than the other policies (kCublasPrefillMinTokens).
    std::int32_t cublas_prefill_narrow_min_tokens;
    // GGML formats: the staged GEMV at 2..8 tokens, against Q4_K's INT8 tensor-core and cuBLAS routes.
    bool ggml_staged_gemv;
    bool ggml_q4k_tensor_cores;
    // Q8, NVFP4 and FP8 projections take cuBLAS at prefill widths instead of their own mma kernels.
    bool projection_prefill_cublas;
    // Small NVFP4 GDN calls run the projection, then the convolution, not the fused kernel.
    bool nvfp4_composes_small_t;
    // The Gated DeltaNet's chunked recurrence serves wide prefill calls; false: the sequential kernel.
    bool gdn_chunked_prefill;
    // Uniform packed attention (the vision encoder) takes the FP16 flash kernel, not the BF16 mma.sync one.
    bool packed_attention_fp16_flash;

    // --- Causal attention -------------------------------------------------------------------------
    // Prompt-width calls of one sequence take the FP16 flash kernel, not the mma.sync ones.
    bool causal_attention_fp16_flash;
    // INT8-family verify calls run as chunks of this many tokens; 0: the widths swept on the 3090.
    std::int32_t int8_verify_chunk_tokens;
    // Verify calls of the 16-head geometry over few keys may take the prompt kernel.
    bool h16_verify_prompt_attention;
    // INT8-G64 verify calls of the 24-head geometry take the FP16 tensor-core kernel (small_t_i8_hmma.cuh).
    bool int8_verify_fp16_tensor_cores;
    // The small-T kernels' keys per split are divided by this (small_t.cuh).
    std::int32_t small_t_split_divisor;
    // Several lanes' small-T split count fills the card's waves past 8198 keys.
    bool small_t_batch_fills_waves;
    // K8I4 decode of the [128,32,2] profile applies the output gate in its merge (gated_attention_decode).
    bool gated_attention_decode;
    // Rope of up to this many tokens gives each four heads of the [128,32,2] profile a block; 0: one block a token.
    std::int32_t rope_head_split_tokens;

    // --- QSA (Qwen3.8-Flash-Next, Qwen4-35B-A3B) --------------------------------------------------
    std::int32_t qsa_sliced_select_columns;    // widest call of the sliced block selection
    std::int32_t qsa_column_invariant_columns; // widest attention call that splits as one column does
    bool qsa_groups_fill_scratch;              // tiled selection: as many columns a group as the scratch holds

    // --- Offloaded experts (Qwen3.8-Flash-Next, Qwen4-35B-A3B) ------------------------------------
    std::int32_t cpu_split_columns;          // widest expert job handed to the CPU
    std::int32_t moe_route_dispatch_columns; // widest call routed and dispatched in one launch
    bool moe_fused_precast;                  // the dispatch kernel also casts the experts' input
    bool moe_keep_cpu_share;                 // the CPU keeps its configured share when every miss is streamed
    bool moe_lease_narrower_calls;           // a wide call that cannot be lent its workspace tries narrower ones
    bool q8_fused_swiglu_down;               // SwiGLU and the Q8_0 down projection in one kernel

    // --- Qwen3.8-Flash-Next and Qwen4-35B-A3B calls -----------------------------------------------
    bool volta_program_defaults;         // the switches program.cpp turns on for Volta (NINFER_* override each)
    std::uint32_t max_copy_drafts;       // n-gram copy drafts a round verifies
    std::int32_t wide_chunk_multiple;    // default wide prefill call, in 8,192-column units
    bool mtp_wide_chunks;                // the MTP drafter's prefill cells follow wide calls
    std::int32_t gdn_slice_columns;      // columns of one GDN launch in a wide call; 0: the whole call
    bool batched_drafts_share_width;     // more lanes verify fewer drafts each; false: a too-wide batch declines

    // --- Context cache ----------------------------------------------------------------------------
    bool price_extended_dialogue; // a capture also takes the demand of the dialogue it extends
};

// Tuned on the RTX 3090 (sm_86). Every target without a table of its own uses it.
inline constexpr CardProfile kAmpereProfile{
    .prefill_cublas                   = false,
    .verify_a8                        = false,
    .draft_a8                         = false,
    .dspark_draft_tokens              = 3,
    .stream_small_t                   = false,
    .ternary_simt_tokens              = 0,
    .cublas_prefill_narrow_min_tokens = 0,
    .ggml_staged_gemv                 = false,
    .ggml_q4k_tensor_cores            = true,
    .projection_prefill_cublas        = false,
    .nvfp4_composes_small_t           = false,
    .gdn_chunked_prefill              = true,
    .packed_attention_fp16_flash      = false,
    .causal_attention_fp16_flash      = false,
    .int8_verify_chunk_tokens         = 0,
    .h16_verify_prompt_attention      = true,
    .int8_verify_fp16_tensor_cores    = false,
    .small_t_split_divisor            = 1,
    .small_t_batch_fills_waves        = true,
    .gated_attention_decode           = false,
    .rope_head_split_tokens           = 0,
    .qsa_sliced_select_columns        = 8,
    .qsa_column_invariant_columns     = 8,
    .qsa_groups_fill_scratch          = false,
    .cpu_split_columns                = 64,
    .moe_route_dispatch_columns       = 8,
    .moe_fused_precast                = false,
    .moe_keep_cpu_share               = false,
    .moe_lease_narrower_calls         = false,
    .q8_fused_swiglu_down             = false,
    .volta_program_defaults           = false,
    .max_copy_drafts                  = 7,
    .wide_chunk_multiple              = 1,
    .mtp_wide_chunks                  = false,
    .gdn_slice_columns                = 0,
    .batched_drafts_share_width       = false,
    .price_extended_dialogue          = false,
};

// Tuned on the Tesla V100-PCIE-32GB (sm_70).
inline constexpr CardProfile kVoltaProfile{
    .prefill_cublas                   = true,
    .verify_a8                        = true,
    .draft_a8                         = true,
    .dspark_draft_tokens              = 7,
    .stream_small_t                   = true,
    .ternary_simt_tokens              = 8,
    .cublas_prefill_narrow_min_tokens = 65,
    .ggml_staged_gemv                 = true,
    .ggml_q4k_tensor_cores            = false,
    .projection_prefill_cublas        = true,
    .nvfp4_composes_small_t           = true,
    .gdn_chunked_prefill              = false,
    .packed_attention_fp16_flash      = true,
    .causal_attention_fp16_flash      = true,
    .int8_verify_chunk_tokens         = 2,
    .h16_verify_prompt_attention      = false,
    .int8_verify_fp16_tensor_cores    = true,
    .small_t_split_divisor            = 2,
    .small_t_batch_fills_waves        = false,
    .gated_attention_decode           = true,
    .rope_head_split_tokens           = 4,
    .qsa_sliced_select_columns        = 16,
    .qsa_column_invariant_columns     = 16,
    .qsa_groups_fill_scratch          = true,
    .cpu_split_columns                = 256,
    .moe_route_dispatch_columns       = 16,
    .moe_fused_precast                = true,
    .moe_keep_cpu_share               = true,
    .moe_lease_narrower_calls         = true,
    .q8_fused_swiglu_down             = true,
    .volta_program_defaults           = true,
    .max_copy_drafts                  = 15,
    .wide_chunk_multiple              = 2,
    .mtp_wide_chunks                  = true,
    .gdn_slice_columns                = 8192,
    .batched_drafts_share_width       = true,
    .price_extended_dialogue          = true,
};

#if defined(NINFER_SM70)
inline constexpr bool kVoltaBuild = true;
#else
inline constexpr bool kVoltaBuild = false;
#endif

// The card this build serves. An object, not a reference: MSVC folds its members out of ordinary conditions too.
inline constexpr CardProfile kCardProfile = kVoltaBuild ? kVoltaProfile : kAmpereProfile;

} // namespace ninfer
