set(ninfer_op_tests
  add_bias
  value_rotation
  gelu
  hadamard_transform
  hadamard_overlap
  silu_mul
  residual_add
  direction_project
  lora
  sigmoid_mul
  sigmoid_gated_add
  rmsnorm
  rmsnorm_pack_tail
  glimmer
  gated_rmsnorm
  l2norm
  gated_delta_net
  kimi_delta_attention
  causal_conv1d_silu
  layer_norm
  embedding
  argmax
  argmax_probability
  gdn_gating
  gdn_gating_proj
  rope
  vision_pos_embed
  sampling
  scalar
  cast
  numeric_tripwire
  prepare_ragged_prefix
  scatter
  scatter_bf16_batch
  target_logprobs
  top_logprobs
  position)
foreach(op IN LISTS ninfer_op_tests)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES ninfer_ops)
endforeach()
# sm_70: the sequential GDN recurrence, which the chunked tensor-core one replaces from 64 tokens.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_test_variant(ninfer_gated_delta_net_emulated_test ninfer_gated_delta_net_test)
  set_tests_properties(ninfer_gated_delta_net_emulated_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_TENSOR_CORES=0" SKIP_RETURN_CODE 77)
endif()

# Host-only: the exact GGML block decoder against ggml's own golden outputs. It is the oracle GGML
# Ops are qualified against, so it is checked here independently of any kernel.
ninfer_add_op_test(ninfer_ggml_blocks_decode_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_blocks_decode.cpp"
  LIBRARIES ninfer_core)

# Host-only: Inkling-2's FP64 op oracles (inkling2_reference.h) against the NumPy reference's golden vectors.
ninfer_add_op_test(ninfer_inkling2_reference_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/inkling2_reference_test.cpp"
  LIBRARIES ninfer::json)

# Host-only: NemoChonk's latent-MoE FP64 oracles (nemochonk_moe_ref.h) against the Python reference's golden
# vectors (tools/nemochonk/emit_moe_golden.py).
ninfer_add_op_test(ninfer_nemochonk_moe_reference_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/nemochonk_moe_reference_test.cpp"
  LIBRARIES ninfer::json)
# NemoChonk's router, MXFP4 experts, ReLU^2 and MXFP8 kernels (nemochonk_moe.h) against those oracles at the
# model's shapes (512 experts, top 10, L 768, I 4096), records in device and mapped pinned host memory.
ninfer_add_op_test(ninfer_nemochonk_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nemochonk_moe.cpp"
  LIBRARIES ninfer_ops)

# NemoChonk's coded dense matrices (nemochonk_linear.h) against the BF16 linears and head they replace, bit for bit.
ninfer_add_op_test(ninfer_nemochonk_linear_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nemochonk_linear.cpp"
  LIBRARIES ninfer_ops)

# Host-only: NemoChonk's DSA FP64 oracles and FP8 codec (nemochonk_dsa_ref.h) against the Python reference's golden
# vectors (tools/nemochonk/emit_dsa_golden.py).
ninfer_add_op_test(ninfer_nemochonk_dsa_reference_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/nemochonk_dsa_reference_test.cpp"
  LIBRARIES ninfer::json)
# NemoChonk's DSA store / lightning-indexer top-k / sparse MQA kernels (nemochonk_dsa.h) against those oracles.
ninfer_add_op_test(ninfer_nemochonk_dsa_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nemochonk_dsa.cpp"
  LIBRARIES ninfer_ops)
# Host-only: NemoChonk's wide-residual and GDP FP64 oracles (nemochonk_gdp_ref.h) against the Python reference's
# golden vectors (tools/nemochonk/emit_gdp_golden.py).
ninfer_add_op_test(ninfer_nemochonk_gdp_reference_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/nemochonk_gdp_reference_test.cpp"
  LIBRARIES ninfer::json)
# NemoChonk's wide-residual and GDP kernels (nemochonk_residual.h, nemochonk_gdp.h) against those oracles at the
# model's shapes: decode steps and a prefill chunk carrying the state, the gated norm, the residual read/write.
ninfer_add_op_test(ninfer_nemochonk_gdp_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nemochonk_gdp.cpp"
  LIBRARIES ninfer_ops)

# Host-only: the GGML linear registry against the dense tensors, heads and two-projection pairs of
# the Qwen3.8-Flash-Next GGUF packs (a table in the test mirrors their tensor allocations).
ninfer_add_op_test(ninfer_ggml_linear_registry_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_linear_registry.cpp"
  LIBRARIES ninfer_core)

# Host-only: every card's profile and column-route tables, whichever card the build serves.
ninfer_add_op_test(ninfer_card_profile_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_card_profile.cpp"
  LIBRARIES ninfer_core)

# Host-only: the GGML linears' affine Q4_K/Q5_K arithmetic (ggml_linear_emulation.h, both routes)
# against ggml's decode and an FP64 oracle at every registered Q4_K/Q5_K problem.
ninfer_add_op_test(ninfer_ggml_linear_affine_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_linear_affine.cpp"
  LIBRARIES ninfer_core)

# Host-only: the GGML linears' int8 tensor-core decode route (LinearPolicy::AllowA8GgmlDecodeMma,
# ggml_mma_emulation.h) against ggml's decode and an FP64 oracle at every registered problem, its
# tile order against the row order at T = 1..8, and the int32 range of its MMA sums.
ninfer_add_op_test(ninfer_ggml_mma_emulation_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_mma_emulation.cpp"
  LIBRARIES ninfer_core)

# Host-only: NINFER_NO_COOPERATIVE_KERNELS, the opt-out of cooperative (grid-sync) schedules for
# profiling under nsys on sm_70 (ops/common/cooperative_kernels.h).
ninfer_add_op_test(ninfer_cooperative_kernels_env_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cooperative_kernels_env.cpp"
  LIBRARIES ninfer_core)

# Host-only: the GatedDeltaNet head map in the FP64 oracle. The tiled map (value head h reads key
# head h % Hqk, Qwen3.8-Flash-Next) on 16 q/k heads equals, bit for bit, the blocked map on q/k
# tiled to one head per value head.
ninfer_add_op_test(ninfer_gdn_head_map_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_head_map.cpp"
  LIBRARIES ninfer_core)

# offloaded_sparse_moe over GGML expert records. The CPU test needs no GPU: the canonical A8 cast,
# the exact sub-block decode, the FP64 expert oracle, AVX2 = scalar and the worker team. The layer
# test runs routing, dispatch, every record placement, the CPU miss channel and the combine on the
# GPU against the CPU engine (bit for bit) and FP64; with NINFER_TEST_ARTIFACT it repeats the check
# on the real expert banks of a qwen4exp artifact.
ninfer_add_op_test(ninfer_offloaded_moe_cpu_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_cpu.cpp"
  LIBRARIES ninfer_ops)
# Host-only: offloaded_moe::plan_dispatch, the exact dispatch (counts, offsets, jobs ascending,
# entries ascending within each expert) that moe_route_dispatch's one-launch route writes for a
# decode-width call, and the oracle the layer test checks it against.
ninfer_add_op_test(ninfer_moe_dispatch_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_dispatch_plan.cpp"
  LIBRARIES ninfer_core)
# Host-only: offloaded_moe::select_cpu_jobs, the experts a call with a CPU channel hands the CPU
# miss service (the fewest-column misses first, the divisor's share left on the GPU), and the oracle
# the layer test checks the published request against; and the prefill share's cpu_share_take and
# select_prefill_cpu_jobs (cpu_share.h), the oracle of the wide test's prefill_cpu_share.
ninfer_add_op_test(ninfer_moe_cpu_selection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_cpu_selection.cpp"
  LIBRARIES ninfer_core)
# route_column's two forms (warp reductions on sm_80 and newer, the shuffle butterfly) bit for bit on ties, signed
# zeros, -inf and NaN, at 200, 256 and 512 experts and top-k 1 to 16.
ninfer_add_op_test(ninfer_moe_route_column_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_route_column.cu"
  LIBRARIES ninfer_core)
ninfer_add_op_test(ninfer_offloaded_moe_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_layer.cu"
  LIBRARIES ninfer_ops ninfer_artifact)
# moe_experts_narrow at DeepSeek-V4.1-Flash's [5120, 2304]: the eight K-quant record pairs against FP64 and
# bit for bit between placements, plus the refusals.
ninfer_add_op_test(ninfer_offloaded_moe_dsv4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_dsv4.cu"
  LIBRARIES ninfer_ops)
# The routed experts at Qwen4-35B-A3B's [256, 2048, 512] top-8 (moe_experts hands a 2048-wide call to the narrow
# route of that shape): every Qwen record format against FP64 and bit for bit between placements and entries,
# routing and the combine at k = 8, plus the refusals.
ninfer_add_op_test(ninfer_offloaded_moe_qwen4_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_qwen4.cu"
  LIBRARIES ninfer_ops)
# The wide expert route (experts with more than 8 columns in a call): bit for bit against the CPU
# engine at T in {9, 64, 65, 2048, 4096} in every placement, FP64 on a sample of entries, and with
# NINFER_TEST_ARTIFACT the real expert banks.
ninfer_add_op_test(ninfer_offloaded_moe_wide_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_offloaded_moe_wide.cu"
  LIBRARIES ninfer_ops ninfer_artifact)

# The sampler's sorted-run merges (sampling_device.cuh) against std::sort on adversarial runs.
ninfer_add_op_test(ninfer_sampling_merge_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sampling_merge.cu"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_topk_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_topk.cu"
  LIBRARIES ninfer_ops)
# The draft head's context rows (--draft-context-rows): selected head rows by id against the FP64
# oracle in every head format, and their argmax and top-sixteen merges against dense references.
ninfer_add_op_test(ninfer_linear_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_rows.cpp"
  LIBRARIES ninfer_ops)

# Qwen3.8-Flash-Next (qwen4exp) Ops ported from Infernix: hyper-connection mixers, the PLE
# injection (with its IQ4_NL row decode), FP32 projections (BF16 router, IQ4_XS head) and row
# splits / column gathers.
ninfer_add_op_test(ninfer_hyper_connection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hyper_connection.cpp"
  LIBRARIES ninfer_linear_test_support)
# sm_70: BF16 mix calls of more than 16 columns take the FP16 tensor-core mixer (hyper_connection_mix_sm70.cu).
# The same cases with every tensor-core route off, and with only that mixer off (NINFER_SM70_HC_MIX=0: the composed
# route on the tensor cores). Separate processes: both switches are read once.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_test_variant(ninfer_hyper_connection_emulated_test ninfer_hyper_connection_test)
  set_tests_properties(ninfer_hyper_connection_emulated_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_TENSOR_CORES=0" SKIP_RETURN_CODE 77)
  ninfer_add_test_variant(ninfer_hyper_connection_tensor_cores_composed_test ninfer_hyper_connection_test)
  set_tests_properties(ninfer_hyper_connection_tensor_cores_composed_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_HC_MIX=0" SKIP_RETURN_CODE 77)
endif()
# DeepSeek-V4's hyper-connections (Sinkhorn-mixed streams) against FP64 oracles of the formulas.
ninfer_add_op_test(ninfer_hc_sinkhorn_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hc_sinkhorn.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's router (sqrt-softplus scores, biased selection, unbiased weights) against an FP64 oracle.
ninfer_add_op_test(ninfer_moe_route_sqrt_softplus_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_route_sqrt_softplus.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's attention (one shared KV head, per-query row lists, a sink in the denominator) against an FP64 oracle.
ninfer_add_op_test(ninfer_gathered_sink_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gathered_sink_attention.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's rotary embedding (adjacent pairs, tail of the head, table frequencies, inverse) against an FP64 oracle.
ninfer_add_op_test(ninfer_rope_pairs_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rope_pairs.cpp"
  LIBRARIES ninfer_ops)
# The pooling step of DeepSeek-V4's KV compressor (channelwise softmax over groups of tokens) against an FP64 oracle.
ninfer_add_op_test(ninfer_softmax_pool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_softmax_pool.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's indexer: relu-weighted head scores and the exact top-k of the reachable positions, against FP64 / exact oracles.
ninfer_add_op_test(ninfer_position_selection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_position_selection.cpp"
  LIBRARIES ninfer_ops)
# DeepSeek-V4's MoE mixing (clamped SwiGLU, weighted slot sum) against FP64 oracles.
ninfer_add_op_test(ninfer_moe_mix_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_moe_mix.cpp"
  LIBRARIES ninfer_ops)
# The MoE half of one real DeepSeek-V4.1-Flash block through the Ops against the NumPy oracle (needs NINFER_DSV4_FFN_FIXTURE).
ninfer_add_op_test(ninfer_dsv4_ffn_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dsv4_ffn_layer.cpp"
  LIBRARIES ninfer_ops)
# One real DeepSeek-V4.1-Flash attention layer through the Ops against the NumPy oracle (needs NINFER_DSV4_LAYER_FIXTURE).
ninfer_add_op_test(ninfer_dsv4_attention_layer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dsv4_attention_layer.cpp"
  LIBRARIES ninfer_ops)
# Host-only: the int8 hyper-connection codec (--hc-int8): the group rule the quantize kernel runs,
# against exact FP64 checks and an independent re-implementation of Basalt's rule.
ninfer_add_op_test(ninfer_hc_int8_codec_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hc_int8_codec.cpp"
  LIBRARIES ninfer_core)
# Host-only: relaxed drafting's acceptance rule and eligibility (--relaxed-drafting), the rule the
# speculative acceptance kernels run and the host checks the Programs make.
ninfer_add_op_test(ninfer_relaxed_accept_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_relaxed_accept.cpp"
  LIBRARIES ninfer_core)

# DeepSeek-V4's Engram gate and the write of the n-gram value into the hyper-connection streams, against an FP64 oracle.
ninfer_add_op_test(ninfer_engram_gate_inject_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_gate_inject.cpp"
  LIBRARIES ninfer_ops)

foreach(op IN ITEMS ple projection_fp32 projection_q8 requantize rows)
  ninfer_add_op_test(ninfer_${op}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${op}.cpp"
    LIBRARIES ninfer_ops)
endforeach()
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_test_variant(ninfer_projection_fp32_emulated_test ninfer_projection_fp32_test)
  set_tests_properties(ninfer_projection_fp32_emulated_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_TENSOR_CORES=0" SKIP_RETURN_CODE 77)
endif()

# Query-sparse attention: index query, pooled keys, block selection and attention, each against its
# FP64 or exact oracle. `--small` runs the quick subset used under compute-sanitizer.
ninfer_add_op_test(ninfer_qsa_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_qsa.cpp"
  LIBRARIES ninfer_ops)
# sm_70: attention calls of 16 Q heads over 2 KV heads take the HMMA kernels (attention_wide_hmma.cu; its
# prefill-width instance from 256 queries: the three "prefill" cases). This variant is the only run that reaches the
# plain wide kernel there.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_test_variant(ninfer_qsa_emulated_test ninfer_qsa_test)
  set_tests_properties(ninfer_qsa_emulated_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_TENSOR_CORES=0" SKIP_RETURN_CODE 77)
endif()

# Per-key softmax mass summed over query rows and heads (lossy-prefill scout) against FP64.
ninfer_add_op_test(ninfer_attention_key_mass_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attention_key_mass.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_candidate_selector_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_candidate_selector.cpp"
  LIBRARIES ninfer_ops)

# DFlash2 tree verification: tree selection, linearize, column/KV compaction, tree-masked attention.
ninfer_add_op_test(ninfer_draft_tree_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_tree.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_softmax_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/main.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal_cache.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/plain_and_packed.cpp"
          "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/context.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_test_variant(ninfer_softmax_attention_nvfp4_test
  ninfer_softmax_attention_test --nvfp4-only)
# Causal grouped-query attention for the [D=128, Hq=48, Hkv=8] profile (Nanbeige). Self-contained
# suite: builds a BF16 paged cache on the device and checks the append and cached paths against the
# FP64 oracle. Kept separate so the D256 suite's kHeadDim stays untouched.
ninfer_add_op_test(ninfer_causal_gqa_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/causal_gqa.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_test_variant(ninfer_softmax_attention_k8v4_test
  ninfer_softmax_attention_test --k8v4-only)

# Upstream's DFlash2 verification sweep. ~460 s: six storage families (five upstream, plus this
# fork's rk8v4) over every narrow width, batch and base offset, so it gets a timeout well clear of
# the default 1500 s only if the machine is slow -- left at the default here because it finishes in
# under a third of it.
ninfer_add_test_variant(ninfer_softmax_attention_dflash2_test
  ninfer_softmax_attention_test --dflash2-only)
# The cap and forced split count are cached on first use. Run each setting in a fresh process.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70" AND NOT NINFER_HOST_ONLY)
  foreach(mode IN ITEMS normal disabled forced max_override)
    ninfer_add_test_variant(ninfer_sm70_wave_cap_${mode}_test
      ninfer_softmax_attention_test --sm70-wave-cap-only)
  endforeach()
  set_tests_properties(ninfer_sm70_wave_cap_normal_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_VERIFY_ATTN_HMMA=1;NINFER_SM70_ATTN_WAVE_CAP=1;NINFER_SM70_HMMA_SPLITS=0")
  set_tests_properties(ninfer_sm70_wave_cap_disabled_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_VERIFY_ATTN_HMMA=1;NINFER_SM70_ATTN_WAVE_CAP=0;NINFER_SM70_HMMA_SPLITS=0")
  set_tests_properties(ninfer_sm70_wave_cap_max_override_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_VERIFY_ATTN_HMMA=1;NINFER_SM70_ATTN_WAVE_CAP=1;NINFER_SM70_HMMA_SPLITS=64")
  set_tests_properties(ninfer_sm70_wave_cap_forced_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_VERIFY_ATTN_HMMA=1;NINFER_SM70_ATTN_WAVE_CAP=0;NINFER_SM70_HMMA_SPLITS=13")
endif()

# INT8-family (INT8-G64, rk8v4, rk4v4) FA2 prompt route: full prefill chunks, short launches and
# key splits over 4K-40K histories against the FP64 oracle at sampled query rows. ~530 s with the
# oracle on 12 threads (546 cases; 45-60 min single-threaded). TIMEOUT leaves room for a busy host.
ninfer_add_test_variant(ninfer_softmax_attention_int8_prompt_test
  ninfer_softmax_attention_test --int8-prompt-only)
set_tests_properties(ninfer_softmax_attention_int8_prompt_test PROPERTIES TIMEOUT 1500)

set_tests_properties(
  ninfer_softmax_attention_nvfp4_test
  ninfer_softmax_attention_k8v4_test
  ninfer_softmax_attention_dflash2_test
  ninfer_softmax_attention_int8_prompt_test
  PROPERTIES SKIP_RETURN_CODE 77)

# causal_softmax_attention's [128,32,2] profile (Muse Glimmer 1.5): BF16 cache, caller scale,
# global and sliding-window layers, against the FP64 oracle. GPU (default class).
ninfer_add_op_test(ninfer_softmax_attention_glimmer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/softmax_attention/glimmer_causal.cpp"
  LIBRARIES ninfer_ops)
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  # k8i4 on the opt-in FP16 tensor-core prompt route. The variable is read once per process.
  ninfer_add_test_variant(ninfer_softmax_attention_glimmer_flash_test
    ninfer_softmax_attention_glimmer_test --k8i4-flash)
  set_tests_properties(ninfer_softmax_attention_glimmer_flash_test PROPERTIES
    ENVIRONMENT "NINFER_SM70_FLASH_D128=1" SKIP_RETURN_CODE 77)
endif()

ninfer_add_op_test(ninfer_sliding_window_attention_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sliding_window_attention.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_kv_cache_append_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_cache_append.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_kv_plane_types_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_plane_types.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_rmsnorm_rope_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rmsnorm_rope.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_context_kv_materialize_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_kv_materialize.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_test_variant(ninfer_kv_cache_append_nvfp4_test
  ninfer_kv_cache_append_test --nvfp4-only)

ninfer_add_test_variant(ninfer_kv_cache_append_k8v4_test
  ninfer_kv_cache_append_test --k8v4-only)

set_tests_properties(
  ninfer_kv_cache_append_nvfp4_test
  ninfer_kv_cache_append_k8v4_test
  PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_op_test(ninfer_prepare_masked_block_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prepare_masked_block.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_sparse_moe_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_moe.cpp"
  LIBRARIES ninfer_ops)

# The routing sort on its own, exhaustively. The Op test above covers SparseMoe end to end and
# would not localise a network that mis-sorts a minority of score permutations; this one runs the
# device function over all 8! orderings and all 3^8 tie patterns.
ninfer_add_op_test(ninfer_sparse_moe_route_network_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_sparse_moe_route_network.cu"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_mtp_pack_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_pack.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_mtp_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_speculative_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_speculative_round.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_attn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_proj.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj.cpp"
  LIBRARIES ninfer_ops)

# attn_input_proj's and linear_swiglu's GGML block parents (Muse Glimmer 1.5's Q4_K), against the parent
# GGML Linear they are defined by, at decode, verify and prefill widths; and their closed admission.
ninfer_add_op_test(ninfer_ggml_fused_parents_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ggml_fused_parents.cpp"
  LIBRARIES ninfer_ops)

# The lossy scout's int4 routes of the split attention and GDN input projections (ScoutA4Int), bit
# for bit against AllowA8Int (Q5 parts) and q4_a4_linear (Q4 parts).
ninfer_add_op_test(ninfer_scout_a4_input_proj_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_scout_a4_input_proj.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_small_t_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_small_t.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_attn_input_small_t_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_input_small_t.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_dynamic_grouped_conv_prepare_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dynamic_grouped_conv_prepare.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_linear_dynamic_grouped_conv_add_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_dynamic_grouped_conv_add.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_conv_snapshot_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_snapshot.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_input_proj_conv_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_input_proj_conv_record.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gated_delta_net_replay_record_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gated_delta_net_replay_record.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_replay_fold_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_replay_fold.cpp"
  LIBRARIES ninfer_ops)

ninfer_add_op_test(ninfer_gdn_state_fp16_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_state_fp16.cpp"
  LIBRARIES ninfer_ops)

# Width 1 above covers the recurrent (T < 16) launcher only; this width-16 case is the smallest
# call that dispatches into the chunked staging/narrowing path added alongside FP16 state support.
ninfer_add_op_test(ninfer_gdn_state_fp16_chunked_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gdn_state_fp16.cpp"
  LIBRARIES ninfer_ops
  TEST_ARGS 16)

ninfer_add_op_test(ninfer_vocabulary_transcode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vocabulary_transcode.cpp"
  LIBRARIES ninfer_ops ninfer_artifact)

# Pure host resolution -- no device work, so it runs on a machine with no GPU at all.
ninfer_add_op_test(ninfer_route_coverage_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_route_coverage.cpp"
  LIBRARIES ninfer_ops)

# Volta (sm_70) emulation of cp.async / ldmatrix / mma.sync / __reduce_*_sync, against naive
# references. It only exists for a sm_70 build; on every other target the emulation is compiled out.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  ninfer_add_op_test(ninfer_volta_emulation_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_volta_emulation.cu"
    LIBRARIES ninfer_ops)
  # The route decisions that keep decode off the emulated mma, and the FA2 plan's shared-memory fit.
  ninfer_add_op_test(ninfer_volta_routes_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_volta_routes.cpp"
    LIBRARIES ninfer_ops)
endif()

include("${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_add/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_pair/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_swiglu/tests.cmake")
# DeepSeek-V4's attention row bookkeeping (reachable compressed rows, per-query row lists, candidate blocks) against exact host formulas.
ninfer_add_op_test(ninfer_attention_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attention_rows.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's FP32 Ops (fp32_rows, depth_attention, short_conv, relative_bias_attention, moe_situ) against the
# FP64 oracles of inkling2_reference.h at the model's shapes; stateful Ops over several calls.
ninfer_add_op_test(ninfer_inkling2_fp32_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_inkling2_fp32_ops.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2's paged global KV (KvPages): every append and attention route over a shuffled page table against the same
# call over a ring holding the same values, bit for bit.
ninfer_add_op_test(ninfer_inkling2_kv_pages_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_inkling2_kv_pages.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's DSpark drafter FP32 Ops (dspark_fp32.h) against FP64 oracles at the drafter's shapes.
ninfer_add_op_test(ninfer_dspark_fp32_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dspark_fp32_ops.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's vision tower FP32 Ops (vit_fp32.h) against FP64 oracles at the tower's shapes.
ninfer_add_op_test(ninfer_vit_fp32_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vit_fp32_ops.cpp"
  LIBRARIES ninfer_ops)
# Inkling-2-Mini's adapter Ops (inkling2_adapters.h: the LoRA update and the direction ablation) against FP64.
ninfer_add_op_test(ninfer_inkling2_adapters_ops_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_inkling2_adapters_ops.cpp"
  LIBRARIES ninfer_ops)

# sm_70: DFlash2's drafter Ops on the int8-activation route (ops/linear/common/draft_a8.h), each
# suite inside a ScopedDraftA8 at the stream_a8 allowance (tests/ops/op_tester.h).
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  foreach(suite linear_topk linear_dynamic_grouped_conv_add linear_swiglu_q8_a16)
    ninfer_add_test_variant(ninfer_${suite}_draft_a8_test ninfer_${suite}_test)
    set_tests_properties(ninfer_${suite}_draft_a8_test PROPERTIES
      ENVIRONMENT "NINFER_TEST_DRAFT_A8=1" SKIP_RETURN_CODE 77)
  endforeach()
  ninfer_add_test_variant(ninfer_attn_input_proj_draft_a8_test
    ninfer_attn_input_proj_test --dflash2-only)
  set_tests_properties(ninfer_attn_input_proj_draft_a8_test PROPERTIES
    ENVIRONMENT "NINFER_TEST_DRAFT_A8=1" SKIP_RETURN_CODE 77)
endif()

# sm_70: the int8-activation streaming GEMV forced on for the NVFP4 projections' decode widths
# (Nvfp4StreamFormat), and every other format these suites run, at the stream_a8 allowance.
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "70")
  foreach(test ninfer_attn_input_proj_test ninfer_gdn_input_proj_test
               ninfer_gdn_input_proj_conv_snapshot_test ninfer_gdn_input_proj_conv_record_test)
    ninfer_add_test_variant(${test}_stream_a8 ${test})
    set_tests_properties(${test}_stream_a8 PROPERTIES
      ENVIRONMENT "NINFER_STREAM_DP4A=1" SKIP_RETURN_CODE 77)
  endforeach()
endif()
