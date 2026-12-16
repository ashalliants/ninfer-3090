# Qwen3.8-Flash-Next (qwen4exp). Host only: the n-gram hash against its fixture, and the n-gram
# volume reader on a synthetic volume. GPU, real artifact (skips without
# NINFER_TEST_QWEN4EXP_ARTIFACT): the whole forward pass, teacher-forced scoring, block taps, the
# decode-path KLD gate (--kld-base, scored by ninfer-perplexity's evaluation code) and the bitwise
# identities of the shared expert on its side stream (--shared-expert-stream) and of the GDN's tiled
# head map (--gdn-head-map: prefill, a verification round with its fold, and decode logits).
ninfer_add_test(ninfer_qwen4_exp_ngram_hash_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_hash.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_loading)

# Host only, header only: the draft-length policies (the EMA rule the Program uses and Basalt's
# joint-acceptance rule with its adaptive threshold and the window --mtp-joint-acceptance verifies).
# Host only, header only: the expert record formats the loader accepts for an MTP drafter bank.
ninfer_add_test(ninfer_qwen4_exp_drafter_formats_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_drafter_formats.cpp"
  LIBRARIES ninfer_artifact)

ninfer_add_test(ninfer_qwen4_exp_draft_policy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draft_policy.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: the DFlash2 drafter's history checks (when its rings continue a call, when it can draft).
ninfer_add_test(ninfer_qwen4_exp_dflash2_history_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dflash2_history.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: the CPU miss service's error word (--cpu-verify-misses,
# --prefill-cpu-share): a code a thrown call left behind does not fail the next healthy call.
ninfer_add_test(ninfer_qwen4_exp_cpu_error_word_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_error_word.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: a constrained MTP verification's window (--mtp-constrained): the
# positions before the first dead-end grammar mask.
ninfer_add_test(ninfer_qwen4_exp_constrained_window_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_constrained_window.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: resident resume's bookkeeping (--no-resident-resume turns it off): when a
# lane's next binding resumes in place without a restore, and which parked states a binding forgets.
ninfer_add_test(ninfer_qwen4_exp_resident_lane_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resident_lane.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: keeping a conversation's endpoint checkpoint in a full Host tier (which
# capture groups a chat prompt's tail folds together, and which of its own points the endpoint displaces).
ninfer_add_test(ninfer_qwen4_exp_endpoint_room_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_endpoint_room.cpp"
  LIBRARIES ninfer_core)

# Host only, header only: a lone lane's lazily grown KV extent (issue #765): what a request takes at
# admission and how far it grows before each decode round or forced step.
# Host only, header only: a round's token log-probabilities split into its rows' entries (logprobs /
# top_logprobs): one column per plain row, a verification row's licensed columns from its own window.
ninfer_add_test(ninfer_qwen4_exp_logprobs_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_logprobs_rows.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_qwen4_exp_lazy_kv_extent_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lazy_kv_extent.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_qwen4_exp_ngram_volume_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_volume.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

ninfer_add_test(ninfer_qwen4_exp_forward_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_perplexity_evaluation ninfer_core)
set_tests_properties(ninfer_qwen4_exp_forward_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): verification reproduces one-column
# decode bit for bit and its commit leaves the decode's state; the drafter's fusion, MoE and head
# against FP64 oracles on its tapped inputs; the shared expert stream leaves the prompt's logits and
# the drafter's step bitwise unchanged.
ninfer_add_test(ninfer_qwen4_exp_mtp_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mtp_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_core)
set_tests_properties(ninfer_qwen4_exp_mtp_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Host only: a lane's three-axis RoPE positions (media prompts, later tokens at index + delta,
# pooled-block starts, call and MTP sub-chunk staging) and a call's visual columns.
ninfer_add_test(ninfer_qwen4_exp_rope_positions_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rope_positions.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

# GPU, real artifact with the vision tower (skips otherwise): the encode the Program runs (the tower
# streamed from the pinned block through a window) against an independent FP64 oracle on three
# images, with two negative controls the criterion must reject.
ninfer_add_test(ninfer_qwen4_exp_vision_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_real.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_ops ninfer_core)
set_tests_properties(ninfer_qwen4_exp_vision_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the vision tower (skips otherwise): images through the public Engine
# (placement of the image tokens and their M-RoPE positions, answers on the example images, MTP
# exactness with images in context); --kv-cycle and --bench modes.
ninfer_add_test(ninfer_qwen4_exp_vision_engine_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_engine_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_model_loading ninfer_core)
set_tests_properties(ninfer_qwen4_exp_vision_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

# Host only: the expert cache (LFRU against the replay tool's decisions, frames, the controller and
# the warm-start state file) and the startup memory plans (RAM ledger, VRAM sizing, control law).
ninfer_add_test(ninfer_qwen4_exp_expert_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_expert_cache.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

# Host only: partial RAM residency's bookkeeping (--partial-ram-residency): a layer's RAM slots, the
# swap plan's write-backs and admissions, and random evict/admit rounds in which every expert keeps a
# valid copy and no frame is reused under a write-back.
ninfer_add_test(ninfer_qwen4_exp_ram_slots_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ram_slots.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

ninfer_add_test(ninfer_qwen4_exp_memory_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_plan.cpp"
  LIBRARIES ninfer_model_loading ninfer_core)

# Host only: the Program's planned device terms computed from the options and the configuration
# and their startup checks (the shared expert's side-stream workspace against the Linear Op's own
# capacity; a constrained verification's grammar masks; the joint-acceptance draft probabilities).
ninfer_add_test(ninfer_qwen4_exp_program_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_plan.cpp"
  LIBRARIES ninfer_model_runtime ninfer_ops ninfer_core)

# Host only: the context cache's Host tier (slabs, checkpoints sharing KV pages, release quotes and
# sets, lineage recovery loss), the RAM ledger's sizing of it beside the experts, and the context
# store's checkpoint images (round trip, refusals, no-room and failing-tier misses).
ninfer_add_test(ninfer_qwen4_exp_context_cache_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_context_cache.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

# GPU, no artifact: the context cache's Host tier background writes, and its NVMe tier on a scratch
# file (RAM frames, write-through and eviction, direct captures, host I/O, a failing disk, no
# frames); --bench DIR [MiB] measures it.
ninfer_add_test(ninfer_qwen4_exp_nvme_tier_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvme_tier.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)
set_tests_properties(ninfer_qwen4_exp_nvme_tier_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu")

# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT): the M1 gates through the public
# Engine (placement invariance across cold, warm, warm-started and small expert caches; the RAM
# ledger's refusal; the elastic KV pool's grow/shrink cycle within the VRAM budget) and, with
# --bench, the decode measurements.
# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT): two lanes through the public
# Engine (--exact: every request's greedy ids against the same request on a one-lane Engine, with
# the context cache and a cancelled lane; --bench: requests in flight at once). Standalone: a script
# runs it by path with its own arguments.
ninfer_add_test(ninfer_qwen4_exp_lanes_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lanes_real.cpp"
  STANDALONE
  LIBRARIES ninfer_engine ninfer_artifact ninfer_core)
set_tests_properties(ninfer_qwen4_exp_lanes_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_qwen4_exp_engine_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  NEEDS_SOURCE_DIR
  LIBRARIES ninfer_engine ninfer_model_runtime ninfer_ops ninfer_core)
set_tests_properties(ninfer_qwen4_exp_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): resident_matches_restore, the engine test's --resident mode. A
# five-turn conversation (an unrelated prompt between turns 3 and 4) with resident resume (the
# default) and with --no-resident-resume: identical greedy ids and reused tokens every turn, turns 2
# and 3 resumed in place and turn 4 restored. The second runs it with MTP (its drafter cells resume too).
ninfer_add_test_variant(ninfer_qwen4_exp_resident_resume_test
  ninfer_qwen4_exp_engine_real_test --resident)
set_tests_properties(ninfer_qwen4_exp_resident_resume_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test_variant(ninfer_qwen4_exp_resident_resume_mtp_test
  ninfer_qwen4_exp_engine_real_test --resident --mtp 3)
set_tests_properties(ninfer_qwen4_exp_resident_resume_mtp_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): lazy_kv_growth, the engine test's --lazy-kv
# mode (issue #765). An uncapped request on a lone lane grows its KV part-way through decode (MTP
# verifications included) and matches the same request capped, token for token.
ninfer_add_test_variant(ninfer_qwen4_exp_lazy_kv_real_test
  ninfer_qwen4_exp_engine_real_test --lazy-kv --mtp 2)
set_tests_properties(ninfer_qwen4_exp_lazy_kv_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): endpoint_room_check, the engine test's --endpoint-room mode. A
# 40-turn chat through the frontend on a 512 MiB (the minimum) Host tier never skips its endpoint, and the tier fills.
ninfer_add_test_variant(ninfer_qwen4_exp_endpoint_room_real_test
  ninfer_qwen4_exp_engine_real_test --endpoint-room)
set_tests_properties(ninfer_qwen4_exp_endpoint_room_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): mtp_constrained_matches_plain, the
# engine test's --mtp-constrained mode. A greedy JSON-schema request under --spec mtp's default (MTP
# rounds, a grammar mask per verified position) gives the ids of --no-mtp-constrained's plain rounds.
ninfer_add_test_variant(ninfer_qwen4_exp_mtp_constrained_test
  ninfer_qwen4_exp_engine_real_test --mtp-constrained)
set_tests_properties(ninfer_qwen4_exp_mtp_constrained_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): logprobs_check, the engine test's --logprobs mode.
# Greedy requests with logprobs / top_logprobs under plain rounds, two plain lanes, MTP, MTP with n-gram copies and
# MTP batched over two lanes (--mtp-rows-verify), and DFlash2 with --dflash2 DIR: one entry per generated token, each
# the model's most likely token, alternatives best first, and the ids unchanged by asking.
ninfer_add_test_variant(ninfer_qwen4_exp_logprobs_real_test
  ninfer_qwen4_exp_engine_real_test --logprobs)
set_tests_properties(ninfer_qwen4_exp_logprobs_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): ngram_exact, the engine test's --ngram-exact mode.
# "Return this file" with --ngram-draft-tokens 15 beside MTP, from the prompt and from a numbered tool result
# (the Frontend's de-numbered source): greedy ids equal plain greedy, copies accepted, at most 7 a round.
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_copy_test
  ninfer_qwen4_exp_engine_real_test --ngram-exact)
set_tests_properties(ninfer_qwen4_exp_ngram_copy_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): partial_ram_residency_matches_full, the engine test's
# --partial-ram-exact mode. Greedy ids with --partial-ram-residency (RAM slots for the experts the
# VRAM cache does not hold, write-backs before a frame is reused) on a small expert cache equal those
# with every bank pinned, and at least one promotion copied a slot a write-back had filled.
ninfer_add_test_variant(ninfer_qwen4_exp_partial_ram_residency_test
  ninfer_qwen4_exp_engine_real_test --partial-ram-exact --expert-cache-mib 4096 --generate 256)
set_tests_properties(ninfer_qwen4_exp_partial_ram_residency_test PROPERTIES SKIP_RETURN_CODE 77)
# The same with MTP and --cpu-verify-misses on the partial Engine (the CPU reads RAM slots).
ninfer_add_test_variant(ninfer_qwen4_exp_partial_ram_residency_cpu_test
  ninfer_qwen4_exp_engine_real_test --partial-ram-exact --mtp 3 --cpu-verify-misses
          --expert-cache-mib 4096 --generate 256)
set_tests_properties(ninfer_qwen4_exp_partial_ram_residency_cpu_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): hot_embedding_matches_plain, the engine test's
# --hot-embedding-exact mode. Greedy ids with --hot-embedding-rows 8192 (the embedding's first rows in
# VRAM, the rest read from pinned RAM) equal those with the whole table in VRAM.
ninfer_add_test_variant(ninfer_qwen4_exp_hot_embedding_test
  ninfer_qwen4_exp_engine_real_test --hot-embedding-exact 8192)
set_tests_properties(ninfer_qwen4_exp_hot_embedding_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): gdn_head_map_matches_copies, the engine
# test's --gdn-head-map-exact mode. Greedy ids with --gdn-head-map (the GDN's 16 key heads read in
# place, MTP's replay records holding 16 key heads) equal those with the q/k copies, MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_gdn_head_map_test
  ninfer_qwen4_exp_engine_real_test --gdn-head-map-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_gdn_head_map_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): moe_precast_matches_plain, the engine
# test's --moe-precast-exact mode. Greedy ids with --moe-precast-input (each routed-expert call casts
# its input to A8 once) equal those of the per-block casts, prefill, decode and MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_moe_precast_test
  ninfer_qwen4_exp_engine_real_test --moe-precast-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_moe_precast_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): moe_gate_up_registers_matches_plain, the
# engine test's --moe-gate-up-registers-exact mode. Greedy ids with --moe-gate-up-registers (and the
# --moe-precast-input it needs) equal those of the staged gate/up kernel, MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_moe_gate_up_registers_test
  ninfer_qwen4_exp_engine_real_test --moe-gate-up-registers-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_moe_gate_up_registers_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): moe_fused_route_matches_plain, the engine
# test's --moe-fused-route-exact mode. Greedy ids with --moe-fused-route (decode-width calls route and
# dispatch in one launch) equal those of the two-launch route, MTP rounds included.
ninfer_add_test_variant(ninfer_qwen4_exp_moe_fused_route_test
  ninfer_qwen4_exp_engine_real_test --moe-fused-route-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_moe_fused_route_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): cpu_verify_misses_matches_plain, the
# engine test's --cpu-verify-misses-exact mode. Greedy ids with --cpu-verify-misses (each
# verification's misses partly computed on the CPU worker team) equal those of the GPU-only
# verification, and so do the MTP rounds, drafts and acceptances; the CPU must serve at least one
# expert. A 4 GiB expert cache (about 2,700 of the 24,576 experts) keeps verification misses common.
ninfer_add_test_variant(ninfer_qwen4_exp_cpu_verify_misses_test
  ninfer_qwen4_exp_engine_real_test --cpu-verify-misses-exact --mtp 3 --expert-cache-mib 4096)
set_tests_properties(ninfer_qwen4_exp_cpu_verify_misses_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): prefill_cpu_share_matches_plain, the engine test's
# --prefill-cpu-share-exact mode. Greedy ids with --prefill-cpu-share 0.6 equal those of the GPU-only
# prefill for a 300-token prompt (one static call: each layer hands 3 / 5 of its misses, the
# fewest-column ones of at most 8, to the CPU worker team beside the GPU's staging) and 1,024- and
# 2,048-token prompts (one streamed call each, whose stream leaves each layer's predicted-cold
# experts out for the share). The CPU must serve at least one expert and a stream must leave one
# out. A 4 GiB expert cache keeps prefill misses common.
ninfer_add_test_variant(ninfer_qwen4_exp_prefill_cpu_share_test
  ninfer_qwen4_exp_engine_real_test --prefill-cpu-share-exact --expert-cache-mib 4096
          --prompt-lengths 300,1024,2048)
set_tests_properties(ninfer_qwen4_exp_prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips otherwise): ngram_flag_wait_matches_split, the engine test's
# --ngram-flag-wait-exact mode. Greedy ids with --ngram-flag-wait (each decode round one graph whose
# wait kernel holds the PLE layer back until the host has read the round's n-gram rows and raised a
# mapped flag) equal those of the two graphs around the host's read. The first runs plain rounds
# only (at least one must run as one graph); the second (with the MTP drafter, skips without it) adds
# the verifications, compares their rounds, drafts and acceptances, and needs at least one
# verification run as one graph.
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_flag_wait_test
  ninfer_qwen4_exp_engine_real_test --ngram-flag-wait-exact)
set_tests_properties(ninfer_qwen4_exp_ngram_flag_wait_test PROPERTIES SKIP_RETURN_CODE 77)
ninfer_add_test_variant(ninfer_qwen4_exp_ngram_flag_wait_mtp_test
  ninfer_qwen4_exp_engine_real_test --ngram-flag-wait-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_ngram_flag_wait_mtp_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact with the MTP drafter (skips otherwise): gdn_async_commit_matches_serial, the
# engine test's --gdn-async-commit-exact mode. Greedy ids with --gdn-async-commit (a continuing
# verification commit folds its GDN columns on a side stream; the next round's front waits for it)
# equal those of the fold on the device stream, and so do the MTP rounds, drafts and acceptances; at
# least one fold must run on the side stream.
ninfer_add_test_variant(ninfer_qwen4_exp_gdn_async_commit_test
  ninfer_qwen4_exp_engine_real_test --gdn-async-commit-exact --mtp 3)
set_tests_properties(ninfer_qwen4_exp_gdn_async_commit_test PROPERTIES SKIP_RETURN_CODE 77)

# Host only: the refusal-steering control vector reader (--graft NAME=PATH on Qwen3.8-Flash-Next).
# GGUF files written in memory: a valid one, its normalisation and digest, and every refusal.
ninfer_add_test(ninfer_qwen4_exp_steering_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_steering.cpp"
  LIBRARIES ninfer_model_loading)

# Host only: the LoRA adapter loader (--lora NAME=DIR on the Qwen4Exp models) on a small geometry: the
# three layer targets and lm_head, the GDN out_proj's value-head reorder, the routed ablation, the
# digest, every refusal.
ninfer_add_test(ninfer_qwen4_exp_lora_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora.cpp"
  LIBRARIES ninfer_model_loading ninfer::json)

# GPU, no artifact: the lm_head LoRA site at Qwen4-35B-A3B's head shape (hidden 2048, vocabulary
# 248,320). Synthetic PEFT head adapters through the loader, the device table and the head call: each
# selected column's FP32 logits move by (alpha / r) * B (A h) against FP64, an unselected one keeps its
# bits; decode rows and verification rounds, eager and from a graph replayed with another selection.
ninfer_add_test(ninfer_qwen4_exp_lora_head_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_head.cpp"
  LIBRARIES ninfer_model_runtime ninfer_model_loading ninfer_core)

# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT and NINFER_TEST_STEERING_VECTOR, a
# GGUF control vector for the model): refusal steering (--graft NAME=PATH) through the Engine. The
# steered and unsteered ids differ; the two decode side by side in two lanes with each one's solo
# ids; and the context cache keeps them apart (a steered prompt is reused by steered requests only).
ninfer_add_test(ninfer_qwen4_exp_steering_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_steering_real.cpp"
  STANDALONE
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_qwen4_exp_steering_real_test PROPERTIES SKIP_RETURN_CODE 77)

# GPU, real artifact (skips without NINFER_TEST_QWEN4EXP_ARTIFACT and NINFER_TEST_FLASH_NEXT_LORA, a
# PEFT adapter directory for the model; Flash-Next or Qwen4-35B-A3B, layer or lm_head adapters):
# LoRA adapters (--lora NAME=DIR) through the Engine. A zero adapter is bitwise the base model; the
# real one changes the ids, per row and per cache identity, and on a long prompt (its default
# --max-context 16384 runs those checks). A head-only multilingual adapter needs --question in
# another language and --paragraphs 2 to show an effect.
ninfer_add_test(ninfer_qwen4_exp_lora_real_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_real.cpp"
  LIBRARIES ninfer_engine ninfer_core)
set_tests_properties(ninfer_qwen4_exp_lora_real_test PROPERTIES SKIP_RETURN_CODE 77)
