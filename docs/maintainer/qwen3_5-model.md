# Qwen3.5 model reference

This reference describes the Qwen3.5 Dense and MoE mathematics implemented by NInfer, including
Text, MTP, Vision and their state semantics. The Qwen3.6 and Qwen3.8 releases used by the official
artifacts are instances of these architectures. Their release names do not choose another graph.

[Engine architecture](engine-architecture.md) defines ownership and execution;
[artifact container](artifact-container.md) defines stored objects and bindings;
[weight conversion](../weight-conversion.md) explains source mapping and recipes.

## Architecture and configuration

The architecture registry recognizes these Text config pairs:

| `architectures[0]` | `model_type` | Feed-forward block |
|---|---|---|
| `Qwen3_5ForCausalLM` | `qwen3_5_text` | Dense SwiGLU |
| `Qwen3_5MoeForCausalLM` | `qwen3_5_moe_text` | Routed SwiGLU experts and a gated shared expert |

Code fixes the pre-norm residual order, gated GQA, zero-centered Text norms, GDN recurrence,
interleaved partial MRoPE, FFN mathematics and component relationships. Config supplies instance
dimensions and layer choices. It does not describe a graph of arbitrary operators.

[`config.cpp`](../../src/models/qwen3_5/config.cpp) defines the exact fields and validation.
Their responsibilities are:

| Config facts | Meaning |
|---|---|
| `hidden_size`, `vocab_size`, `num_hidden_layers`, `max_position_embeddings` | Mathematical extents |
| `layer_types` | One `full_attention` or `linear_attention` entry per Text block |
| `tie_word_embeddings`, `rms_norm_eps` | Training relationship and normalization constant |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | GQA dimensions; also used by MTP |
| `rope_parameters` | Theta, partial rotary factor and three interleaved MRoPE sections |
| `linear_num_*_heads`, `linear_*_head_dim`, `linear_conv_kernel_dim` | GDN heads, state dimensions and convolution width |
| `intermediate_size` | Dense FFN width |
| `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size` | MoE dimensions |

Projection widths, compact attention/GDN layer indices, rotary dimensions and parameter shapes are
derived. The converter expands source shorthand such as a full-attention interval into the explicit
`layer_types` array. Source dtype, quantization metadata, checkpoint name and training-only fields
do not become mathematical config.

Text is required. Optional components target `text` and supply their private data:

- Vision supplies tower dimensions and patch/merge geometry. Its output width comes from Text.
- MTP identifies `Qwen3_5MTP` or `Qwen3_5MoeMTP`. The single-layer predictor inherits Text's
  attention, RoPE and FFN geometry and shares its embedding/output semantics.
- DFlash/DFlash2 supply private draft dimensions, attention pattern, conditioning taps and their
  algorithm parameters. See [DFlash](dflash.md).

Only selected components are semantically bound and materialized. A model's weights and config
remain immutable after loading; request capacity, concurrency, KV codecs and graph profiles are
runtime choices.

### Current official geometries

These are useful workload points, rather than a second config registry:

| Quantity | 27B Dense | 35B-A3B MoE |
|---|---:|---:|
| Hidden width H | 5120 | 2048 |
| Text layers | 64 | 40 |
| Full attention / GDN layers | 16 / 48 | 10 / 30 |
| Q heads / KV heads / head dimension | 24 / 4 / 256 | 16 / 2 / 256 |
| GDN key heads / value heads | 16 / 48 | 16 / 32 |
| GDN key/value head dimension | 128 / 128 | 128 / 128 |
| GDN convolution width | 4 | 4 |
| Dense intermediate width | 17408 | — |
| Routed experts / selected per token | — | 256 / 8 |
| Routed / shared intermediate width | — | 512 / 512 |
| Embedding/output matrix rows | 248320 | 248320 |
| Position capacity | 262144 | 262144 |

Both use `rms_norm_eps=1e-6`, `rope_theta=1e7`, `partial_rotary_factor=0.25` and
`mrope_section=[11,11,10]`. Their full-attention layers occur at indices `3,7,...`; that pattern is
stored in config. Both have untied embedding and output matrices. Qwen3.6-27B and Qwen3.8-27B share
this Dense geometry, while training results, representations and frontend semantics can differ.

Config parsing accepts structural variation. Actual execution remains bounded by implemented
Ops: the current fused input projections have explicit Dense/MoE shapes, GDN uses the implemented
128-dimensional recurrence, and the native sparse-MoE path uses 256 experts with top-8 routing.
The current multimodal RoPE entry requires the implemented interleaved axis mapping. These checks
belong to the relevant consumers; parsing a config is not a promise to execute every size.

## Logical parameters and physical bindings

[`load/`](../../src/models/qwen3_5/load/) expands the selected config into parameter names, shapes
and mathematical input Uses. The converter's
[`qwen3_5.py`](../../tools/convert/qwen3_5.py) maps source tensors into the same roles.

The main namespaces are `text/`, `vision/`, `mtp/`, `dflash/`, `dflash2/` and the optional
`proposal/`. Text block `i` contains `text/layers/i/attention/...` or `.../gdn/...`, plus its Dense
`mlp/...` or `moe/...` parameters. A projection such as `attention/query` has logical shape
`[num_attention_heads * head_dim, H]` and a Use at `text/layers/i/mixer_input`.

Bindings describe the logical values in physical parents. They can use complete objects,
consecutive regions or several ordered parts. The source `q_proj` stores each head's Q rows next
to that head's gate rows; source mapping extracts those rows into separate logical projections.
A simple split at the middle of the source matrix would change the model.

The Dense groupwise attention recipe packs Q/K into Q4 and gate/V into Q5. A supported FP8 or NVFP4
recipe can pack their union into one parent. The same four logical roles then become either the
two-weight or one-weight native fused call. Dense gate/up and MoE expert banks follow their finite
packing and execution rules. [Storage layouts](storage-layouts.md#11-logical-views-and-native-operands)
describes the difference between logical views and native operand restrictions.

`tie_word_embeddings` records a training relationship; bindings choose whether physical data is
shared. MTP and draft components reference Text's embedding/head rather than introduce private
copies by default. Shared weights keep independent Uses and activation permissions. The stored
NVFP4 weight divisor belongs to its parent; an activation divisor belongs to a mathematical input.

`--hot-embedding-rows N` (`LoadOptions::hot_embedding_rows`, off by default) binds the token
embedding `Residency::Pinned`: the whole table lives in the mapped page-locked Host block and
`materialize_model` copies rows `[0, N)` of its code and scale planes into one device payload
(`Model::hot_embedding`). Every gather of Text, MTP and the DFlash drafters goes through
`execution::embed_tokens`, which then calls `ops::embedding_split`: ids below N read the device copy,
the rest are read over PCIe through the table's mapped device pointer, with the same values bit for
bit. Load refuses it for a table that is not one whole Q4_G64_FP16 RowSplit object (so a rotated T2
table too), with `--embedding-q4/q6`, and with more than one device. With overlay Vision the pinned
table is not registered in the evictable tail, so the tail is the output head, the proposal head
and the MTP or drafter weights. The device copy is outside the weight arenas and stays resident
across a Model suspend. KV capacity needs no extra planning: `--kv-capacity auto` and
`--fit-context` are sized from the device memory free after the weights load, which already
excludes the table.

On Linux the pinned Host block, the eviction pool's window mirror and the overlay Vision result slots
are `RegisteredHostBuffer`s, whose device address differs from the Host address. The mirror, the slots
and the Vision tower are only copied; a kernel that reads the block must use `mapped_device_pointer`,
as the embedding gather does. Glimmer's gather reads its BF16 table at the Host address, so a Glimmer
block stays `cudaHostAlloc` memory (`MaterializeOptions::registered_pinned_block`).

## Text block mathematics

In the formulas below, activations are written with feature dimensions first and token columns
last. H is hidden width, D is an attention head dimension, and T is the current token extent.
The two Text norm forms are:

```text
offset_rmsnorm(x,w) = (1 + w) * x / sqrt(mean(x^2) + eps)
plain_rmsnorm(x,w)  =       w  * x / sqrt(mean(x^2) + eps)
```

Text/MTP input, post-attention, final, stem and Q/K norms use the offset form. GDN's internal
output norm uses the plain form. Vision uses LayerNorm with weight and bias.

Every Text block follows:

```text
h = offset_rmsnorm(x, input_norm)
x = x + mixer(h)
h = offset_rmsnorm(x, post_attention_norm)
x = x + ffn(h)
```

The mixer is gated GQA or GDN according to `layer_types`. Dense FFN is
`down(SiLU(gate(h)) * up(h))`; MoE is defined below. Text/MTP projections and GDN convolution are
bias-free. Fusion may combine projection, activation, normalization and residual work while
preserving the declared mathematical and observable precision boundaries.

### Gated full attention

```text
q    = query(h)
gate = gate_projection(h)
k    = key(h)
v    = value(h)

q = offset_rmsnorm(q, query_norm)
k = offset_rmsnorm(k, key_norm)
q, k = partial_interleaved_mrope(q, k)
a = causal_gqa(q, k, v, scale=1/sqrt(D))
y = output(a * sigmoid(gate))
```

Q and gate have one D-dimensional vector per query head. K and V have one per KV head, with each
KV head serving a consecutive group of query heads. The gate is neither normalized nor rotated.
The logical cached values are normalized/rotated K and projected V. Prefill appends a chunk and
uses causal attention; decode appends one column and attends over the visible prefix.

Paging and KV quantization are storage choices. Their contracts are
[`kv_cache_append.h`](../../include/ninfer/ops/kv_cache_append.h),
[`softmax_attention.h`](../../include/ninfer/ops/softmax_attention.h) and
[paged KV cache](paged-kv-cache.md).

### Gated DeltaNet

Normalized input produces Q, K, V, output gate Z and per-value-head A/B projections. Only Q/K/V
pass through depthwise causal convolution and SiLU. The convolution retains the preceding
`linear_conv_kernel_dim - 1` projected columns. GDN has no RoPE or position-ID input.

For value head j, use Q/K head `j // (value_heads / key_heads)`. Let the recurrent state be
`S[Dv,Dk]`. One token performs:

```text
g     = -exp(A_log) * softplus(a + dt_bias)
alpha = exp(g)
beta  = sigmoid(b)
k     = k / sqrt(sum(k^2) + 1e-6)
q     = q / sqrt(sum(q^2) + 1e-6)
Sbar  = alpha * S
u     = beta * (v - Sbar @ k)
S     = Sbar + u outer k
o     = (S @ q) * (1/sqrt(Dk))
y     = out_projection(plain_rmsnorm(o, gdn_norm) * SiLU(z))
```

The delta error uses the already-decayed state. GDN controls and recurrent state are FP32. The Op
receives raw BF16 q/k; normalization precision and the chunked/recurrent implementation are private
to its qualified route. Large prefill can use parallel state passing, while decode uses recurrence.

Ordinary decode updates the lane's current state. Speculative verification leaves persistent state
unchanged and writes convolution and recurrent records. After output resolution, one Fold applies
the committed prefix of that recorded physical block. The projection/convolution/record fusion
remains in the model's finite execution choices. [ReplaySSM](replayssm-gdn.md) defines the record
and commit semantics, including their numerical boundary.

### Sparse MoE

For token h, with E routed experts and K selected experts:

```text
router_probs = softmax(W_router h)
(values, ids) = topk(router_probs, K)
routing_weight = values / sum(values)

y_e = W_down[e](SiLU(W_gate[e] h) * (W_up[e] h))
y_routed = sum(routing_weight[e] * y_e for e in ids)
shared = W_shared_down(SiLU(W_shared_gate h) * (W_shared_up h))
y = y_routed + sigmoid(W_shared_score h) * shared
```

The shared expert always executes and is outside top-k. Logical expert id e identifies router row e
and the corresponding expert matrices. Physical bank ordering and fused dispatch preserve that
relationship. Router loss coefficients and training-only outputs add no inference term.

## Hadamard-rotated checkpoints

Some checkpoints, such as the ternary Bonsai releases, store a projection as `W * diag(s) * H`
per 1024-column block, where `H` is the normalized Sylvester Walsh-Hadamard matrix and `s` a
fixed sign vector per input width. The rotation spreads outliers so the rotated matrix quantizes
well; the product is unchanged when the activation is rotated the same way:

```text
y = W x = (W diag(s) H) (H diag(s) x) = W_r * hadamard_transform(x, s)
```

The artifact marks every such Use with a `hadamard_signs` auxiliary. The residual stream, the
norms, the KV cache, GDN state, Vision and every draft component stay in the primal basis; only
the inputs of rotated projections are transformed, and the model applies the transform where it
can share it:

- the mixer input once for the four attention or GDN input projections, never for the GDN A/B
  control projections, which read the same normalized input unrotated;
- the gated attention and GDN outputs before their output projections;
- the FFN input before gate/up, and SwiGLU's output through `silu_mul_hadamard` before down;
- the final hidden before every target, MTP, DFlash and proposal head call, on a copy where the
  primal hidden is read again (the DFlash2 candidate selector).

A rotated Use anywhere else, including MoE experts, is refused at load time. A token embedding
stored rotated is not converted by the converter: it stays T2, inverse-rotated, and the runtime
gathers each row and restores it to the primal basis with the hidden-width signs that the output head
carries.

## LoRA adapters

`--lora` (`EngineOptions::loras`) loads PEFT adapters (`src/models/qwen3_5/load/lora.{h,cpp}`) into
`execution::Parameters::lora` (`execution/lora.{h,cpp}`); the user-facing contract is in
[serving.md](../serving.md#lora-adapters). The mapping onto this model:

| PEFT module | site (`LoraBlock`) | input | updated output |
|---|---|---|---|
| `self_attn.q_proj` | attention input | normalized mixer input | `query` and output `gate` |
| `self_attn.k_proj`, `v_proj` | attention input | same | `key`, `value` |
| `self_attn.o_proj` | mixer output | gated attention output | residual |
| `linear_attn.out_proj` | mixer output | GDN gated-norm output | residual |
| `mlp.gate_proj`, `up_proj` | FFN input | normalized FFN input | gate and up halves of the SwiGLU plane |
| `mlp.down_proj` | FFN output | SwiGLU activation | residual |
| `mlp.shared_expert.down_proj` (MoE) | shared down | shared expert's SwiGLU activation | residual, through the expert's sigmoid gate |

- `q_proj`'s rows interleave per head `[query D | gate D]` (the converter's split), so its `B` is
  split into a query `B` and a gate `B` sharing one `A` (`lora_split_query_gate`).
- One `ops::lora_apply` call per site and input: the `A` matrices of a site are stacked
  (`[A_q; A_k; A_v]`, `[A_gate; A_up]`), so the input is read once and each output's `B` reads its
  rank section. Every adapter is zero-padded to the largest rank rounded up to 8 (`R`).
- A Hadamard-rotated Use reads `x_r = H diag(s) x`, so the stored `A` is `A diag(s) H`
  (`lora_rotate_rows`) and the site reads the same rotated input as the base projection.
- `alpha / r` is folded into `B` at load. Matrices are uploaded once, BF16, into one buffer.
- The dense FFN of a pass that selects an adapter takes the unfused route (`lora_ffn`: gate/up
  plane, LoRA on the plane, `silu_mul(_hadamard)`, `linear_add` down, LoRA on the residual), since
  `linear_swiglu` never materializes the pre-activation. The plane comes from
  `ops::linear_swiglu_plane`, which takes the fused op's own routes up to the pre-activation (the
  cuBLAS prefill GEMM, sm_70's streaming GEMV) with the base route's policy, so the adapted
  projection is as fast as the base one and differs from it only by the plane's BF16 rounding;
  plain `ops::linear` would land on sm_70's emulated MMA kernels (5x slower prefill, half-speed
  decode on a V100). The workspace plan adds that route's peak and each site's Op scratch when
  adapters are loaded.
- MoE models (Qwen3.6-35B-A3B) adapt the attention projections, the GDN `out_proj` and the shared
  expert's `down_proj`: the residual writers outside the routed experts, which is where the published
  uncensoring adapters edit. `ops::sparse_moe` is one fused Op that keeps the shared expert's
  activation and gate private, so `moe_shared_lora` recomputes the activation from the Op's input
  (shared gate/up with `ops::linear`, A16, then `silu_mul`), takes the adapter's update into a zeroed
  plane, and adds it to the residual scaled by `sigmoid(gate . x)` (`ops::sigmoid_gated_add`, the
  router plane's last row). The update is exact up to the recomputed activation's BF16 rounding; a
  column that selects no adapter gets a zero update, which `sigmoid_gated_add` leaves bit for bit
  untouched. Routed experts (`mlp.experts.*`, PEFT `target_parameters`) and the shared expert's
  gate/up are refused: changing them would change the fused Op's own inputs.
- Selection is per sequence: `PreparedPromptData::lora` (the frontend resolves the name) becomes
  `SequenceState::lora`. A prefill call passes it by value (`ExecutionCore::lora`, an
  `ops::LoraColumns` of one row) to `TextContext::set_lora`, and only the sites that adapter adapts
  run. A decode, MTP or DFlash round carries each row's slot in its ingress (`lora`, -1 for none,
  the same per-row pattern as the other ingress selections); a round with an adapted row
  (`adapted_round`, `ExecutionCore::lora_round`) hands the kernels a pointer to it
  (`lora_round_columns`, `LoraColumns::device_slot`), so they read the selection when they run.
  Such a pass runs every site some loaded adapter adapts, and the unfused FFN route wherever one
  adapts the FFN, for every row of the round (the rows that select nothing are left untouched by
  the update but share the route), so the launches depend only on the loaded adapters, never on
  the selection. The MTP head, the DFlash drafter and the lossy scout's int4 pass are never adapted.
- CUDA graphs: with adapters loaded, `prepare_graphs` captures every target-running family twice:
  the base graphs (no LoRA work; base rounds replay them unchanged) and the adapted graphs
  (`ordinary_lora_graphs`, `SpeculativeRoundFamily::lora_forward`) at the same profiles. One
  adapted graph serves any selection of its batch size. Finish runs no target layer, so both
  Forward variants pair with the one Finish family. On a dense model the graph
  allowance charges 16 MiB for each adapted topology class, beside the base allowance, which already
  covers the shared driver storage. Measured on the RTX 3090 (2026-12-23), device memory taken by the adapted
  executables per class: DFlash2 at most 10.7 MiB on the 27B with every supported module adapted (64K
  context, K 7 and copies) and 10.5 MiB on Glimmer (4K to 32K, one and two lanes); MTP3 9 to 10 MiB and ordinary 9 MiB
  a lane. Base, adapter and base traffic after startup took no further memory for them. V100, 27B
  MTP3, two lanes: 16 MiB for the whole adapted set, 12 MiB for the base set; capture 0.74 s against
  0.51 s. MoE models still charge the adapted graphs like the base ones: none has been measured. An eager adapted round (`--no-cuda-graph`) issues the same
  launches as the graph and is bit-for-bit equal to it.
- The request's prefix identity tag is `prefix_identity_tag(lora)`: the base tag mixed with the
  adapter digest (`LoraAdapter::digest`, FNV-1a over names, shapes, raw bytes and the scale).

## Prefill, decode and MTP

Text prefill gathers embedding columns, replaces media placeholders with Vision outputs, and runs
the configured blocks in chunks. It preserves state and positions across chunks. Final offset
RMSNorm and the full output head produce the target distribution. Ordinary decode repeats this
schedule for one new token. CUDA Graph replay uses the same selected model implementation.

MTP is a one-layer predictor conditioned on a final-normalized target hidden state h_t and the
following token x_(t+1):

```text
e = offset_rmsnorm(composed_embedding(x_(t+1)), pre_fc_norm_embedding)
h = offset_rmsnorm(h_t, pre_fc_norm_hidden)
u = input_projection(concat(e, h))
u = one_gated_attention_block_with_target_ffn(u)
draft_hidden = offset_rmsnorm(u, mtp_final_norm)
draft_logits = target_output_head(draft_hidden)
```

The stem concatenates embedding first, hidden second. MTP has private stem, block, final norm and
KV state. Its attention and Dense/MoE geometry come from Text. It can recursively propose several
tokens using the previous MTP hidden output.

For prompt tokens x_0 through x_n and the target's first generated token x_(n+1), MTP prefill uses:

```text
token inputs    = [x_1, x_2, ..., x_n, x_(n+1)]
hidden inputs   = [h_0, h_1, ..., h_(n-1), h_n]
position inputs = [p_0, p_1, ..., p_(n-1), p_n]
```

Tokens shift; hidden states and positions do not. The whole aligned sequence populates MTP KV.
Shifted media placeholders use their corresponding composed Vision embedding columns.
[`mtp_alignment.h`](../../src/models/qwen3_5/program/speculative/mtp_alignment.h) and the prefill
implementation own chunk-boundary and continuation alignment.

An optional proposal head supplies an indexed vocabulary subset for draft prediction. Its row map
converts proposal rows to actual token IDs. Full target verification continues to use the full
output head. Backend selection, draft width and proposal-head choice are fixed at startup.

### Batched prefill

`--prefill-batch-tokens N` lets the Engine run the prefill steps of several waiting prompts as one
step (`Program::advance_prefill_batch`, `TextContext::prefill_batch`). The prompts' columns sit side
by side in one residual stream. Each mixer runs in three stages (`attn_mix` and `gdn_mix` are the
same three stages back to back): the input norm and projections over every column, through the lead
card (`attention_inputs`, `gdn_columns`); then each member's core on its own columns through its own
`TextContext` card, with its KV row, state slots, positions, RoPE delta and capture cuts
(`attention_core`, `gdn_sequence`); then the gated norm and output projection over every column
(`attention_output`, `gdn_output`). The FFN runs once over all the columns. Each member then takes
its own final norm, head, sample and MTP prompt alignment, and its first token and drafts are copied
out before the next member reuses the round's buffers. The members that finished their prompts
commit their first tokens as one Begin transaction.

A member joins only with its whole remaining prompt, within one chunk, as plain text at slot +
RoPE-delta positions. Media, lossy prefill, logprobs, grammar masks, LoRA, control vectors, a DFlash
backend, a pipeline split and a chunk begun in layer slices all keep the solo step. Batching turns on
`Program::set_merge_capture_splits`, so a prompt's last step runs through its capture frontier
(writing the checkpoint on the way, `merge_capture_split`) instead of ending there: the short steps
after a frontier were a third of a burst's prefill steps and cost a batch more than they saved. The
checkpoint needs somewhere to go. With a free Device slot, each GDN layer runs up to the frontier into
that slot. With none (the usual case at four lanes, which keep no spare slots), the layer runs up to
the frontier in the lane's own slot and copies that state into the reserved Host image on the same
stream before it goes on (`reserve_host_destination`, `bind_merged_capture`), so the image is complete
when the step synchronizes. Both give the same bytes.

Batched results match solo prefill to rounding, not bit for bit: the projection, MoE and
shared-expert kernels pick their routes by the call's width. To rule out a binding error, a
diagnostic ran each layer's old per-member mixer beside the joint one on the same input: they
differed by a median 0.5% of the mixer's own update and at most 1-2 BF16 ulps, where a wrong
column, position or state would differ by the whole update. `test_engine_prefill_batch_real.cpp`
checks first tokens exactly, and a later turn's log-probability on the batched state within twice
that prompt's own solo spread between prefix reuse on and off, plus 0.1.

Admission: with batching on, the Engine keeps admitting from the queue within one worker cycle, and
`hold_prefill_for_batch` holds the prefill turn (at most 50 ms) while admission is still making
progress, so a burst's prompts are resident before the first step. `prefill_batch_members` then picks
the companions in prefill order within the token budget. A bind that finds the state pool full and
frees a slot by giving up a resident's capture reservation binds with that slot at once
(`try_admit_one`): returning first let the resident take the slot back in its next
`prepare_capture`, every cycle, and a warm server admitted one prompt per prefill step.

A member whose step stops at a capture point (merging declined: not the last capture group, or no
free destination) is resolved before the batch's Begin is committed, and `start_capture` refuses
beside an uncommitted transaction. So `resolve_prefill_progress` only marks its capture pending, and
`run_prefill_batch` starts it after the commit. The members' MTP prompt tails share the round's one
`io_.backend_kv_table_row`, so each member writes its own MTP KV row there before its tail, as its
solo step does. So does `bridge_mtp_suffix`, which writes the one MTP row a prompt resuming from
cache is missing and runs for each member before the joint pass.

## Control vectors

A GGUF `--graft` is a control vector (`frontend/control_vector.h` reads and checks it; the serving
side is in [serving.md](../serving.md#control-vectors-on-the-dense-models)). `Parameters` loads every
one into `SteeringParameters` (`execution/steering.h`): one device table of FP32 directions
`[set][layer][hidden]`, per-layer `(project, add)` coefficients `[set][layer][2]` and constant I32
selectors `0..sets-1`. `TextContext::run_stage_layers` calls `steer_residual` after each block's
`mlp_tail`, on the BF16 residual `x [H, T]`, so `direction.N` lands at the output of zero-based block
N as GLP's `residual_stream_post_layer` and llama.cpp's `build_cvec` place it. The Op
(`ops::direction_project`) computes, per column, `x - p (x . v) v + a v` in FP32 with one BF16
rounding; `(p, a)` is `(alpha_L, 0)` for project and `(0, alpha_L)` for add, and an unselected
column (selector -1) or a layer whose coefficients are both 0 returns before touching memory.

- **Selection.** `PreparedPromptData::steering` (the frontend's resolution of a `+` selection) becomes
  `SequenceState::steering`. Prefill calls (`ExecutionCore::steering`) point at the vector's constant
  selector, or at nothing, in which case no kernel is launched. Decode rounds stage one I32 per row
  in the round ingress (`OrdinaryDecodeIngress`, `MtpDecodeIngress`, `DFlashDecodeIngress`), which
  the graph body copies in, so a captured graph reads each replay's selection; verify columns map
  to rows by `row_columns = T / rows` (row-major `(k+1)` columns per row).
- **Graphs.** While any vector is loaded, every layer some vector steers launches the Op in every
  decode body, selected or not: a graph captured before the first steered request must already
  contain it.
- **Identity.** `ProgramImpl::steered_identity_tag` mixes the vector's content digest into the
  request's prefix identity tag (never equal to the unsteered tag), so steered and unsteered
  requests share no checkpoints.
- **Not steered.** The MTP and DFlash drafters, the lossy-prefill scout and causal scoring. A
  multi-device pipeline refuses vectors (`TextContext` throws if a staged run selects one).

## Vision and multimodal positions

The current native processor uses 16×16 spatial patches, pairs of frames, and 2×2 spatial merge.
It consumes bytes already acquired by the CLI or server, decodes images/video frames, resizes to
merge-aligned dimensions, normalizes RGB and packs BF16 patch rows. Each row contains
`3 * 2 * 16 * 16 = 1536` values in the defined channel/temporal/spatial order. Images repeat their
frame to supply the temporal pair.

The official Vision towers have depth 27, hidden width 1152, intermediate width 4304 and 16 heads
of dimension 72. The learned position table is a 48×48 grid. Patch projection and interpolated
position addition precede the transformer stack. Each block performs:

```text
h = LayerNorm(x)
q, k, v = qkv_projection(h) + bias
q, k = vision_rope(q, k, two_dimensional_patch_positions)
a = segmented_attention(q, k, v)
x = x + output_projection(a) + bias
h = LayerNorm(x)
x = x + fc2(GELU_tanh(fc1(h) + bias)) + bias
```

Attention segments separate media/frame grids. The merger normalizes, groups 2×2 patches into
width 4608, and computes `fc2(GELU_exact(fc1(merged) + bias)) + bias`, producing Text-width columns.
Those columns replace matching placeholder embeddings. Vision has no autoregressive state.

Frontend admission uses aggregate media bytes, per-item pixel limits, the live-memory budget and
Engine context capacity. A prompt's media has no aggregate token cap of its own (the 32,768-token
cap was removed on 2026-12-07): it may take whatever the context leaves after the text, at full
detail, and a prompt past the context is refused with `context_length_exceeded` rather than having
images shrunk or dropped, so a cached prefix never changes under a screenshot session. All of a
prompt's prepared patches (12 KiB per token) must fit `--media-live-mib` together, or the request
gets `media_budget_exceeded`. A single tower item uses at most 16,384 merged tokens (or
`--vision-max-merged`), additionally bounded by context. Program executes items
sequentially and reuses their output handoff after scattering the previous item.

The prepared prompt stores axis-major `[3,T]` positions in temporal, height, width order:

- Text tokens advance all three axes together.
- Media placeholders use their merged grid coordinates; following text resumes after the maximum
  multimodal coordinate.
- Video timestamps are rendered into prompt text. Position construction uses the prepared media
  grids and token runs.
- `rope_delta = next_multimodal_position - token_count` supplies the offset for subsequent decode.

For the official Text geometry, 64 of each 256-dimensional Q/K head rotate, using 32 frequency
pairs assigned to interleaved sections `[11,11,10]`. Text-only positions reduce to ordinary partial
RoPE because the three axes are equal.

## Vocabulary and frontend resources

Keep three row domains distinct: config `vocab_size` is the embedding/output matrix extent; the
tokenizer defines addressable token IDs; an optional proposal map defines its own shortlist rows.
The official tokenizer has 248,077 addressable IDs within 248,320 matrix rows. Remaining matrix
rows are not assumed zero and do not become public tokens.

Token spelling, special-token roles and EOS are derived from loaded resources. The frontend checks
the tokenizer's supported BPE/normalization semantics and token-domain agreement. The Frontend
compiles the artifact or startup-selected Jinja template and derives exact reuse boundaries from
its rendered token sequence. Mode sampling
presets are architecture-owned, with explicit application/request overrides. Resource loading
does not infer execution identity from tokenizer filenames, release names or sampling values.

## State and numerical boundaries

Each StateImage contains the Text GDN state and continuation hidden. Per GDN layer, recurrent
state has one `[Dv,Dk]` matrix per value head, and convolution history has
`(2 * key_width + value_width) * (kernel_width - 1)` values. Program sizes Device/Host StateImage
capacity under the [context resource contract](resource-scheduling-and-context-cache.md#capacity).
ReplaySSM records are separate pending-round scratch when speculation is enabled.

Text GQA KV grows with visible context. Selected MTP owns separate KV; DFlash backends own the
state described in their reference. Continuation hidden values and prefix checkpoints belong to
Program. Workspace, storage capacities and graph buffers are derived from actual parameters and
startup options by the planners described in [Engine architecture](engine-architecture.md).

Speculation verifies the candidate sequence against processed target distributions, commits the
accepted prefix and continuation state, then publishes output. Greedy acceptance compares a
proposal token with the target argmax for that verify column. Sampling uses the defined proposal
acceptance and correction distribution. This does not impose token or logits equality between
different quantization, prefill or kernel paths.

Each floating-point Op is qualified against its independent mathematical oracle over represented
public inputs. Packed weights are decoded with their stored scales. Exact transforms use exact
oracles; private accumulation, staging and reduction order use the Op's numerical criteria.
[Op development](op-development.md) owns that qualification contract.
