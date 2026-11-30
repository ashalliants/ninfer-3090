# Qwen3.8-Flash-Next (`qwen4exp`) model

The mathematics, instance config and logical parameters of the qwen4exp model as NInfer runs it
from the ISTA DASLab GSQ-RCO IQ2_XS GGUF. The composition is lifted from Infernix (`a3edb450`,
`src/models/qwen4_exp`, Apache-2.0); the weights stay the GGUF's GGML blocks. Status and the staged
plan are in [flash-next-plan.md](flash-next-plan.md); formats in [tensor-formats.md](tensor-formats.md).

The model runs through the Program and Engine (one or two lanes) and `ninfer-serve`; the whole forward is
also checked directly by `ninfer_qwen4_exp_forward_real_test` (one sequence, teacher-forced or
decoding).

## Shape

| Quantity | Value |
|---|---|
| Hidden H, hyper-connection streams S, residual width S*H | 2560, 4, 10240 |
| Blocks | 48: GDN, except QSA at layers 3, 7, ..., 47 |
| GDN | 16 key heads, 48 value heads, head 128, conv kernel 4, output gate (see conventions) |
| QSA | 24 query heads, 2 KV heads, head 256, rotary 64 (interleaved MRoPE 11/11/10), indexer 4 x 128, blocks of 4, budget 2048 tokens |
| MoE | 512 routed experts (intermediate 640), top 10, renormalized, one shared expert (640) behind a sigmoid score |
| PLE | one injection before layer 1 (zero-based): 16 n-gram rows of 160 values (bigram heads 0-7, trigram 8-15), conv kernel 4, dilation 3 |
| Vocabulary | 248,320; the n-gram EOS is 248044 |

## Forward

Per call of T consecutive positions of one sequence (`execution/forward.cpp`):

1. `x0 = embed(ids)` (GGML IQ4_XS rows decoded to BF16); `R = expand(x0)` into S streams. With
   `--hot-embedding-rows N` the table is in the pinned host block and only rows [0, N) have a device
   copy; `ops::embedding_split` reads the other rows through the mapped block, with the same values.
   The MTP drafter's embedding takes the same route.
2. For each block: the PLE injection (its layer), `xa, inject = mix(attn_hc, R)`,
   `y = GDN(xa)` or `QSA(xa)`, `R += inject * y`, `xm, inject = mix(mlp_hc, R)`, `y = MoE(xm)`,
   `R += inject * y` (each update rounded once to BF16).
   With refusal steering loaded (`--graft`, below), each block ends with
   `R[s] -= (R[s] . v_l) v_l` for the four streams `s`, columns that selected a vector only
   (`ops::direction_project`; v_l is the unit direction of layer l, layers 1-47).
   With LoRA adapters loaded (`--lora`, below), the selected adapter's update is added to the
   mixer's output (`y += B (A x)` on the GDN `W_out` and the QSA `W_o` inputs), to the shared
   expert's down projection, and its routed ablation is removed from each routed expert's output
   before the combine.
3. `x = mix(final_mixer, R)`; FP32 logits of the IQ4_XS head with the A8 activation cast.

The mixer, injection and PLE are the `hyper_connection` and `ple` Ops; their formulas are in their
headers. GGML-format projections run through `linear` with the A8 (Q8_1) activation cast; BF16
projections are A16. The router and shared-expert score are `projection_fp32` rows (FP32 logits);
the experts are `offloaded_sparse_moe` (canonical A8 arithmetic).

**GDN.** `qkv = W_qkv x` (C = 10240 rows: q, k, v), `z = W_z x`, `[a; b] = W_ab x`;
`g = decay * softplus(a + dt_bias)`, `beta = sigmoid(b)` (`gdn_gating_decay`; `decay` is the
stored `-exp(A_log)`); the causal SiLU convolution splits into q [128, 16], k [128, 16], v
[128, 48]; value head h reads key head `h mod 16` (tiled order), so q and k are tiled to 48 heads
and the recurrence runs with one key head per value head (with `--gdn-head-map` the recurrence
reads the 16 key heads in place through `ops::GdnHeadMap::Tiled` instead);
`o = GatedDeltaNet(...)` (normalized q/k, scale 1/sqrt(128)); `y = W_out (norm(o) * w * act(z))`
per value head.

**QSA.** `W_q` rows interleave per head: 256 query rows, then 256 gate rows. q and k are
RMS-normalized with `1 + gamma`, rotated (64 of 256 dims), K/V appended to the INT8-G64 paged
cache; the indexer's BF16 rows give 4 index queries and one raw index key per token; complete
blocks of 4 raw keys are pooled, normalized and rotated; each query selects at most 512 blocks
(`sum_h relu(<q_h, k_b>) / sqrt(128)`, ties to the lower block) plus its open tail;
`out = attention(q, selected keys)`, `y = W_o (out * sigmoid(gate))`.

**MoE.** `logits = [W_router; w_score] x` in FP32; softmax over 512, top 10 (lower id on ties),
renormalized; each expert is `A8(x)`, gate/up rowdots, `SiLU(gate) * up` in FP32, `A8(h)`, the down
rowdot rounded to BF16; `y = sum_i w_i expert_i + sigmoid(score) * shared(x)` with the shared
expert `W_d A8(SiLU(W_g A8(x)) * W_u A8(x))`.

## Refusal steering

`--graft NAME=PATH` loads a GGUF control vector (`models/qwen4_exp/steering.h`; the serving side is in
[serving.md](../serving.md#refusal-steering-on-qwen38-flash-next)). The forward removes its direction
from the residual after each block's MLP write, per column: `ForwardBatch::steer` and the rows
batches' carry one I32 per column (the vector's index, or -1), staged beside `ids` in the call's
pinned input block, so a captured decode graph sees each replay's selection. With no vector the
Forward holds no table and launches nothing. With one, every steered layer launches the Op in every
call, a no-op for a column that selects none (it is not captured conditionally: a graph captured
before the first steered request must already contain it).

- **Which tensor.** The residual `R` is `[S*H, T]`, so the projection runs on each stream. The
  published vector has one 2,560-wide direction, identical for layers 1-47. It follows llama.cpp's
  control-vector layer numbering: `direction.N` is applied after the zero-based block N (llama.cpp
  applies `tensors[il]` at the output of block `il`), so block 0 is never steered and N runs from 1
  to 47 on this 48-block model.
- **Context cache.** The cache's per-checkpoint `identity_tag` (the prefix-index key's third part,
  checked by exact reuse and written into every checkpoint image) is the Program's configuration tag
  for an unsteered request and a per-vector tag derived from it and the vector's digest for a
  steered one (`ProgramImpl::request_tag`), distinct from the configuration's and from every other
  vector's. An image's layout lists the tags its Program may import (`CheckpointLayout::extra_tags`).
  Tokens, positions and digests stay the prompt's own.
- **The drafter** (`run_mtp`) does not steer. Verification does, so a steered request's tokens are
  the target's and only its acceptance rate can fall.
- **The Op.** `ops::direction_project` is shared with the dense models' control vectors, which pass
  per-set `(project, add)` coefficients and one selector per row of columns. Flash-Next passes no
  coefficients (pure projection, `(1, 0)`) and one selector per column, which is bit-for-bit the
  projection it ran before the dense models shared it.

## LoRA adapters

`--lora NAME=DIR` loads a PEFT adapter (`models/qwen4_exp/lora.h`; the serving side is in
[serving.md](../serving.md#lora-on-qwen38-flash-next)). The PEFT reading (settings, the safetensors
table, the digest) is shared with the dense models (`models/qwen3_5/load/peft.h`), as are the device
sites (`qwen3_5::execution::LoraSite`, `LoraPacker`) and the Op (`ops::lora_apply`).

- **Targets.** The three residual writers outside the routed experts:
  `linear_attn.out_proj` (GDN layers, input 6,144), `self_attn.o_proj` (QSA layers, input 4,096) and
  `mlp.shared_expert.down_proj` (input 640). Anything else, `target_parameters` included, refuses.
- **Head order.** PEFT names and shapes follow the Hugging Face checkpoint, whose GDN value heads
  are grouped (value head i pairs with key head i / 3); the artifact keeps the GGUF's tiled order
  (head j pairs with key head j mod 16, see GDN above). The loader moves an `out_proj` A's columns a
  head (128 columns) at a time: artifact head j takes HF head `(j mod 16) * 3 + j / 16`
  (`lora_tiled_gdn_columns`). Checked against the original weights: the converted huihui A and
  Heretic's A are both `-d^T W_out` (cos 1.0000) in the HF order, 0.05 in the other.
- **Routed experts.** A per-expert LoRA would need each expert's own update inside the expert
  kernels. Published abliterations edit every expert as `W_e' = W_e - k d d^T W_e` (Heretic's MPOA
  writes that as a rank-1 LoRA per expert with one B column `k d` and `A_e = -d^T W_e`; checked on
  layer 5, relative error 0.25%), and since the combine is linear that equals
  `y_e <- y_e - k d (d . y_e)` on each routed expert's output column. `routed_ablation.safetensors`
  in the adapter directory holds `d` and `k` per layer; the forward applies it with
  `ops::direction_project` (coefficients `(k, 0)`, one selector per sequence over its `top_k * width`
  columns) between the experts (and the CPU miss service's wait) and the combine.
  `tools/flash_next/lora_to_peft.py` writes it, and refuses an expert LoRA of any other form: it
  fits `A_e = -c d^T W_e` against the base checkpoint's `mlp.experts.down_proj` (`--base`, any
  subset of shards) or, only with `--unchecked-experts`, assumes `c = 1`.
- **Selection.** `ForwardBatch::lora` (I32 [1]), `ForwardRowsBatch::lora` (I32 [B]) and
  `ForwardRowsVerifyBatch::lora` (I32 [B], each row's W columns) carry the adapter slot or -1,
  staged in the call's pinned input block (`IoLayout::lora`), so captured graphs read each replay's
  selection (`ops::LoraColumns::device_slot`). With adapters loaded every layer launches the sites
  in every text-model call; a sequence that selects none keeps its columns bit for bit.
  `Forward::LoraLayerScope` sets the running layer's selection and sites and clears them after it,
  so the MTP drafter (`run_mtp`) never adapts; verification does.
- **Workspace.** The sites share one device buffer (`ProgramDevicePlan::lora`: the adapters' BF16
  matrices, FP32 ablations, and `ops::lora_workspace_bytes` at the widest call). They never overlap:
  the mixer's site runs on the main stream before the shared expert forks, and the shared expert's
  site runs on the side stream before the join.
- **Context cache.** `identity_tag` is derived per (steering vector, adapter) selection
  (`derive_variant_tags`); a vector alone keeps the tag it had before adapters existed.

## MTP drafter

Optional component `mtp` (`Qwen4ExpMTP`, converted with `--mtp-gguf` from Strata's
`mtp-q2_0.gguf`; [weight-conversion.md](../weight-conversion.md)). One QSA block with its own KV
layer, after Infernix's `run_mtp` / `mtp_block` (`execution/forward.cpp`). Its cell `c` pairs the
text model's final residual `R_c` (before the final mixer) with the token at `c + 1`:

1. `R' = fc_hidden(RMSNorm_{S*H}(R_c))` per stream, plus the broadcast
   `fc_embedding(RMSNorm_H(embed(id_{c+1})))` (unit-offset norms; the token embedding is the text
   model's).
2. The text block's composition with the drafter's own weights: `attn_hc` mix, QSA (its own
   pooled keys and tail), injection, `mlp_hc` mix, MoE over 512 Q2_0 experts (device-resident,
   `offloaded_sparse_moe`'s narrow route with every expert a frame) plus the BF16 shared expert,
   injection.
3. The draft at `c + 2` is the argmax of the text model's IQ4_XS head over `final_mixer(R')` (BF16
   logits, public tokens). `R'` is the next chained step's residual.

Speculation (Program): a round runs `K` chained drafter steps from the saved residual of the last
committed position, then verifies the anchor and the `K` drafts as `W = K + 1` columns of one
forward that records instead of updating (GDN replay records, the QSA raw index keys, the PLE
inputs). Greedy acceptance on the device takes the longest matching prefix plus the correction;
the commit folds the accepted columns' records (`gdn_replay_fold`, `qsa_commit_tails`,
`ple_conv_commit`) and the drafter writes the committed cells. Every verification column is
computed exactly as a one-column decode (the routes are column-invariant up to 8 columns), so the
output equals plain greedy decoding token for token. `K` comes from Infernix's policy (the depth
maximizing expected tokens per round cost, width cost 0.38 per draft) bounded by `--draft-tokens`.

## Vision tower

Optional component `vision` (converted with `--mmproj` from the model's
`mmproj-Qwen3.8-Flash-Next-BF16.gguf`; [weight-conversion.md](../weight-conversion.md)). It is
Qwen3.5's vision encoder (config `qwen3_5_vision`: depth 27, width 1152, 16 heads of 72, MLP 4304,
16 x 16 patches over two frames, a 48 x 48 position table, 2 x 2 merge) with the merger projecting
to 2560, and its parameters carry Qwen3.5's names (`vision/...`). The mathematics are Qwen3.5's
(`models/qwen3_5/execution/vision.cpp`): patch projection plus bias, the bilinearly interpolated
position table, 27 pre-LayerNorm blocks (2-D RoPE over the patch grid, bidirectional attention per
frame, `gelu_tanh` MLP), the merger's LayerNorm per patch, the 2 x 2 merge and `fc2(gelu(fc1))`.
An image's merged embeddings replace the token embeddings of its `<|image_pad|>` positions before
the stream expansion; the image positions keep their placeholder ids for the PLE n-gram hash.

## Logical parameters

Parameters mirror the GGUF tensors (`tools/convert/qwen4_exp.py`), so most hold the GGUF bytes
unchanged. Per layer `L` under `text/layers/L/`:

| Parameter | Shape | Stored as |
|---|---|---|
| `attn_hc/{norm,down,inject,up}`, `mlp_hc/...` | [S*H], [320, S*H], [S, S*H], [S*H, 320] | norm FP32 multiplier; down and inject one BF16 parent [324, S*H] |
| `gdn/qkv`, `gdn/z`, `gdn/output` | [10240, H], [6144, H], [H, 6144] | GGML (IQ4_XS, IQ3_S, ...) |
| `gdn/a_projection`, `gdn/b_projection` | [48, H] each | one BF16 parent [96, H] |
| `gdn/a`, `gdn/dt_bias` | [48] | FP32; `gdn/a` is `-exp(A_log)` |
| `gdn/convolution` | [4, 10240] | BF16, tap-major (the GGUF's [C, K] transposed) |
| `gdn/norm` | [128] | BF16 plain multiplier |
| `attention/{query_gate,key,value,output}` | [12288, H], [512, H], [512, H], [H, 6144] | GGML |
| `attention/{query,key}_norm`, `indexer/{query,key}_norm` | [256], [128] | BF16 gamma (unit offset) |
| `indexer/query`, `indexer/key` | [512, H], [128, H] | BF16 |
| `moe/router`, `moe/shared_score` | [512, H], [1, H] | BF16 |
| `moe/shared/{gate,up,down}` | [640, H], [640, H], [H, 640] | GGML |
| `moe/experts` | [512, H, 640] | `ggml_expert_record_v1`, pinned host memory |
| `ple/{key,value}` (layer 1) | [S*H, 2560], [H, 2560] | one BF16 parent [12800, 2560] |
| `ple/{key,query,conv}_norm`, `ple/convolution` | [S*H], [S*H, 4] | FP32 (the convolution is the GGUF's F16 widened, channel-major) |

Globals: `text/token_embedding` and `text/output_head` [248320, H] (GGML IQ4_XS; with
`--hot-embedding-rows` the token embedding is pinned before the expert banks instead of in device
memory), `text/final_mixer/{norm,down,up}`. The n-gram table is the separate volume (`<artifact>.ngram`).

The drafter's parameters under `mtp/` mirror the text layer's names (`layers/0/attn_hc/...`,
`layers/0/attention/...`, `layers/0/indexer/...`, `layers/0/moe/...`, `final_mixer/...`) plus
`embedding_norm`, `hidden_norm`, `embedding_projection` and `hidden_projection` [H, H]. Every matrix
is BF16; the mixer norms are FP32 multipliers `fl32(1 + gamma)`, the other norms BF16 gamma (unit
offset); `layers/0/moe/experts` is a `ggml_rec_q2_0_q2_0` bank.

## Stored conventions

See [flash-next-plan.md](flash-next-plan.md#export-conventions-of-this-gguf) for the evidence of each.

- Every norm except `ssm_norm` is the GGUF's `fl32(1 + gamma)` of a BF16 `gamma`. The
  hyper-connection and PLE norms keep the stored F32 multiplier; the attention and indexer norms
  are stored as `gamma` (the converter forms `v - 1` exactly and refuses any value without an exact
  BF16 gamma that reproduces `v`), which the attention Ops add 1 to in FP32: the same gain.
- `gdn/norm` and `gdn/convolution` are F32 words that are BF16 words; they are stored as BF16 after
  the same refusal check.
- GDN value heads are in tiled order (value head `h` reads key head `h mod 16`) in every GDN
  tensor, including the K axis of `gdn/output`, which a block format cannot permute; the GDN output
  gate is a sigmoid; the PLE and GDN convolution taps are in the GGUF's order (tap `j` reads
  `t - (K-1-j) * dilation`); `attention/query_gate` interleaves each head's query and gate rows.
  Each was settled in PR 8 by running the model with the alternative: every alternative is far
  worse against Strata (the plan's convention table).
