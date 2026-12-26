# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 (released 2026-12-18) is a 30B dense model that reads text and images. NInfer runs Meta's INT4 QAT
checkpoint (`Muse-Glimmer-1.5-30B-INT4`) on one RTX 3090, through the Qwen3.5 model code
(`src/models/qwen3_5`) as `Architecture::Glimmer`, beside Qwen3.5/3.6/3.8 and DSV4.

## Architecture

| | |
|---|---|
| Layers | 52: three sliding-window layers then one full layer, 13 times |
| Hidden | 6656; SwiGLU 19968 |
| Attention | 32 query heads, 2 KV heads, head size 128 |
| Sliding layers | window 2048, rotate-half RoPE over the whole head, theta 500,000 |
| Full layers | no positional encoding (NoPE) |
| Norms | weightless q/k RMS norms; centred sandwich norms around attention and FFN (eps 1e-5 before, 1e-8 after); a normed token embedding |
| Attention scale | 3.87 / sqrt(128), folded into the query norm |
| Gate | a sigmoid gate on the attention output (its rows sit in the attention input projection) |
| Logits | 20 * tanh(z * 0.19611613513818404 / 20) |
| Vocabulary | 202,048; stops 200001 and 200008 |

There is no Linear Attention layer and no MTP head, so a Glimmer Program keeps no recurrent state, its
StateImage holds only KV, and the Qwen3.5 GDN paths (state, replay records, the accepted-prefix fold) are
off.

## Weights

`tools/convert/glimmer.py` maps the checkpoint onto the Qwen3.5 family's logical names. Meta stores every
text matrix as `fractional_q4`: uint4 codes with one FP16 scale `s` and one FP16 offset `o` per 256 values,
`w = (q + o) * s`. The converter re-encodes each group as one `ggml_q4_k` super-block with the codes
unchanged: `d = s`, every sub-block scale and min 1, `dmin = fp16(-o * s)`. The Q4_K value `d * q - dmin`
differs from the stored weight only by the FP16 rounding of `o * s`, far below the BF16 rounding the trained
values already carry. No code is re-rounded, so the artifact holds the QAT weights as Meta trained them.

- Attention input: one Q4_K parent [8704, 6656] of query, key, gate and value rows, run by `attn_input_proj`.
- FFN gate/up: one parent [39936, 6656], run by `linear_swiglu`.
- Head: Q4_K [202048, 6656] (760 MB), run through `ops::linear` with BF16 logits.
- Token embedding: BF16, exact (every trained value is a BF16 word), in pinned host memory (2.7 GB). The
  engine gathers the rows a call needs over PCIe.

```
python -m tools.convert --model <Muse-Glimmer-1.5-30B-INT4> --recipe glimmer_1_5_int4 \
    --components text --name Muse-Glimmer-1.5-30B-NInfer-3090 --out glimmer15.ninfer --device cpu
```

## Vision tower

Images run through the Qwen3.5 vision code: one encoder (`execution/vision.cpp`), one weight binder, one overlay
(`execution/vision_overlay.cpp`) and one media pipeline (`frontend/processor.cpp`). `VisionConfig` describes how a
tower differs and `MediaProfile` how its images are prepared, so `--vision-residency overlay` and the prefix cache
work as they do for Qwen.

| | Qwen3.5 family | Muse Glimmer 1.5 |
|---|---|---|
| Layers, hidden, MLP, heads | 27, 1152, 4304, 16 of 72 | 50, 1536, 8960, 16 of 96 |
| Attention | the whole frame | windows of 32 x 32 patches; the whole frame in layers 3, 7, ... 47 and 49 |
| Position table | read at the image's corners (align-corners) | half-pixel, zero outside the table, axes swapped |
| Extra norm, projector | none, two layers | one before the first layer; two layers, a projection, then a weightless RMS norm |
| Patch, resize | 16 px, bicubic | 14 px, Lanczos, the grid nearest the image's shape |
| Text positions | three axes | one; an image's tokens count like any others |
| Largest image | 16,384 tokens | 4,096 tokens (3.2 megapixels); larger ones are scaled down |

- The tower is Meta's BF16 weights unchanged (3.6 GiB), from the full-precision checkpoint. Two matrices have their
  columns reordered at conversion so that the shared encoder feeds them: the patch projection (Meta orders a
  patch frame first, we order it channel first) and the projector's first layer (Meta interleaves the four
  merged patches).
- Swapped axes: Meta's code reads the position table with height and width exchanged, and the model was trained
  that way. transformers copied it wrongly until
  [#50847](https://github.com/huggingface/transformers/pull/50847): 5.18.0 gives a different tower output on every
  image that is not square. Compare against a later version.
- Accuracy: BF16 arithmetic alone moves this tower's output by 18-23% (relative error of transformers' own BF16
  run against its FP32 run, 6% on a one-token image). Ours, against the same FP32 run, is at most 6% above that
  figure on six grids from 2 x 2 to 128 x 128 patches, and below it on three.
- When two grids are equally near an image's shape we take the larger. The reference's choice there depends on
  Python's set order.
- The tower does not fit beside DFlash2 at a useful context when resident (32,768 tokens miss by 1.7 GiB), so the
  launcher profile uses overlay. Overlay and resident gave the same answers to six greedy requests at a
  6,144-token context, where both fit.
- Cost: [encode times](../performance/measurement-log.md#rtx-3090-sm_86-muse-glimmer-15-images-2026-12-24). With one lane the
  context stays 65,536 tokens; with two and four, vision takes 1,024 tokens of the shared context.
- **Tuned BF16 vision shapes (2026-12-25).** The tower's linears are BF16 matrices at hidden 1536,
  MLP 8960, merger 4096x6144, 4096x4096 and projector 6656x4096; they had no shape table and ran
  the generic 32x64 BF16 cp.async tile, at ~10 TFLOP/s on one RTX 3060 (90% of encode). New tables
  in `shapes/glimmer_vision.cu` dispatch the Qwen3.5-vision-style TMA tiles (converted to cp.async
  MMA on sm_8x): small grids <= 128 tokens keep the generic sliced-K route, 129..256 uses 64x32,
  257..512 64x64, 513..1024 64x128 (3 stages), and wider grids 128x128 / 3 stages / 1 block per SM.
  `NINFER_VISION_BF16` selects the large-grid tier for A/B (`a` 64x128 2 stages 2 blocks/SM;
  default `b` 128x128 3 stages; `c` 64x128 3 stages; `g` generic fallback). On 2 x RTX 3060 12 GB
  (k8i4, overlay) an 896x504 image (2,304 patches, 735 prompt tokens) takes an **957 -> 382 ms**
  nsys vision phase (`bf16_a16_mma` 855 -> 278 ms); request prompt time 1,845 -> 1,266 ms, total
  1.87 -> 1.29 s. The H2D staging copies (3,558 MB, 283.6 ms, ~12.6 GB/s) now overlap the 382 ms
  compute, so the encode is near the PCIe floor; the remaining non-GEMM time is attention 32 ms,
  add_bias 24 ms, gelu 13 ms, layernorm/rope/residual ~22 ms, merger and gaps. Greedy output is
  byte-identical between the tuned and generic routes on 896x504 and on an odd-grid 713x513 image
  (609 prompt tokens); `tools/vision_smoke.py --random-sizes` passes.

To add the tower to an artifact, see [weight conversion](../weight-conversion.md#muse-glimmer-15-images).

## Kernels

- Linears: `ggml_q4_k` at Glimmer's shapes (`kGgmlLinearShapes`, plus `kGgmlAttentionInputShapes` and
  `kGgmlSwigluShapes` for the fused parents): the dp4a GEMV at decode, the small-T route at 2-16 columns,
  the prefill GEMM (`ggml_q4k_gemm.cu`) beyond (MMQ for the vocabulary head, not whole 128-row tiles),
  and from 768 columns cuBLAS int8 over rotated weights and activations (`w4_cublas_prefill.cu`).
- Attention: causal BF16 attention at [128, 32, 2] with an optional sliding window
  (`softmax_attention`'s D128 geometry). Full layers use the whole context.
- `ops/glimmer.h`:
  - weightless `rms_normalize`;
  - `rmsnorm_residual_add`, the sandwich post-norm joining the residual;
  - `rmsnorm_residual_add_rmsnorm`, the same with the next sublayer's pre-norm in one pass. Every post-norm
    but the last layer's FFN uses it (and the FFN's of a stage's or a chunked run's last layer, or any
    layer when control vectors steer the residual). It writes `workspace::glimmer_layer_hidden`, one
    buffer for the layer loop that replaces the hidden each sublayer took, so the workspace is unchanged.
    Its output is bit-identical to the two ops: the second sum runs in `ops::rmsnorm`'s order at 6656.
    The norm and residual kernels were about 7% of a decode step and their launches most of that; one
    launch for two gives 1.5% plain and 0.9% with DFlash2. Casting the result to Q8_1 in the same kernel,
    for the next projection, was slower than the separate cast (16 row blocks do it serially);
  - `qk_rms_normalize_rope`, the q/k norms and the sliding layers' RoPE in one launch;
  - `logit_softcap`.
- `ops::rmsnorm` has a 256-thread CTA route for widths in (3072, 8192] that are multiples of 512, which
  takes 6656.

The D128 attention and KV append kernels support `--kv-dtype bf16` and opt-in `--kv-dtype k8i4`.
The D128 k8i4/rk4v4 caches also support DFlash2 tree verification (2026-12-26). The published
Glimmer figures below use BF16.

`k8i4` stores plain INT8 keys and int4 values rotated by the normalised order-128 Hadamard transform,
which spreads a row's outliers over its groups of 32. The attention output is rotated back once: in
the merge of the split routes, and in one extra pass after the tiled prompt route. On this model
(RTX 3090, 2026-12-23, 18,423 tokens of four texts, decode window 8, KL divergence from the BF16
cache):

| `k8i4` values | KLD mean | median | p99 | same top-1 |
|---|---|---|---|---|
| plain (before) | 0.01314 | 0.00256 | 0.150 | 96.80% |
| rotated | 0.00945 | 0.00167 | 0.104 | 97.43% |

What else was tried, by rounding a BF16 cache in place (KLD mean against plain values, 95% block
bootstrap range), and why it is not built:

| variant | KLD against plain | |
|---|---|---|
| rotated values (shipped) | 0.66 (0.59-0.74) | |
| and rotated keys | 0.57 (0.52-0.64) | every reader would rotate its queries, for about 10% |
| and centred values | 0.60 (0.50-0.70) | needs calibrated means per model, and gating apart from the merge on a V100 |
| 4-bit keys, best variant (centred, rotated, Lloyd-Max values) | 1.30 (1.17-1.47) | worse than `k8i4` was |

## Numerics

`tools/glimmer/reference.py` is an FP32 NumPy forward over the same INT4 weights. It reads the
checkpoint directly, not through the converter, and `--kld-write` writes its log-probabilities as a
`ninfer-perplexity` KL-divergence base. Against a 1,024-token base of English prose, scored through
the decode path (BF16 KV, `ninfer-perplexity --kld-base ... --kv-dtype bf16`):

| decode window | KLD mean | p99 | same top-1 | PPL (reference 8.2729) |
|---|---|---|---|---|
| T = 1 | 0.000791 | 0.0037 | 97.85% | 8.2778 |

The remaining divergence is BF16 activations and the A8 (Q8_1) activation cast of the GGML
linears, against the reference's FP32 everywhere.

## Speculative decoding (DFlash2)

Meta ships a DFlash2 drafter beside the checkpoint (`Muse-Glimmer-1.5-30B-assistant`), the Qwen3-style
`DFlash2DraftModel` the Qwen3.5 adapter already maps. Convert it into the same artifact:

```
python -m tools.convert --model <Muse-Glimmer-1.5-30B-INT4> --recipe glimmer_1_5_int4 \
    --components text,dflash2 --source dflash2=<Muse-Glimmer-1.5-30B-assistant> \
    --name Muse-Glimmer-1.5-30B-NInfer-3090 --out glimmer15.ninfer --device cpu
```

The drafter:

- 5 sliding-window layers, 32 query heads, 8 KV heads, head size 128, eps 1e-5, theta 500,000;
- taps target layers 1, 13, 25, 37 and 49; mask token 201818;
- its attention-output and MLP projections are GGML Q4_K, quantized from the BF16 source by
  `tools/convert/quantization/ggml_q4_k.py` (a port of ggml's `quantize_row_q4_K_ref`, byte for byte), so
  they run on the target's small-T route; its feature projection is Q4 (`q4_g64`; K = 33,280 has no GGML
  decode instance) and its query/key/value projections Q8 (`q8_g32`);
- its candidate selector has rank 256, top-k 16 and codebooks [202048, 256].

The reference drafter (transformers' `DFlashTokenCandidateGenerator`) differs from the Qwen3.5 drafters in
three ways, all now followed:

- It embeds its tokens without Glimmer's embedding norm.
- It reads candidate logits from the target's raw head, with no multiplier and no softcap. Glimmer ships
  no reduced proposal head, so the drafter uses the Text output head (`binds_proposal_head`), and its
  top-k comes from `linear_topk`'s GGML Q4_K full-head profile.
- Its norm and RoPE constants are Glimmer's (eps 1e-5, theta 500,000): `DraftRopeProfile::Glimmer`
  in `rmsnorm_rope` and `context_kv_materialize`, picked from the drafter's config.

Verification needs no recurrent state, so verify, decode scoring at verify widths and the accepted-prefix
fold skip their replay records (`ProgramImpl::has_linear_attention`).

### The small-T route

At verify widths the dp4a GEMV costs 1.9 to 3.3 times a one-column step on Glimmer's shapes. For
K = 19968, the Q8_1 activation no longer fits its shared memory above a few columns, so the matrix is
read once per column chunk. `ggml_q4k_small_t.cu` reads each code byte once for all 2 to 64 columns (16 per call for one request; up to 64 when several requests verify together):

- A CTA owns 64 rows as two groups of eight warps; a group's warps take a stage's eight 64-value
  sub-block pairs (a stage is two Q4_K blocks of K).
- Each pair is one `mma.m16n8k32.s8` per 16-row tile and 8-column tile.
- Every stage's weights, activation codes and (d, d * sum) pairs reach shared memory by `cp.async`, two
  stages ahead (one for the attention output's short K), the activations shared by both row groups.
  With 32-row CTAs and activations loaded from L2 into registers, a CTA read as many activation bytes
  per stage as weight bytes, and 16 columns were latency-bound at 16 warps per SM.
- Lane L decodes row L's block header and the rows' scales travel by shuffle; padded strides keep a
  warp's shared-memory reads on different banks.
- The down projection (104 row tiles) also splits K three ways, with a small reduce.

Per call on an RTX 3090, against the dp4a route:

| shape [N, K] | 8 columns | 16 columns |
|---|---|---|
| attention input [8704, 6656] | 100 -> 53 us | 58 us |
| FFN gate/up [39936, 6656] | 350 -> 186 us | 485 -> 198 us |
| FFN down [6656, 19968] | 352 -> 108 us | 435 -> 115 us |
| attention output [6656, 4096] | 52 -> 36 us | 42 us |
| head [202048, 6656] | 1635 -> 869 us | 892 us |

A verify layer at 8 columns drops from 854 us to 383 us, and at 16 columns costs 413 us. Before the
64-row tiles with shared-memory activations they cost 414 and 461 us (gate/up 201 and 219 us at 8 and
16 columns, the head 898 and 987).

- **Columns:** a column's sums do not depend on how many columns share the call, so the 2- to 15-column
  calls give the 16-column call's bits, and the 17- to 63-column calls the 64-column call's
  (`ninfer_linear_ggml_test`).
- **Wide batches:** above 16 columns a CTA covers 128 rows with 32- or 64-column tiles (8 columns per
  `mma`, up to 8 tiles a warp; at 64 one 16-row tile per warp keeps it within registers), and the K
  split is planned from 128-row tiles at every width, so a column's bits match across 17-64. The head's
  202048 rows are not whole 128-row tiles, so above 16 columns it stays on MMQ. Before, these widths
  went to the prefill GEMM, which pads to 128 columns: gate/up 968 us at any width from 17, now 271 at
  32 and 511 at 64 (down 640 -> 160 / 265, attention input 215 -> 78 / 137, output 134 -> 52 / 92). They are not the one-column GEMV's
  bits: 0.02% of values differ, each by one BF16 rounding.
- **Scope:** the route is registered for Glimmer's shapes only (`kGgmlQ4kSmallTShapes`). Other models'
  Q4_K linears keep their routes and numerics until they are measured the same way.

### Draft window

The route's cost steps at 8 columns, since a 16-column call runs two column tiles (about 8% more per
layer). Glimmer still runs best with two captured windows (on code 236 against 216 tok/s with a fixed
15): `--draft-tokens 15 --adaptive-draft-tokens 7`. The adaptive policy
reads each request's recent acceptance and runs the 15-draft round when it pays and the 7-draft round
when it does not.

## Performance

RTX 3090 (315 W cap, WSL), one request, BF16 KV, greedy, with the throttle state sampled every second
(power cap only, no thermal slowdown during a timed run). DFlash2 decode measured 2026-12-21 with tree
verification (`--draft-tree auto`, the default; [DFlash notes](dflash.md#tree-verification)), the rest
2026-12-20:

| | plain | DFlash2 (`--draft-tokens 15 --adaptive-draft-tokens 7 --ngram-draft-tokens 15`) |
|---|---|---|
| Chat: syv-ai's eight thinking-off prompts, 1,024 tokens (`tools/bench/run_chat_decode.py`) | 49.2 tok/s (49.0 in a second pass) | **162.5 tok/s** (162.3), 32% of drafts accepted, 4.16 tokens a round |
| Code: an ISO 8601 parser with tests, 1,536 tokens, effort `low` | | **253.1 tok/s** (252.5): see below |
| Prose: a 300-word explanation, effort `low` | | 197.9 tok/s (197.8), 817 tokens |
| Prefill, served (`--prefill-chunk 4096`) | 2.61k tok/s at 4.5K, 2.61k at 17K | 2.52k tok/s at 4.5K, 2.55k at 17K |
| Context (`--fit-context 32768`) | 134,144 tokens (`--vram-headroom-mib 1024`) | 65,536 tokens |

Tree verification, against `--draft-tree off` in the same A B B A session (the chain's figures first):
chat 146.0 / 145.2 -> 162.5 / 162.3 tok/s (3.66 -> 4.16 tokens a round), code 227.7 / 225.5 -> 253.1 /
252.5, prose 171.4 / 170.2 -> 197.9 / 197.8. Over 60 greedy prompts (20 each of HumanEval, GSM8K and
MT-Bench, effort `high`, 1,024 tokens) the tree accepted 5.58 / 5.93 / 3.41 tokens a round against the
chain's 4.97 / 5.20 / 3.03, and decoded 202.4 / 208.5 / 131.3 tok/s against 187.2 / 189.2 / 118.5.
Sampled requests keep the chain, so the temperature-1 figures below are unchanged; four greedy lanes
gained about 5%.

The fused residual norms (below) took chat from 48.3 to 49.1 tok/s plain and 141.1 to 142.3 with DFlash2,
code from 215.6 to 218.0, all with the same tokens. The code prompt runs greedy, so its answer, and with it how many drafts DFlash2 gets accepted, changes whenever a route sums in another order: on this prompt 41.8% of drafts were accepted since the prefill GEMM, against 50.4% for the 235.9 tok/s measured just before it (and 47.3% one build earlier). A round costs the same; the figure moves with the answer.

Greedy DFlash2 output is the target's own: every token is verified. It can differ from a plain run at
a near-tie, because a verify column's sums run in another order than the one-column GEMV's. The verify
path's KL divergence against the FP32 reference is 0.000797 at 8 and 16 columns (the decode window of
`ninfer-perplexity --kld-base`), against 0.000791 at one column. It was 0.000765 while the down
projection split K four ways; split that way, the current kernel gives 0.000765 again, so the change is
the same sums in another order.

The lane count alone does not change an answer, but two things that come with it do: the draft window
(the launcher drafts 15/7 at one lane and 7 from three lanes) and requests that decode in the same
round, with or without DFlash2. Measured on an RTX 3090 (2026-12-22) with four prompts of up to 320
greedy tokens:

- Asked one at a time, one-lane and four-lane servers with the same draft window gave the same text,
  and without drafting the same log-probabilities.
- Asked together, or with DFlash2 on against off, each answer split from the plain one-lane run at some
  point. At those 16 split tokens the plain run's top two choices were 0 to 0.25 apart in
  log-probability; over all 1,280 tokens of that run the median gap is 3.62. Before the split no chosen token's log-probability moved by more than 0.17.
- About 4.5% of the plain run's tokens had a gap under 0.15, so a few hundred tokens usually meet one.
  A client that needs repeatable greedy text should send its requests one at a time.

The prose figure is not comparable with the 107.1 tok/s measured before the shared-memory tiles. The
down projection's new sum order changed the greedy answer at a near-tie: the reasoning now counts the
words and runs to the 1,536-token limit, text DFlash2 predicts well (720 tokens before). The eight chat
prompts average over such changes: 126.0 -> 140.0 tok/s in one interleaved run, the same tokens a round. The answer changed again with the prefill GEMM and now ends at 1,354 tokens, hence 171.6.

Where a round's time goes on the code prompt (about 6.4 tokens and 27 ms a round; ncu at base clocks,
so only the proportions are kept):

- the verify forward's small-T linears: about four fifths. Gate/up and the head read at 760-880 GB/s; the
  small matrices (attention input and output, down) at 360-700 GB/s, where a call's fixed cost (the
  activation cast, the pipeline's fill, the last partial wave of CTAs) is a large share;
- the drafter: about a twentieth. Its attention-output and MLP projections are GGML Q4_K on the same route;
  its QKV (Q8) and feature projection (Q4, K = 33280) read slower;
- the rest: norms, attention, the dynamic convolutions and the activation casts.

The GPU is busy 99-100% of a round, so host gaps are not where the time goes; at this power cap the card
holds about 1,630 MHz.

Prefill runs on its own Q4_K GEMM (`ggml_q4k_gemm.cu`), 1.15k -> 1.65k tok/s served at 4.5K tokens
(an A B B A run, a prompt of docs/serving.md and one output token). MMQ, before it, ran Glimmer's shapes at
60-80 TOP/s: it turns every 32-value integer product into FP32 and scales it, and was instruction-bound.
The GEMM takes the same Q8_1 activations (the canonical cast's codes and scales), so the error is MMQ's
(5.6e-3 relative against an FP64 oracle on random matrices), and spends less per product:

- a 128 x 128 CTA of 16 warps, each 32 rows by 32 columns over all of K, so no reduction crosses warps;
  half-block stages of codes, headers, activation codes and scales by `cp.async`, three deep, with the
  16-byte chunks swizzled so fragment loads hit distinct banks;
- a row's sum over a sub-block exact in int32, then one `d * xd` FMA; a block's mins from per-sub-block
  `xd * sum(a)` the cast stores (their block total when every min is 1);
- a warp whose rows' headers all have unit sub-block scales and mins (all of Glimmer's) accumulates the
  tensor cores' sums directly; other blocks multiply by the 6-bit scale.

At 1,024 columns gate/up runs at 105 TOP/s (MMQ 67), attention input at 256 columns at 84 (61). The
KLD through the prefilled half of each `--kld-base` chunk is 0.000757 against MMQ's 0.000807. Tried and
dropped: per-256 activation scales (133 TOP/s, KLD 0.000984), integer per-32 multipliers under one block
scale (98 TOP/s: each product's sum then waits on its tensor-core op), and full-rate int-to-float
conversion (slower).

From 768 columns prefill goes to cuBLAS int8 instead (`w4_cublas_prefill.cu`'s rotated form, from
`ggml_dispatch.cpp`): 1.65k -> 2.61k tok/s served at 4.5K tokens in 4,096-token chunks, 1.97k at the
default 1,024. The weight is materialised per call as int8 with one scale per row, the activations
with one per token, and both are first multiplied, each 256-value block, by a Hadamard transform
with fixed sign flips, which leaves the product unchanged and spreads the outliers one scale cannot
hold. KLD 0.000757, p99 0.0036, as the GEMM's. The Qwen3.8 route's channel equalisation in place of
the rotation measured 0.001284; without the signs, Q4_K's affine blocks put their offset into one
coefficient (6.5% relative L2 on random blocks, against 2.0%). The materialise pass is weight-sized,
so below 768 columns the GEMM is faster (gate/up 2,428 against 2,832 us at 512 columns; 20,484
against 11,009 at 4,096), and the per-call int8 weight (up to 266 MB, gate/up) costs context: 154,624
tokens on the GEMM, 134,144 at chunk 4,096 without DFlash2.

Use the 1 GiB headroom without DFlash2. With the default 256 MiB, `--fit-context` sizes the KV pool to
168,960 tokens and fills the card. Under WSL (and on Windows) the driver's per-process budget sits about
1 GiB below the card, so allocations past it move to system RAM, and prefill measured 265 tok/s, a
quarter of its speed. The Qwen3.8 dense models never fill the card this way, because their context
ceiling is reached first. Glimmer's KV is all attention at 52 KB per token, so it fills the card.

### Several requests

`--max-concurrency N` serves N requests from one KV pool, through the engine's shared scheduler: their
prefill chunks and decode or verify rounds are batched, with CUDA graphs per batch width. Through the
launchers (`NINFER_CONCURRENCY=N`), sampled at temperature 1.0 on an LRU-with-tests prompt, 315 W, WSL:

| lanes | DFlash2 | aggregate decode | plain | prefill, N prompts of 3.8K at once |
|---:|---|---:|---:|---:|
| 1 | 15/7 adaptive + n-gram copies | 323 tok/s | 49 | 2.76k tok/s |
| 2 | 15/7 adaptive | 361 | 89 | |
| 4 | 7 drafts | **446** | 166 | 2.78k |
| 8 | 7 drafts, 1,024-token chunks | **486** | 292 | 1.93k |

- At three or more lanes 7 drafts beat 15/7 (4 lanes: 424-437 against 363-424 tok/s): a batch's verify
  costs its column count, and 4 x 8 columns cost less than 4 x 16 while acceptance falls little.
  N-gram copies stay on at one lane only, as for the 27B.
- DFlash2's graphs and per-lane buffers grow with the lanes. On a 24 GB card 5 lanes fit beside
  4,096-token prefill chunks, 6 need 2,048, and 8 fit only with 1,024 and a 16,384-token fit floor
  (18,432 tokens of pool). The launchers switch to 1,024 from 5 lanes.
- The pool is one context shared by every lane, so the fitted context (39,936 tokens at 4 lanes with
  DFlash2, 133,120 plain) is the sum of the live requests' KV.
- Batched graphs needed the attention input's split to be a kernel (`ggml_attn_input_split.cu`):
  graph updates cannot retarget the 2D strided copies that did it before.
  `ninfer_ggml_fused_parents_test` captures the projection twice and checks that the update succeeds.

Recommended command lines:

```
ninfer-serve glimmer15.ninfer --kv-dtype bf16 --max-context 65536 --kv-capacity 65536 --prefill-chunk 4096 \
    --spec dflash2 --draft-tokens 15 --adaptive-draft-tokens 7 --ngram-draft-tokens 15
ninfer-serve glimmer15.ninfer --kv-dtype bf16 --max-context 262144 --fit-context 32768 --vram-headroom-mib 1024 \
    --prefill-chunk 4096
```

The first is the fastest for one request; the second has the longest context. Add `--max-concurrency N`
for N requests, and at three or more lanes `--draft-tokens 7 --adaptive-draft-tokens 0` without
`--ngram-draft-tokens` (the launchers do). `scripts/run.sh glimmer15` and
`run.bat glimmer15` serve them (`NINFER_SPEC=none` for the second), with the
context fit ([settings](launcher-profiles.md#muse-glimmer-15-tuned)). The published artifact is
[WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090](https://huggingface.co/WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090)
(`download-model glimmer15`), converted by the second command under Speculative decoding.

## LoRA adapters

`--lora` works as for the Qwen3.5 dense models ([mapping](qwen3_5-model.md#lora-adapters)), with these
differences:

- `o_proj` and `down_proj` update the projection's own output, before the sandwich post-norm; the Qwen
  models have no post-norm and update the residual.
- `q_proj` holds the query rows alone (Glimmer's gate is another module), so its `B` is not split.
- `gate_proj` and `up_proj` are refused. `linear_swiglu` never materializes the pre-activation, and the
  unfused route's plane would take 327 MB more at 4,096-token chunks.

The launchers' `glimmer15-uncensored` serves `glimmer15` with
[grumd0's rank-1 adapter](https://huggingface.co/grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA)
(`o_proj` and `down_proj` of all 52 layers), which `download-model glimmer15-uncensored` fetches, pinned,
from its own repository into `glimmer15-uncensored-lora/` beside the model. [Measurements](../serving.md#lora-on-muse-glimmer-15).

`ninfer_qwen3_5_glimmer_lora_real_test` (`NINFER_TEST_ARTIFACT`, `NINFER_TEST_LORA`) covers the sites and the
prefix cache on the real model, ordinary and under DFlash2 with n-gram copies. A reused prefix moves the
prefill's chunk boundary, so a conversation's next turn may part from its cold answer at a near-tie: the
base model did at token 34 (0.125 nats), identically with and without an adapter loaded.

## Staged prefill pipeline and sliding-window KV ring (branch port/sliding-ring)

- **Sliding-window KV ring (`--sliding-ring`).** The 39 sliding layers keep a per-row cyclic ring
  of `min(capacity, sliding_window - 1 + min(prefill_chunk, capacity))` tokens instead of full-context
  planes; the 13 full-attention layers use the main paged pool. The ring is constant-cost in
  capacity, so on 2 x RTX 3060 12 GB k8i4 it fits 524,288 tokens at chunk 4,096 (21,31 split,
  524,288 capacity, 3.06 GiB runtime with the pipeline's second DFlash feature slot, 637 MiB
  slack) where the full-context KV
  fits only ~38,912 (chunk 4,096) to ~225,280 (chunk 512, graphs off). Gated to one lane,
  text-only Glimmer with `--no-prefix-reuse`, no context store, prompt grafts or suspend; the
  initial slice refuses prefix reuse, pause snapshots and grafts because ring planes live outside
  the logical-page backup. `--sliding-ring` is opt-in; the KV storage for sliding layers is
  two/four ring planes appended to the paged layout plus one I32 ring block table per rank.
- **Staged prefill pipeline.** With two pipeline stages and one lane (see
  `pipeline-parallel-plan.md`), a chunk's forward half is enqueued without rank 0's return/feature
  post work, and that post work is enqueued after the next chunk's forward half, so both GPUs compute
  during prefill instead of alternating. DFlash prefill features/positions gain a second slot
  (+~260 MiB at chunk 4,096). `NINFER_PREFILL_PIPELINE=0` disables it. Measured on 2 x RTX 3060 12 GB
  (tuned, k8i4, `--no-cuda-graph`, split 21,31, greedy 256 tokens): 98,199-token prompt prefill
  **734.8 -> 1,199.0 tok/s** (TTFT 133.5 s -> 81.9 s), 4,215-token prompt **1,067.5 -> 1,138.8
  tok/s**, identical greedy outputs and DFlash acceptance with pipeline on and off; graph+chunk512
  decode keeps its 97.25 tok/s and identical output. 524,288 capacity still fits with the pipeline
  (3.06 GiB runtime, 637 MiB slack). The pipeline is not taken with witnesses of any
  checkpoint capture, MTP, vision, GDN state, LoRA/steering, lossy prefill or pacing cap.
- **cuBLAS A/B knob.** `NINFER_GGML_Q4K_CUBLAS=0` keeps GGML Q4_K prefill on the own GEMM route and
  drops its workspace reservation: at 98,199 tokens the rotated int8 cuBLAS route is worth
  734.8 vs 520.9 tok/s (+41%), 1,067.5 vs 680.3 at 4,215 tokens.
- **cuBLAS Q4_K prefill tuning (ported from local `cefacade8` + epilogue work).** The rotated-int8
  dequantiser and token quantiser are templated on Threads/Words/MinBlocks with five width
  dispatches (256x1 for K<=2048 up to 512x5 MinBlocks=2 above 16384); `store_epilogue`,
  `swiglu_epilogue` and `add_epilogue` take a (row-group, token) grid with four-row vector
  loads/stores instead of per-element div/mod; `kGgmlQ4kCublasMinTokens` drops 768 -> 256 so
  257..767-token trailing chunks stay on cuBLAS.
- **Fused GGML Q4_K SwiGLU prefill (adapted from local `7c5b9ed35`).** The registered GGML gate/up
  parent [39936, 6656] used the separate path (Linear writing the full 2-row gate_up plane, then
  `silu_and_mul`), even though the rotated int8 cuBLAS route already has the FP32 `swiglu_epilogue`.
  `ggml_swiglu` now takes that route under the same `ggml_q4k_cublas_route` gate (256 columns,
  shape/workspace, `NINFER_GGML_Q4K_CUBLAS=0` honours the fallback), writing only the half-width
  product and dropping `silu_and_mul` (1.92 s GPU summed across the 98K profile). On 2 x RTX 3060
  (tuned k8i4, split 21,31, chunk 4,096, eager): 98,199 tokens 1,306.6 -> **1,336.0-1,339.7 tok/s**
  (75.16 -> 73.30 s prompt, -1.9 s), 4,215 tokens 1,203.7 -> **1,246.7 tok/s** (3.50 -> 3.38 s),
  greedy text differs slightly because SiLU now reads the FP32 GEMM accumulators instead of the
  BF16 gate/up plane (local's oracle measured 0.019-0.029 relative L2 against the separate path,
  inside its 0.04 allowance); the short-prompt greedy output and DFlash acceptance repeat exactly
  across runs of the same binary.
- **D128 k8i4 FA2 prompt attention (W > 256).** `prompt_k8i4_d128.cuh/.cu` adds the k8i4 counterpart
  of the D256 INT8-family FA2 prompt kernel for the `[128,32,2]` profile. It keeps Q plain and
  quantizes it to INT8 per G64, reads k8i4's unrotated INT8 K codes over G64 scales, runs QK on
  `m16n8k32.s8` INT8 Tensor Cores, decodes the packed INT4 G32 V codes in registers for FP16 PV
  Tensor Cores, and undoes the value plane's normalized H128 in FP32 across each output row before
  the BF16 store. One 256-thread CTA owns 128 query rows of one head (eight warps, 16 rows each),
  double-buffers one 64-key page (8 KiB K + 4 KiB packed V + scales) with `cp.async`, and needs
  42,496 B shared memory, no split workspace and no separate rotation pass (append = 2 nodes,
  cached = 1; launch shape route `Prompt | bit21`). Windowed layers take a compile-time window mask
  and skip key pages wholly before the warp's window; the route is selected only for width > 256,
  matching the BF16 grouped/tiled boundary, and keeps the existing grouped/merge BF16 path for
  W <= 256 (decode/verify unaffected). On 2 x RTX 3060 at 98,199 tokens the kernel takes
  **33.75 s** over 1,248 calls (236 regs/thread, 8 warps/SM) versus **45.24 s** for the old
  `bf16_kv_tiled_mma_kernel` (-25.4%, -11.5 s GPU summed); e4096_2131_c524k prefill moves
  **1,336.0-1,339.7 -> 1,473.3 tok/s** (73.3 -> 66.7 s prompt; nsys run 65.8 s = 1,492.2 tok/s),
  9,099 tokens **1,476.8 -> 1,538.0 tok/s**, short 4,215 **1,246.7 -> 1,255.9 tok/s** (attention
  is a small share of that prompt's prefill). The 9,099-token greedy check keeps
  `fad01bfe8db82da7`; 256-token outputs shift where INT8 Q and FP16 PV round differently, and all
  `glimmer_causal` k8i4 oracle cases (global/windowed, append/cached, masked, width 257/300/512)
  pass the 1.2e-2 relative-L2 / BF16 gross gate.
- **GQA-shared k8i4 tiled prompt attention (retained for builds without the D128 FA2 route).** On sm8x widths above 256 the D128 k8i4 FA2 route above replaces this tiled launch; the HeadGroup=2 tiled instantiation remains for the non-sm8x BF16/k8i4 route. The tiled route for the `[128,32,2]` k8i4 cache uses a
  128-query-row, 8-warp schedule with a `HeadGroup` template: two query heads share each CTA
  (64 tokens per head, 64 KiB smem, same 8 active warps/SM as two Tiled64 blocks), so each
  dequantised KV tile is staged once for two heads and CTA count halves. The `k8i4` dequantisers
  now pack `bf16x2` words directly (no local BF16 arrays). Outputs were bit-identical to the old
  tiled kernel in the 98,199- and 9,099-token greedy checks. Combined with the cuBLAS tuning,
  staged-pipeline prefill on 2 x RTX 3060 moves 1,199.0 -> 1,311.3 tok/s at 98,199 tokens
  (74.9 s prompt), 1,138.8 -> 1,209.7 at 4,215, and 1,365.0 -> 1,476.8 at 9,099.
- **Wider grouped verify tiles (ported from local Grouped80..128).** Grouped decode/verify now
  dispatches `rows=width*group` 80/96/112 and <=256 to 80/96/112/128-query-row schedules
  (MinBlocks=1, KeyRows 32/64, 20-32 KiB smem union, split budget one SM wave instead of two).
  At 98,199 tokens the grouped attention kernel drops 86.96 -> 74.29 ms (-14.6%) over the same 468
  launches and long decode 611 -> 596 ms (64 tokens, 103.1 -> 105.7 tok/s; drafts 86/54
  unchanged). Reordering the FP reductions changes greedy text occasionally beyond 24 tokens
  (the 9,099-token smoke stays `fad01bfe8db82da7`). The 128-query-row k8i4 schedule is
  `[128,32,2]`-only; other geometries keep Grouped64.
- **Small-T Q4_K SM-aware split plan (ported from local `bda03bb82`).** `tile_plan` now builds a
  wave-makespan cost from the device's actual SM count (28 on RTX 3060) with a 7-stage reduce
  penalty and 3-stage pipeline for NT=1 at >=8 stages. On this pair the reduce kernel's calls drop
  534 -> 62 (3.35 -> 2.61 ms) and tile time is unchanged (~539 ms total, weight-bandwidth bound:
  1993 launches, ~78% of decode kernel time).
- **D128 rk4v4 KV cache and prefetched grouped decode attention (adapted from local
  `18723de6d`/`640f24d8f`/`373ce5979`).** `rk4v4` now registers for the `[128,32,2]` D128 profile:
  keys are normalized-H128-rotated Lloyd-Max 4-bit G64 indices (`kv_cache_lloyd4_encode_group`),
  values raw packed signed INT4 G32, 280 B/token/layer vs k8i4's 408. The D128 append kernel stores
  one warp per (token, KV head); the BF16 grouped/tiled readers rotate Q with the same symmetric
  orthonormal H128 (so no output rotation and the scale is unchanged), and a grouped decode tile
  prefetches the next 64-key page's raw codes/scales with `cp.async` while the current tile runs
  MMA/softmax, then dequantises in shared memory. 524,288-token capacity starts at **2.74 GiB
  runtime / 949.6 MiB free** vs k8i4's 3.06 GiB / 617.6 MiB. `glimmer_causal` adds exact-plane +
  FP64-oracle rk4v4 cases (decode, verify, masked batch, grouped/tiled prompt, cached, window).
  Decode tradeoff on 2 x RTX 3060: per-round cost is ~5% higher than k8i4 (Lloyd4 key expand + Q
  rotation), so raw tok/s depends on draft acceptance — clean 100K/1024 rk4v4 52.3 tok/s vs k8i4
  49.2 (263 vs 295 rounds), 250K 42.8 vs 44.9 (266 vs 268); prefill also falls (100K 1,322.9 vs
  1,483.6 tok/s) because rk4v4 uses the BF16 tiled prompt route rather than the k8i4 FA2 kernel.
  It is an optional capacity/format experiment, not the default decode speed path.
- **Grouped Q4_K small-T launches and FP32 head route (local `0215d2eee`, `68d508832`,
  `489f65cc1`).** `ggml_q4k_small_t.cu` templates its tile/reduce output on BF16 or FP32
  (`ggml_q4k_small_t_launch_fp32`), adds `ggml_q4k_small_t_group_launch` sharing one Q8_1
  activation quantisation across same-K/T Q4_K weights (flat grid of per-entry row tiles/splits,
  shared split sums, sequential fallback when tile configs differ), and `projection_fp32` gains
  Q4_K/K=6656 support plus its workspace overload and capacity query. Tests: `--small-t-group`
  bit-exact vs individual small-T calls; `projection_fp32` Q4_K small-T path (8704x6656,
  T 1..17) within the FP64 bound. Upstream `qwen3_5` already fuses QKV and gate/up into single
  parents, so the grouped launch has no decode call site there yet; the FP32 head route is
  available for FP32-logits users (qwen3_5's BF16 logits path already uses the small-T Q4_K head).
- **Fused Q4_K small-T SwiGLU (drafter MLP + target FFN decode).** `q4k_small_t_swiglu_kernel`
  computes the matching gate and up row tiles of the `[2*I, k]` parent together at T 2..16: one
  CTA stages each gate/up weight pair and shares every staged activation tile with both halves,
  and the reduce rounds gate and up to BF16 before writing `silu(gate)*up`, bit-identical to
  linear + silu_mul. Routed from `ggml_swiglu` for registered shapes taking the unsplit small-T
  plan (Muse Glimmer `39936x6656` at verify widths 8/16, including the DFlash2 drafter MLP).
  `--small-t-swiglu` checks bit-exactness at T=2/8/16; live nsys decode shows the fused kernel
  active (503 calls, 232 ms) and separate `silu_and_mul` down to 23 calls (0.48 ms). Microbench
  gate/up T8 0.457 vs 0.463 ms (0.988x), T16 0.483 vs0.480 (1.006x): weight-bandwidth bound, so
  long-decode tok/s is unchanged within run variance (clean 250K 44.9 vs44.8; 100K 49.2 vs50.8
  across acceptance/adaptive-window variance).
- **DFlash2 drafter kernel audit (local `55f8cfde9`/`bddb57607`/`6f94a6f40`).** Upstream
  `qwen3_5` already carries the architecture-equivalent decode kernels for Glimmer's drafter:
  Q8 `q8_dflash2_attn_input_small_t_launch` and `q8_dflash2_linear_swiglu_small_t_launch`
  (tensor-core sliced-K, exact 1..16/1..40 widths), GGML Q4_K small-T int8 tensor-core projections
  for the drafter's output/MLP weights (shared with target), and the sliding-window attention
  kernel over its 2,048-token BF16 context rings. Local's `ops/dspark` Q4 projections, 16-column
  shared tile and split-count balance target its separate local drafter implementation and are
  not applicable; the remaining drafter-usable win was the fused small-T SwiGLU above (drafter
  MLP gate/up). Local `4f2ae4c92`'s D128 rk4v4 FA2 kernel was not directly portable (upstream
  supports k8i4/BF16 D128 and its FA2 prompt kernel was written new as above). Local
  `aac97a419`'s drafter final-window skip was tried against the staged prefill pipeline: append
  kernels overlap the next chunk and removing early appends left prefill at 1,335.6 against
  1,336.0 tok/s while altering the drafter context, so it was reverted and is not worth porting.
- **DFlash2 tree verification on k8i4/rk4v4 KV (2026-12-26).** The D128 quantized caches now take
  the same ancestor-mask tree route the BF16 cache had: `causal_softmax_attention` admits tree
  masks for `Int8KeyInt4Value` and `RotatedLloyd4KeyInt4Value` `[128,32,2]`, the quantized
  append+cached path passes the masks to the grouped kernel (tiled still refuses), startup enables
  `auto`/`on` for those caches, and `kv_cache_compact_tree` moves k8i4/rk4v4 code and FP16 scale
  planes together (16-byte code chunks, 32-bit scale chunks) as well as BF16 rows.
  `ninfer_draft_tree_test` adds exact quantized compaction cases and exact quantized tree-vs-chain
  attention equivalence; `glimmer_causal` keeps passing. On 2 x RTX 3060 (tuned, split 21,31,
  4,096 chunk, eager, 524,288): 4,149-token/64 decode tree vs chain 170.5 vs 119.4 tok/s with
  identical greedy SHA `9fee6fa876723d76` (rk4v4: 170.0 vs 118.8, same SHA); clean 100,014-token/1,024
  decode tree (auto) **58.9 tok/s** (`769/2,253` drafts, 194 K7 rounds, 84.46 s) vs chain 49.2
  (`702/2,430`, 295 rounds, 88.46 s), deterministic repeat 58.7; 249,999-token/1,024 tree 44.8
  (`739/2,309`, 241 rounds) vs chain 44.9 (`719/2,397`, 268 rounds), neutral at 250K. 100K tree text
  differs from chain at near ties as documented for the BF16 tree (`d53d06f24b3144b3` vs
  `99fec8e9a6e5176e`); prompt prefill is unchanged (1,491.7 vs 1,478.8 tok/s).

## Not supported yet

- MTP: Glimmer has none. DFlash2 is its speculative backend.
- Sliding-window KV ring reuse across pause snapshots, prefix sharing and grafts (the ring is
  refused there; `--no-prefix-reuse`, one lane and no checkpoint captures are required).
- Video. The reference samples and compresses frames in its own way; a request with a video is refused and
  told to send frames as images.
- Lossy long prefill (`--lossy-prefill-*`): refused at startup. Its scout does not pass the per-layer
  attention inputs Glimmer needs (sliding RoPE, the folded query scale).
- A faster prefill still: the cuBLAS route reaches about 200 of the card's 284 int8 TOP/s at 4,096
  columns, and materialises each weight once per chunk (see Performance).

## Frontend

Muse Glimmer is served through the `qwen3_5` frontend (`src/models/qwen3_5/frontend/`). The frontend
knows it is serving Glimmer from `FrontendOptions::architecture == Architecture::Glimmer`, the same way
Dsv4 is recognised. Model integration must set that field and copy the checkpoint's
`chat_template.jinja` into the artifact unchanged. Two things key off the files themselves instead:

- the reasoning-effort vocabulary keys off the template text ("Expected one of: low, medium, high, xhigh.");
- the tokenizer loads as the Inkling-2 pipeline (the split regex and ByteLevel setup are the same).

### Images

The template writes one `<|patch|>` for an image, in a user message or a tool result. The prompt layout replaces it
with `<|image_start|>`, one `<|patch|>` for each of the image's tokens and `<|image_end|>`. The same text typed by a
user stays text. The converter splits Meta's `processor_config.json` into the two preprocessor resources the
engine reads.

### Tokenizer

- The vocabulary has 202,048 ids. Ids from 200000 up are the 2,048 special added tokens.
- The control tokens are found by their text, and loading fails if one is missing:
  - `<|start|>` 200022 and `<|message|>` 200023;
  - `<|eom|>` 200007, which ends a message;
  - `<|eot|>` 200008, which ends a turn;
  - `<|end_of_text|>` 200001.
- The stop ids come from generation_config: `[200001, 200008]`. `<|eom|>` is not a stop.
- tokenizer.json's `TemplateProcessing` post-processor (prepend `<|begin_of_text|>`) is accepted and not
  run. The chat template writes the BOS itself, so a raw `/v1/completions` prompt gets no BOS.
- transformers 5 wrote no `added_tokens_decoder` into tokenizer_config.json. In that case the
  `added_tokens` in tokenizer.json are the whole set.
- Sampling defaults are Meta's `generation_config.json`: temperature 1.0, top_p 0.95 and top_k 64, in both
  reasoning modes. On the FP32 reference that sampler keeps more than 20 candidates at a third of positions,
  so the old cap of 20 moved it by 5% (mean total variation). Its speed cost is inside the noise: on the
  RTX 3090 with DFlash2, top_k 64 against 20 decoded the LRU prompt at 334 against 326 tok/s and short code
  at 285 against 291, with the same draft acceptance on code (eight and nine requests a side, alternated on
  one server, 2026-12-20).

### Prompt rendering

The vendored Jinja engine renders the stock template byte for byte, as transformers'
`apply_chat_template` does. That needed two engine additions in `third_party/llama-jinja`:

- the unparenthesised test argument with the `sameas` test (`x is not sameas false`);
- the `unique` filter, including `case_sensitive`.

Effort mapping:

| Request | Template's `reasoning_effort` |
| --- | --- |
| `none`, `minimal` | `low` |
| `low`, `medium`, `high`, `xhigh` | the same value |
| `max` | `xhigh` |
| thinking disabled, no effort given | `low` |
| nothing given | the template's default (`xhigh`, "Reasoning strength: 512.") |

- `Current date` comes from `strftime_now` (local time) unless `chat_template_kwargs.current_date` is set.
- Prior reasoning is always rendered. A reply passed back as `reasoning_content` + `content` renders
  exactly as it was generated, so the prefix cache hits.
- Commentary does not round-trip: the model's commentary is returned joined with the answer, and the
  template renders history content as one `to=user` message.
- Prompt layout reads the `<|start|>role ...<|message|>...<|eom|>/<|eot|>` messages for cache and
  execution boundaries.
- A prompt ending in `<|start|>assistant`, or inside an open `to=self` message, starts in reasoning.
  A continued `to=user` answer does not.

### Output

`GlimmerOutputDecoder` (`glimmer_output.h`) turns the generated tokens into channels. Every message is
`<|start|>assistant to=RECIPIENT<|message|>BODY` closed by `<|eom|>` or `<|eot|>`. Header bytes never
reach the client.

| Recipient | Goes to |
| --- | --- |
| `self` | reasoning |
| `user`, `commentary` | content |
| any other name, with tools enabled | a tool call |
| any other name, with `tool_choice: none` or no tools | content text |

- Consecutive messages on the same channel are joined by a blank line.
- A tool body (`<atem:function_calls><atem:invoke name=..><atem:parameter name=..>v</atem:parameter>`)
  becomes `tool_calls` with JSON arguments:
  - a declared string parameter keeps its raw text;
  - another declared type is parsed as JSON, and a value that does not parse is kept as a string and
    counted as a mismatch;
  - an undeclared value is JSON when it parses, else a string, as the checkpoint's `response_template` does;
  - several invokes per message, and several tool messages, are allowed.
- A tool body that does not parse is published as content text and gets a fallback reason. Causes:
  - an undeclared tool;
  - broken XML;
  - trailing text;
  - a call cut off by the output limit.
- `<|eot|>` (or `<|end_of_text|>`) ends the request. `<|eom|>` only closes a message.
- A round may cross any number of channel changes. `PublishedOutput` holds a list of deltas rather than two.

### Not supported

- **Constrained output.** JSON-schema and grammar constraints are refused. So are required or named
  `tool_choice`, `parallel_tool_calls: false` and strict tools. The grammar engine works on the
  vocabulary's text, and Glimmer's message framing is made of special tokens that have no text.
  The server's default "basic" tool protection is downgraded to free generation, with calls checked
  after parsing.
- **Thinking budget and loop guard.** Glimmer has no early-close control sequence, so neither is enforced.
- **Namespace tools.** The template renders `type: namespace` tools, but the server flattens Responses
  namespaces to `ns__fn` before the frontend sees them.

### Tests

- `ninfer_glimmer_tokenizer_test`:
  - a synthetic tokenizer;
  - the real files when `NINFER_GLIMMER_TOKENIZER_DIR` is set, checking encode, decode and chat ids
    against transformers.
- `ninfer_glimmer_chat_template_test`: 23 conversations rendered byte for byte against transformers.
- `ninfer_glimmer_output_test`:
  - channels, tool calls and fallbacks;
  - streaming in rounds;
  - stops and limits;
  - discarded previews;
  - agreement with the checkpoint's response parser.

- `ninfer_qwen3_5_frontend_test`: the image prompt, its patches against Pillow's Lanczos resize, the size limits and
  the video refusal.
- `ninfer_qwen3_5_glimmer_vision_real_test` (GPU, `NINFER_TEST_ARTIFACT` and `NINFER_GLIMMER_VISION_GOLDEN`): the
  real tower against transformers in FP32. `tools/glimmer/vision_golden.py` writes the golden directory.

The first three are host-only, `cpu`-labelled tests. Their goldens come from
`tools/glimmer/frontend_golden.py <checkpoint dir>` and are stored in `tests/fixtures/glimmer/`.
