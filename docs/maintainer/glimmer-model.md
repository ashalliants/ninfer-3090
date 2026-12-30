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
- Cost: [encode times](../performance/measurement-log.md#muse-glimmer-15-images-encode-in-40-less-time-rtx-3090-2026-12-30). The tower's matrices have their own
  tile table (`ops/linear/bf16/shapes/glimmer_vision.cu`) above 128 patches; the V100 keeps the general route. With BF16 KV, before
  the sliding KV ring, one lane kept 65,536 tokens; with two and four, vision took 1,024 tokens of the shared context.

To add the tower to an artifact, see [weight conversion](../weight-conversion.md#muse-glimmer-15-images).

## Kernels

- Linears: `ggml_q4_k` at Glimmer's shapes (`kGgmlLinearShapes`, plus `kGgmlAttentionInputShapes` and
  `kGgmlSwigluShapes` for the fused parents): the dp4a GEMV at decode, the small-T route at 2-16 columns,
  the prefill GEMM (`ggml_q4k_gemm.cu`) beyond (MMQ for the vocabulary head, not whole 128-row tiles),
  and from 768 columns cuBLAS int8 over rotated weights and activations (`w4_cublas_prefill.cu`).
- Attention: causal BF16 attention at [128, 32, 2] with an optional sliding window
  (`softmax_attention`'s D128 geometry). Full layers use the whole context; sliding layers keep their last
  2,048 tokens in a ring ([below](#the-sliding-kv-ring)).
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

The D128 attention and KV append kernels support `--kv-dtype bf16` and `--kv-dtype k8i4`.
The launcher profile uses `k8i4`, which holds 2.5 times the tokens; the engine's own default is unchanged.
Tree verification works with both. The published Glimmer figures below use BF16 unless they say otherwise.

`k8i4` stores plain INT8 keys and int4 values rotated by the normalised order-128 Hadamard transform,
which spreads a row's outliers over its groups of 32. The attention output is rotated back once: in
the merge of the split routes, and inside the prompt kernel. Since 2026-12-30 chunks wider than 256 tokens run
`prompt_k8i4_d128.cuh`: queries rounded to INT8 by groups of 64, INT8 QK, INT4 values unpacked in registers for FP16 PV, no split
and no workspace. Its quality matches the BF16 kernel's on this cache, and it is 19% faster at 79K tokens
([measurements](../performance/measurement-log.md#muse-glimmer-15-an-int8-attention-kernel-for-k8i4-prompts-rtx-3090-2026-12-30)). The V100 keeps its own routes. On this model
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
| Prefill, served (`--prefill-chunk 4096`, `k8i4` KV, Windows, 2026-12-30) | 2.90k tok/s at 4.5K, 3.02k at 16K | 3.09k tok/s at 4.1K, 2.98k at 15K, 2.43k at 79K |
| Context, launcher defaults (`k8i4` KV, Windows, 2026-12-30) | 1,048,576 tokens | 593,920 tokens |

Tree verification, against `--draft-tree off` in the same A B B A session (the chain's figures first):
chat 146.0 / 145.2 -> 162.5 / 162.3 tok/s (3.66 -> 4.16 tokens a round), code 227.7 / 225.5 -> 253.1 /
252.5, prose 171.4 / 170.2 -> 197.9 / 197.8. Over 60 greedy prompts (20 each of HumanEval, GSM8K and
MT-Bench, effort `high`, 1,024 tokens) the tree accepted 5.58 / 5.93 / 3.41 tokens a round against the
chain's 4.97 / 5.20 / 3.03, and decoded 202.4 / 208.5 / 131.3 tok/s against 187.2 / 189.2 / 118.5.
Four greedy lanes gained about 5%. The temperature-1 figures below are from before sampled requests used
the tree.

With the `k8i4` cache on native Windows (15/7 with n-gram copies, one request), the tree against the chain: greedy chat 111.5 / 109.7
against 100.4 / 102.4 tok/s, greedy answers to 28K-token prompts 128.4 / 133.5 against 113.5 / 114.9, chat at temperature 1
119.9 / 121.2 against 117.6 / 111.1. The BF16 cache's tree ran at 106.7 / 113.0 and 130.2 / 130.2 on the two greedy sets, so
`k8i4` costs no decode speed. The gain is smaller when sampling: a rejected draw is replaced from where the target likes a token
more than the drafter does, and the tree holds the drafter's favourites
([measurements](../performance/measurement-log.md#muse-glimmer-15-the-k8i4-cache-by-default-and-draft-trees-for-it-and-for-sampled-requests-rtx-3090-2026-12-30)).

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

Since 2026-12-30 that route is about 8% faster with the same bits ([measurements](../performance/measurement-log.md#muse-glimmer-15-faster-prompts-and-more-context-from-the-q4_k-prefill-route-rtx-3090-2026-12-30)).
The unpack and activation passes pick their block size by K, and the epilogues store four rows a thread. Gate/up runs
`w4_cublas_swiglu_launch` with `round_halves`: SwiGLU in the epilogue over both halves rounded to BF16, exactly what `silu_mul`
over the stored plane gives. `linear_swiglu`'s workspace holds the gate/up plane only for widths below 768, where it was
the largest prefill buffer; that freed 15K tokens of `k8i4` context under DFlash2.

Use the 1 GiB headroom without DFlash2. With the default 256 MiB, `--fit-context` sizes the KV pool to
168,960 tokens and fills the card. Under WSL (and on Windows) the driver's per-process budget sits about
1 GiB below the card, so allocations past it move to system RAM, and prefill measured 265 tok/s, a
quarter of its speed. The Qwen3.8 dense models never fill the card this way, because their context
ceiling is reached first. (Measured with BF16 before the sliding KV ring, when every layer kept the whole context.)

### The sliding KV ring

39 of the 52 layers read only the last 2,048 tokens. Their KV is a ring of pages (`state/sliding_kv_ring.h`) instead of
pages that grow with the context, so a token costs 13 layers' KV: 5.3 KB with `k8i4`, 13 KB with BF16. dnllln proposed it in
[#886](https://github.com/ashalliants/ninfer-3090/pull/886).

- **The ring is part of the StateImage slot,** the per-conversation state that checkpoints copy. So prompt reuse, branches,
  pauses, the Host cache and the context store carry it. A Host copy holds only the pages the window needs: 33 a layer, about
  34 MB in all with `k8i4`.
- **Its size** is every page that `window - 1 + pass` tokens can touch, where `pass` is the widest forward pass: 97 pages with
  4,096-token chunks, about 99 MB a slot. A chunk can start inside a page, which takes one page more than the token count alone.
- **The attention kernels are unchanged.** They see a paged cache whose block table repeats the slot's pages.
- **It turns itself on** when all the slots' rings are smaller than those layers' KV for the full context, on one GPU
  with one KV format for all layers. Otherwise, as in a small context or with eight lanes at 32,768 tokens, the paged cache is used.
- Same output, bit for bit ([measurements](../performance/measurement-log.md#muse-glimmer-15-262144-tokens-with-drafting-rtx-3090-2026-12-30)).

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
- The pool is one context shared by every lane, so the fitted context (155,648 tokens at 4 lanes with
  DFlash2 and `k8i4`) is the sum of the live requests' KV.
- Batched graphs needed the attention input's split to be a kernel (`ggml_attn_input_split.cu`):
  graph updates cannot retarget the 2D strided copies that did it before.
  `ninfer_ggml_fused_parents_test` captures the projection twice and checks that the update succeeds.

Recommended command lines:

```
ninfer-serve glimmer15.ninfer --kv-dtype bf16 --max-context 65536 --kv-capacity 65536 --prefill-chunk 4096 \
    --spec dflash2 --draft-tokens 15 --adaptive-draft-tokens 7 --ngram-draft-tokens 15
ninfer-serve glimmer15.ninfer --kv-dtype k8i4 --max-context 1048576 --fit-context 32768 --vram-headroom-mib 1024 \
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

## Not supported yet

- MTP: Glimmer has none. DFlash2 is its speculative backend.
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

### Constrained output

A constrained request compiles one grammar for the whole reply, message frame included (`glimmer_grammar.h`), so a
single matcher follows the reasoning, the headers and the answer, and a speculative round may cross between them.

- **Control tokens in a text grammar.** `<|start|>`, `<|message|>` and `<|eom|>` have no text, so the grammar's
  vocabulary gives each a marker beginning with the byte `0xFF`. UTF-8 never contains that byte, so no text rule can
  match a marker; only the frame's rules name them. Ordinary tokens holding the byte are forbidden, and a request's
  GBNF `Token(...)`/`ExcludeToken(...)` cannot select a marked token. `<|eot|>` is the grammar's EOS.
- **What a reply may be**, after any number of `to=self` messages of free text:

  | Request | Then |
  | --- | --- |
  | JSON, grammar, choice or regex | one `to=user` message holding the constrained answer |
  | the same with JSON, tools active | that answer, or calls; no `to=commentary` update, which would be published in `content` beside the JSON |
  | required or named tool | calls |
  | strict tools, or `parallel_tool_calls: false`, with `auto` | a free `to=user` answer, or calls; `to=commentary` updates may come first |

- **Calls** are one `<atem:invoke>` per message, as the template asks. A strict tool's arguments follow its schema
  through XGrammar's `glimmer_xml` format: strings raw, everything else JSON, in declaration order.
- **A continued answer** is constrained from the start of its text; it cannot be continued with a required call.
- The server's default "basic" tool protection stays free generation, with calls checked after parsing. Beside a JSON
  answer there is no free form: one grammar has to tell the answer from a call, so calls follow the declared shape
  (`tool_grammar.cpp` does the same for the Qwen format).
- A constrained row verifies the drafter's chain, not a [tree](dflash.md#tree-verification).

`ninfer_glimmer_constraints_test` covers this through the Frontend, on the host.

### Not supported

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
