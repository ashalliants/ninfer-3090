# KV value centring

`rk8v4` and `rk4v4` store attention values as signed int4 over 32-value groups (absmax / 7). A
Qwen3.5-family model's values carry a large fixed offset per channel. On Qwen3.8-27B the per-layer
mean holds 33% and 77% of the value energy in the last two attention layers. Each group spends its
15 levels covering that offset as well as the spread around it.

Value centring subtracts a fixed, calibrated mean `mu[layer][kv_head][d]` from the values before they
are stored, and adds it back to the attention output. The softmax weights of each query row sum to
one, so the result is exact in real arithmetic:

```
sum_j p_j (v_j - mu) + mu = sum_j p_j v_j
```

On the Qwen models the residual is stored rotated (Inkling-2 stores it as it is), as `H (v - mu)` with `H` the normalised order-256 Hadamard transform,
and the output is mapped back by `H` before `mu` is added. `H` is linear and its own inverse, so this
is exact too. It spreads each row's outliers over its int4 groups, whose scale is their largest value.

Only the rounding changes: the cache stores the smaller, flatter residual. Nothing depends on the request,
so cached prefixes, checkpoints and the context store work as before (see "Persistence" below).

The idea comes from Diff4Diff (arXiv 2611.36272), which centres diffusion-transformer activations
before quantizing them. Centring the keys as well was measured and gives nothing: `rk4v4`'s keys are
already rotated (Hadamard H256) and Lloyd-Max coded against the group RMS. Keys stay as they are.

## What it costs and buys

Qwen3.8-27B, `ninfer-ppl-1m-v1 --quick`, context 4096 / stride 2048, 261,167 scored tokens, RTX
3090, 2026-12-02. The means come from the bundled calibration, which uses a different corpus (see
"Calibration"). The error is one paired standard error over 31 blocks of four overlapping windows.

| cache | uncentred | centred | change | cost vs `int8` (4.302505) |
|---|---|---|---|---|
| `rk4v4` | 4.311406 (+0.207%) | **4.308275** | -0.073% (-7.3 ± 2.1 e-4 nats/token) | +0.207% → **+0.134%** |
| `rk8v4` | 4.308870 (+0.148%) | **4.305768** | -0.072% (-7.2 ± 2.3 e-4 nats/token) | +0.148% → **+0.076%** |

That removes 35% of `rk4v4`'s quality cost and 49% of `rk8v4`'s, at the same size. Centred `rk4v4`
is now level with uncentred `rk8v4` (4.308275 against 4.308870) while still being 31% smaller.

### With the residual rotated

The table above stores `v - mu` as it is. Since 2026-12-23 the residual is rotated as well. Same model,
corpus and settings; the centred figures and `int8` reproduced to the digit before the change:

| cache | centred | centred and rotated | change | cost vs `int8` |
|---|---|---|---|---|
| `rk4v4` | 4.308275 | **4.307514** | -0.018% (-1.8 ± 2.6 e-4 nats/token) | +0.134% → **+0.116%** |
| `rk8v4` | 4.305768 | **4.305080** | -0.016% (-1.6 ± 1.9 e-4 nats/token) | +0.076% → **+0.060%** |

Perplexity alone cannot tell these apart: both changes are within one standard error. The KL divergence
from the BF16 cache can (18,423 tokens of four texts, decode window 8, 95% block bootstrap range):

| cache | centred | centred and rotated | ratio |
|---|---|---|---|
| `rk4v4` | 0.00363 | **0.00276** | 0.76 (0.68-0.85) |
| `rk8v4` | 0.00258 | **0.00160** | 0.62 (0.43-0.83) |

Rotation without centring did not help `rk4v4` (0.99 of the centred cache's KLD with rare large
shifts capped, 1.09 without), so a model without means still stores its values as they are.

Qwen3.6-35B-A3B, before the residual was rotated (not measured since), same corpus, settings and date (int8 4.364996):

| cache | uncentred | centred | change | cost vs `int8` |
|---|---|---|---|---|
| `rk4v4` | 4.380962 (+0.366%) | **4.375286** | -0.130% (-13.0 ± 4.9 e-4 nats/token) | +0.366% → **+0.236%** |
| `rk8v4` | 4.373871 (+0.203%) | **4.368886** | -0.114% (-11.4 ± 3.8 e-4 nats/token) | +0.203% → **+0.089%** |

On the 35B it removes 36% of `rk4v4`'s cost and 56% of `rk8v4`'s.

Decode speed: see "Speed" below.

Not a 3-bit enabler. A CPU proxy on dumped Q/K/V found centred 3-bit keys still 3.3x worse than
plain 4-bit ones (attention-output error), so this does not open a narrower format.

## How it runs

- `execution/value_centring.{h,cpp}`: the means file, the bundled table, the device vectors and
  the calibration capture.
- `TextContext::attention_core` (`execution/text.cpp`) is the only place text-layer values reach
  the cache during a forward. On a centred layer it runs `ops::rotate_values` (add `-mu`, then
  rotate) on the BF16 values, then the unchanged causal attention, then `ops::unrotate_output`
  (rotate, then add `+mu`) on the output. That is two small launches per attention layer, captured
  in CUDA graphs like everything else. No attention or append kernel knows about either step.
  - Every rk8v4/rk4v4 attention route reads the new tokens' values back from what it stored
    (fused append in small-T, `kv_cache_append_batch_launch` then the cache in the prompt route).
    So the output is exactly the attention of the stored values, mapped back.
  - The +mu is added before the output gate (`sigmoid(gate) * a`). Adding it after the gate would
    be wrong.
- Graft install (`program/storage/graft_checkpoint.cpp`) appends a graft file's raw values to the
  text cache. On a centred layer it runs `rotate_values` first.
- The MTP layer's own cache, and DFlash's draft cache, are not centred: they have no means and
  their own attention.
- Only rk8v4 and rk4v4 layers are centred (`centres_values`). A per-layer mix
  (`--kv-dtype rk4v4x12,int8x4`) centres just its rk layers. `bf16`, `int8`, `fp8`, `nvfp4` and
  `k8v4` are untouched. `nvfp4` and `k8v4` also have 4-bit value planes and would probably gain too,
  but that is not measured, so they stay off.
- Qwen3.5-family artifacts and Inkling-2 (see "Inkling-2" below). On Qwen4-exp and DSV4, `auto`
  and `off` do nothing, and a means file or `--write-kv-value-means` is refused at startup
  (`normalize_engine_options`). Inkling-2 takes a means file but refuses the capture.
- One device only. The device vectors live on the first GPU, so with `--devices` "auto" quietly
  leaves centring off, and an explicit means file is refused.

## Options

- `--kv-value-means auto|off|FILE` (serve, CLI, `ninfer-perplexity`; `EngineOptions::kv_value_means`).
  - `auto`, the default, uses the means bundled for the artifact's model name
    (`InstanceInfo::name`; Inkling-2 asks for `inkling2-mini`). It does nothing for a model without
    them.
  - `off` stores values as they are.
  - A path loads a means file, which must match the model's attention geometry.
- `ninfer-perplexity --write-kv-value-means FILE` (`EngineOptions::kv_value_means_capture`) is the
  calibration step.
  - It averages every full-attention layer's values over all scored tokens, uncentred, in FP64 on
    the host.
  - It rewrites the file after every window.
  - It copies each layer's values to the host synchronously, so it is a tool, not a serving path.

Startup logs `KV value centring: 16 attention layers, means bundled qwen3.8-27b` as a note. The
memory summary carries the source and the layer count. `ninfer-perplexity` records the means
digest in `report.json` (`execution.kv_value_means`).

## Persistence

A centred cache stores `v - mu`. Its images must never be read by an engine with other means, or
with none. `LoadSummary::kv_value_means_digest` (FNV-1a over the geometry and the FP32 means) goes
into the context-store binding as a `kv-value-means` line (`runtime/engine/context_store_binding.h`):
- Images written with other means, or with none, are misses.
- The digest ends in `-h256`, the basis, so images from before the rotation are misses too.
- Uncentred engines keep their old binding unchanged, so turning this on does not invalidate their
  stores.
- In-process prefix reuse and the host tier need no fingerprint: the means are fixed for the
  process.

## The means file

32-byte header, then the means:

| offset | bytes | field |
|---|---|---|
| 0 | 8 | `NKVMEAN1` |
| 8 | 4 | full-attention layers (u32 LE) |
| 12 | 4 | KV heads |
| 16 | 4 | head dim |
| 20 | 4 | zero (flags) |
| 24 | 8 | tokens averaged over (u64 LE, informational) |
| 32 | 4 × layers × heads × dim | FP32 means, `[layer][kv_head][d]` |

A wrong size, magic, flag or non-finite value is refused (`parse_value_means`).

## Calibration

The means are a population statistic of the model, not of a request.

The bundled files are calibrated on `eval/corpora/perplexity-heldout-2026-09`:
- all 12 streams, six domains (English and Chinese Wikipedia, arXiv, GitHub code, this repo's code,
  synthetic chat);
- about 786K tokens.

That corpus is disjoint from `ninfer-ppl-1m-v1`, which every figure above is scored on.

```
ninfer-perplexity <model.ninfer> --corpus eval/corpora/perplexity-heldout-2026-09/manifest.json \
  --context 4096 --stride 4095 --kv-dtype bf16 \
  --write-kv-value-means src/models/qwen3_5/data/kv_value_means/<model-name>.kvmeans
```

About ten minutes on an RTX 3090 for the 27B.

How much text the means need, from the 2026-12-02 probe (rk4v4, values centred):

| means from | change vs uncentred |
|---|---|
| ~34K tokens over six domains | -4.3 ± 2.4 e-4 nats/token |
| 2K tokens of English Wikipedia | -7.9 ± 2.2 e-4 |
| 4K tokens of GitHub code | +0.7 ± 3.5 e-4 (nothing) |
| ~786K tokens, all of the held-out corpus (bundled) | -7.3 ± 2.1 e-4 |

The early layers' means move a lot from one text to another, and code alone is a poor sample. A
broad multi-domain corpus is the safe choice.

The means of a model do not depend on its weight quantization in any way that matters. The
`qwen3.8-27b` file was calibrated on the local Q4/Q5 artifact and serves every artifact of that name
(the 3090, upstream and nvfp4 conversions).

## Bundled means

`src/models/qwen3_5/data/kv_value_means/<model-name>.kvmeans`. Each file is embedded by
`execution_sources.cmake` and listed in `bundled_value_means`.

| model name | calibrated on | rk4v4 uncentred → centred (vs int8) |
|---|---|---|
| `qwen3.8-27b` | local `qwen3_8_27b.ninfer` | +0.207% → +0.116% (+0.134% before rotation) |
| `qwen3.6-35b-a3b` | local `qwen3_6_35b_a3b.ninfer` | +0.366% → +0.236% |
| `inkling2-mini` | local `inkling2-mini-q8.ninfer` (8 global visits; see "Inkling-2") | KLD vs FP16 rings: `rk4v4` 6.18e-3 → 6.05e-3, `rk8v4` 4.67e-3 → 4.02e-3 |

Other Qwen3.5-family models (Bonsai, Qwen3.6-27B, Qwen3.5-122B) have no means yet, so `auto` leaves
them uncentred.

To add a model:
1. Run the calibration above on the model.
2. Add the file and its `ninfer_embed_file` line.
3. Add its entry to `bundled_value_means`.
4. Measure rk4v4 uncentred vs centred against int8 on `--quick`, and add the row here. Ship it only
   if centring helps.

## Inkling-2

Inkling-2-Mini's opt-in low-bit global rings (`--kv-dtype rk8v4 | rk4v4`, see
[the Inkling-2 doc](inkling2-model.md#low-bit-global-kv-rings-opt-in)) store unit-RMS values as int4
per 32, the same coding as above. Its 8 global visits' values carry a smaller offset than the 27B's:
the mean holds 25.0% of the value energy at the first global visit (layer 5), 15-16% at the six
middle ones and 8.1% at the last.

**Where the mean comes back.** Inkling-2's attention has a learned sink, so a row's weights over the
keys sum to `s = 1 - p_sink`, not 1, and adding `mu` to the output would be wrong. The low-bit
kernels instead add `mu * s`:

```
sum_j p_j (v_j - mu) + s * mu = sum_j p_j v_j
```

- The append (`head_norms_fp32`, `KvAppend::value_mean`) subtracts `mu` before `lowbit_store`.
- `relative_bias_sink_attention(..., value_mean)` carries the keys' weight (the softmax sum without
  the sink's term) beside each accumulator and adds `mu` times it before the divide: in the single
  block, in each split part of the group kernel (the parts combine linearly, so the splits merge as
  before) and in the tensor-core prefill. It is refused on FP16 and FP32 rings.
- `tests/ops/test_inkling2_fp32_ops.cpp` checks every route centred (`k8v4` and `k4v4`, single block,
  split decode, split chunks, tensor cores) against the FP64 oracle on the decoded values plus `mu`,
  at the same error as uncentred.

**Options.** `auto` centres `rk8v4` and `rk4v4` with the bundled `inkling2-mini` means; `off` and
the other forms (`fp16`, `fp32`, `int8`) are untouched. A means file needs `rk8v4` or `rk4v4` and is
refused otherwise before the load; it must be 8 layers (the global visits, in visit order) x 8 KV
heads x 128. `--write-kv-value-means` is refused: Inkling-2 has no causal scoring engine. Inkling-2
has no context store, and its prefix pool lives in the process, so the means need no binding there;
the digest is still reported in the load summary.

**What it buys.** KLD(FP16 rings || low-bit rings), real coded rings, teacher-forced in chunks of
256 (`ninfer_inkling2_golden_test`, `NINFER_INKLING2_KVQ_KLD`), RTX 3090, 2026-12-03. Two held-out
texts of 23,774 and 24,105 tokens (the first 20 KB of files `00` and `01` of every
`ninfer-ppl-1m-v1` domain); the means come from a third (the first 12 KB of each of the 12
`perplexity-heldout-2026-09` streams, 41,879 tokens). The ratio's 95% interval is a bootstrap over
256-token blocks.

| `--kv-dtype` | KLD mean, uncentred → centred | ratio (95% CI) | blocks better | p99 | top-1 agrees |
|---|---|---|---|---|---|
| `rk8v4` | 4.670e-3 → **4.020e-3** | **0.861** (0.791-0.920) | 138 / 188 | 5.37e-2 → 4.90e-2 | 97.39 / 97.66% → 97.69 / 97.72% |
| `rk4v4` | 6.181e-3 → **6.052e-3** | 0.979 (0.943-1.019) | 124 / 188 | 7.16e-2 → 6.90e-2 | 97.01 / 97.02% → 97.06 / 97.33% |

(top-1 per text.) `rk8v4` loses 14% of its KLD. `rk4v4` gains about 2%, inside the noise of this
sample on its own, but its median, p99 and top-1 all move the same way, and the simulated coding
(`k4v4@mean`, the same arithmetic into FP16 rings) gave 0.960 (0.923-0.997) on the same texts. Its
4-bit keys, which centring does not touch, are most of `rk4v4`'s error. Shipped on for both, as on
the Qwen models.

**Speed.** No measurable cost: one FMA per output dimension, once per call (or per split part).
`ninfer_inkling2_golden_test` decode bench (`NINFER_INKLING2_DECODE_BENCH`, `NINFER_INKLING2_KVQ=k4v4:real`,
FP16 sliding rings, TC prefill in chunks of 2048, 64 graph decode steps; `NINFER_INKLING2_KV_MEANS` for the
centred arm), RTX 3090, 2026-12-03, off on on off in one GPU-lock hold per context; nvidia-smi sampled
every second showed the usual power cap and one second of software thermal slowdown (in the last 102,400
run, an `off` one):

| context | decode off (runs 1, 4) | decode centred (runs 2, 3) | prefill off | prefill centred |
|---|---|---|---|---|
| 102,400 | 70.85 / 70.29 tok/s | 70.61 / 70.71 tok/s | 1459 / 1452 tok/s | 1461 / 1458 tok/s |
| 204,800 | 56.07 / 55.92 tok/s | 56.05 / 55.66 tok/s | 1018 / 1031 tok/s | 1037 / 1032 tok/s |

**Calibration.** The bundled file comes from the KLD harness:

```
NINFER_INKLING2_KVQ_KLD=<scoring ids> NINFER_INKLING2_KVQ_MEANS=<calibration ids> \
NINFER_INKLING2_KVQ_MEANS_WRITE=src/models/qwen3_5/data/kv_value_means/inkling2-mini.kvmeans \
NINFER_INKLING2_KVQ_VARIANTS="k8v4:real;k8v4:real@mean" ninfer_tests ninfer_inkling2_golden_test
```

The means are the global visits' values in an FP32-ring program over the calibration text.
`NINFER_INKLING2_TOKENIZE='<text file>;<ids file>'` (`ninfer_inkling2_frontend_test`) writes a
text's token ids, and `NINFER_INKLING2_KVQ_DUMP=<tsv>` the per-token KLD of each variant.

## Speed

No measurable decode cost. Qwen3.8-27B on an RTX 3090 (2026-12-02), `ninfer` CLI, `--kv-dtype rk4v4
--prefill-cublas`, greedy, 1,024 new tokens from a 40-token essay prompt, `off` and `auto`
alternated, no thermal throttling sampled:

| decode | `off` | `auto` |
|---|---|---|
| plain, three pairs | 48.3 / 49.8 / 50.0 tok/s | 49.3 / 49.9 / 49.9 tok/s |
| MTP3 + draft head, two pairs | 92.6 / 93.0 tok/s | 95.0 / 95.0 tok/s |

The plain pairs differ by +2.1%, +0.2% and -0.2%: within the run-to-run spread. The MTP pairs are 2%
faster centred, but the greedy text differs between the arms and centred drafting accepted slightly
more (45.3% against 43.6% in the first pair). That is a different text, not a faster step, so no
speed gain is claimed. A third MTP pair was lost when the run was stopped.

The two extra launches per attention layer (32 per token on the 27B) are small elementwise kernels
inside the decode CUDA graph.

Rotating the residual (2026-12-23) adds no measurable cost either. Same model and card, `ninfer-serve`,
`rk4v4`, greedy, centred against centred and rotated, alternated in one GPU-lock hold per row:

| | centred | centred and rotated |
|---|---|---|
| four requests at once, no drafting, total | 176.3 / 176.1 tok/s | 175.6 / 176.0 tok/s |
| 32 prompts, four at a time, DFlash2, total | 209.9 / 209.9 tok/s | 208.9 / 209.4 tok/s |
| prefill, 6,420 tokens | 2,661 / 2,665 tok/s | 2,661 / 2,666 tok/s |

DFlash2 accepted 35.3% of its drafts before and 35.6% after. Texts differ between the two, so a few
prompts are not enough to compare drafting speed: one set of four came out 5% slower, every time.
One of the rotated 32-prompt runs had one sample of software thermal slowdown.
