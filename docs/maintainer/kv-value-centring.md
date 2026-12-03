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

Only the rounding changes: the cache stores the smaller residual. Nothing depends on the request,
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

Qwen3.6-35B-A3B, same corpus, settings and date (int8 4.364996):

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
  the cache during a forward. On a centred layer it runs `ops::add_bias(-mu)` on the BF16 values,
  then the unchanged causal attention, then `ops::add_bias(+mu)` on the output. That is two
  elementwise launches per attention layer, captured in CUDA graphs like everything else.
  - Every rk8v4/rk4v4 attention route reads the new tokens' values back from what it stored
    (fused append in small-T, `kv_cache_append_batch_launch` then the cache in the prompt route).
    So the output is exactly the attention of the stored values, plus `mu`.
  - The +mu is added before the output gate (`sigmoid(gate) * a`). Adding it after the gate would
    be wrong.
- Graft install (`program/storage/graft_checkpoint.cpp`) appends a graft file's raw values to the
  text cache. On a centred layer it subtracts `mu` first.
- The MTP layer's own cache, and DFlash's draft cache, are not centred: they have no means and
  their own attention.
- Only rk8v4 and rk4v4 layers are centred (`centres_values`). A per-layer mix
  (`--kv-dtype rk4v4x12,int8x4`) centres just its rk layers. `bf16`, `int8`, `fp8`, `nvfp4` and
  `k8v4` are untouched. `nvfp4` and `k8v4` also have 4-bit value planes and would probably gain too,
  but that is not measured, so they stay off.
- Qwen3.5-family artifacts only. On Qwen4-exp, Inkling-2 and DSV4, `auto` and `off` do nothing, and
  a means file or `--write-kv-value-means` is refused at startup (`normalize_engine_options`).
- One device only. The device vectors live on the first GPU, so with `--devices` "auto" quietly
  leaves centring off, and an explicit means file is refused.

## Options

- `--kv-value-means auto|off|FILE` (serve, CLI, `ninfer-perplexity`; `EngineOptions::kv_value_means`).
  - `auto`, the default, uses the means bundled for the artifact's model name
    (`InstanceInfo::name`). It does nothing for a model without them.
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
| `qwen3.8-27b` | local `qwen3_8_27b.ninfer` | +0.207% → +0.134% |
| `qwen3.6-35b-a3b` | local `qwen3_6_35b_a3b.ninfer` | +0.366% → +0.236% |

Other Qwen3.5-family models (Bonsai, Qwen3.6-27B, Qwen3.5-122B) have no means yet, so `auto` leaves
them uncentred.

To add a model:
1. Run the calibration above on the model.
2. Add the file and its `ninfer_embed_file` line.
3. Add its entry to `bundled_value_means`.
4. Measure rk4v4 uncentred vs centred against int8 on `--quick`, and add the row here. Ship it only
   if centring helps.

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
