# KV-cache formats

The KV cache is the memory a conversation takes up on the card. A smaller format fits a longer conversation, at a small
cost in accuracy. The launchers already pick a good one, so read this only if you want to tune it.

## Choosing a KV format

All seven SM86 KV formats, measured on Qwen3.8-27B (this fork's 3090 conversion). Size and
perplexity are what most people weigh; the decode column is the one that surprises, because the
smallest formats are not the fastest.

| KV profile | Bytes/token | KV at 2,048 tokens | Perplexity | vs `bf16` | Decode at 32K depth |
|---|---:|---:|---:|---:|---:|
| `bf16` | 65,536 | 128.00 MiB | 4.302517 | — | 44.03 tok/s |
| `int8` | 33,792 | 66.00 MiB | **4.302505** | −0.0003% | 45.91 tok/s |
| `fp8` | 33,024 | 64.50 MiB | 4.302770 | +0.0059% | 39.92 tok/s |
| `rk8v4` | 26,112 | 51.00 MiB | 4.308870 | +0.148% | **46.29 tok/s** |
| `k8v4` | 25,728 | 50.25 MiB | 4.307089 | +0.106% | 36.22 tok/s |
| `nvfp4` | 18,432 | 36.00 MiB | 4.312298 | +0.227% | 39.33 tok/s |
| `rk4v4` | **17,920** | **35.00 MiB** | 4.311406 | +0.207% | 45.64 tok/s |

Measured 2026-10-24 in one session on an RTX 3090 at its stock 350 W under Linux. Perplexity is
`ninfer-perplexity` on the fixed `ninfer-ppl-1m-v1` corpus, `--quick`, context/stride 4096/2048,
261,167 scored tokens — the same corpus and window for every row. Decode is `ninfer_bench -pg
32768,128`: 128 timed steps on top of a 32,768-token prefill, no speculation, the mean of three
repetitions after a warm-up. Attention re-reads the whole cache each step, so a format's cost only
shows at depth. The [fit calculator](https://ashalliants.github.io/ninfer-3090/config-calculator.html)
has the 4K and 16K points and the same sweep for the 35B-A3B, Bonsai and Qwen3.6-27B.

**Which to use:**

- **`int8`** is the quality default. Its perplexity is indistinguishable from `bf16` — within
  0.00002, below this harness's own reproducibility — and it has the flattest decode curve on the
  27B (−4.5% from 4K to 32K).
- **`rk4v4`** is what the launchers use, for context: 31% smaller than `rk8v4` at nearly the same
  decode and prefill speed, for +0.12% perplexity over `int8` (+0.21% before
  [KV value centring](maintainer/kv-value-centring.md), on by default since 2026-12). It is the format that reaches the
  native 262,144-token context on the 27B, even alongside MTP3 and the draft head.
- **`rk8v4`** is the fastest format at a 32K cache on both the 27B (46.3 tok/s) and the 35B
  (187.6 tok/s), 23% smaller than `int8`, for +0.06% perplexity with value centring (+0.15%
  without).
- **`nvfp4`** is superseded by `rk4v4`, which is 3% smaller, scores better, and decodes 16% faster
  at 32K on both models.
- **`fp8`** scores within 0.006% of `bf16`, better than any smaller format, but costs 26% more KV
  than `rk8v4` and 14% of its decode speed at 32K.
- **`k8v4`** is 1.5% smaller than `rk8v4` with slightly better perplexity, but has the worst falloff
  measured: −23% from 4K to 32K on both models.

**With speculation the gap stays small.** With MTP3 and the draft head (`ninfer_bench -pg P,128`,
same session), `int8` decodes 157.7 tok/s after a 4K prompt against 154.0 on `rk8v4` and 153.0 on
`rk4v4`, and all three are level after 32K (143.3-145.0 tok/s). Pick the format for context and
quality; under speculation it moves decode speed by 3% at most.

NVFP4 A4 and FP8 A8 *weight and activation* kernels are a separate axis and need Blackwell; see
[Current limits](features.md#current-limits).

### RotorQuant (`rk8v4`)

Keys keep the rotated INT8 group-64 encoding; values are stored as signed 4-bit codes, two per byte,
over a **group-32** scale. Values use a finer group than keys because four bits resolve a group to
only 15 levels, so a single outlier would otherwise set the quantization step for 64 neighbours.
Halving the value group to 32 costs one extra FP16 scale per 64 dimensions and **halves the
perplexity penalty**, from +0.146% to +0.082% (both without value centring), without costing any context at the automatic-sizing
boundary — but recovers only about 15% of the acceptance loss, because acceptance turns on exact
token agreement rather than mean error. The cache append stores the values it is given. On Qwen3.8-27B and
Qwen3.6-35B-A3B, [KV value centring](maintainer/kv-value-centring.md) (on by default) first
subtracts a calibrated mean and rotates what is left, and undoes both on the attention output. With
centring off, or on a model without means, values are stored as they are and nothing is undone.

### Lloyd-Max 4-bit keys (`rk4v4`)

`rk4v4` keeps `rk8v4`'s value plane and halves its keys: each rotated key dimension is a 4-bit
index into the 16-level Lloyd-Max quantizer for a Gaussian, with one FP16 scale per 64 dimensions.
That is the TurboQuant idea (rotate, then snap each coordinate to a fixed non-uniform codebook)
without its 1-bit residual stage, which measured no better.

Each codebook level is stored as a fixed INT8 code, so an expanded key is an ordinary rotated INT8
key and attention keeps `rk8v4`'s INT8 tensor-core QK path unchanged. Both attention kernels load
the packed keys into registers ahead of use and expand them with byte permutes straight into the
existing INT8 key tile, which adds no shared memory; that is what keeps it off the slow path the
`nvfp4` and `k8v4` kernels take (see [TODO.md](../TODO.md), "KV decode falloff").

Measured together on one RTX 3090 (stock 350 W, Linux), Qwen3.8-27B, this fork's 3090 conversion, 2026-10-24:

| KV profile | Bytes/token | Perplexity | vs `int8` | Decode 4K / 16K / 32K | Prefill at 32K |
|---|---:|---:|---:|---|---:|
| `int8` | 33,792 | 4.302505 | — | 48.1 / 46.8 / 45.9 tok/s | 1,610 tok/s |
| `rk8v4` | 26,112 | 4.308870 | +0.148% | 49.3 / 47.7 / 46.3 tok/s | 1,608 tok/s |
| **`rk4v4`** | **17,920** | 4.311406 | +0.207% | 49.1 / 47.3 / 45.6 tok/s | 1,597 tok/s |
| `nvfp4` | 18,432 | 4.312298 | +0.228% | 47.3 / 43.2 / 39.3 tok/s | 941 tok/s |

Perplexity is `ninfer-perplexity --quick` on `ninfer-ppl-1m-v1` (4096/2048). Decode is
`ninfer_bench -pg P,128`, no speculation, the mean of three repetitions after a warm-up; prefill is
the same runs' 32,768-token prompt on the default route. `rk4v4` decodes within 1.5% of `rk8v4` at
every depth and prefills within 1%. Qwen3.6-35B-A3B, same protocol: `rk4v4` decodes at 97-98% of
`rk8v4` (182.9 against 187.6 tok/s at 32K) and 16% faster than `nvfp4` (157.5). Across the attention
op benchmark's 18 decode/verify shapes it is at a geometric mean of 1.001x `rk8v4`'s time and 2-3x
faster than `nvfp4` at 32K.

**Context on Qwen3.8-27B**, measured with `--kv-capacity auto` and the standard 1 GiB headroom with a
desktop running (1.8 GiB in use):

| One request | `int8` | `rk8v4` | `rk4v4` |
|---|---:|---:|---:|
| no speculation | 171,648 tokens | 228,032 tokens | **262,144** (native maximum; 1.75 GiB still free) |
| MTP3 + draft head | — | 182,336 tokens | **262,144** (native maximum) |
| KV payload at 131,072 tokens | — | 3.19 GiB | **2.19 GiB** |

For a shared pool serving several lanes, the same memory holds 1.46x as many `rk4v4` tokens as
`rk8v4` tokens.

### Per-layer mixes (`--kv-dtype rk4v4x12,int8x4`, opt-in)

The 27B keeps its whole KV cache in 16 full-attention layers, and they are not equally sensitive:
on Qwen3.8-27B the last four carry half of `rk4v4`'s perplexity penalty and the first four none of it.
`--kv-dtype` also takes a per-layer spec, runs of `FORMATxCOUNT` over those layers in model order,
mixing `int8`, `rk8v4` and `rk4v4` (the MTP layer stays `int8`), so the bytes go where they buy the
most. It is opt-in and lossy like its members; nothing defaults to it.

Measured on a Tesla V100 at 200 W (2026-11-23), `ninfer-perplexity` on the held-out corpus, `--quick`,
context/stride 65,536/32,768 (391,000 tokens, 6 domains); ΔNLL is the paired per-domain difference
from `int8` in millinats, with its standard error over the domains. These figures predate
[KV value centring](maintainer/kv-value-centring.md), which now applies to a mix's `rk` layers by
default (`--kv-value-means off` reproduces them); they have not been re-measured with it:

| KV | Bytes/token | Perplexity | ΔNLL vs `int8` |
|---|---:|---:|---:|
| `int8` | 33,792 | 4.16760 | — |
| **`rk4v4x4,int8x12`** | **29,824** | 4.16706 | −0.13 (se 0.36) |
| `rk4v4x4,int8x4,rk4v4x4,int8x4` | 25,856 | 4.17029 | +0.65 (se 0.32) |
| `rk8v4` | 26,112 | 4.17761 | +2.41 (se 0.73) |
| **`rk4v4x12,int8x4`** | **21,888** | 4.17463 | +1.69 (se 0.47) |
| `rk4v4` | 17,920 | 4.18245 | +3.56 (se 0.58) |

- **`rk4v4x4,int8x12`** is `int8` within noise in 12% fewer bytes.
- **`rk4v4x12,int8x4`** halves `rk4v4`'s penalty for 22% more bytes, and beats `rk8v4` in 16% fewer.
- `rk4v4x4,int8x4,rk4v4x4,int8x4` has `rk8v4`'s size at a quarter of its penalty.

Speed on the V100 through `ninfer-serve` with MTP3 (the V100 router's 27B flags, two interleaved
runs per format, which agreed within 0.1%): `rk4v4x12,int8x4` decodes 3% faster than `rk4v4` at 40K
and 162K (43.5 / 20.9 against 42.2 / 20.3 tok/s) and prefills a 162K prompt 18% faster; `rk4v4x4,int8x12`
decodes like `int8` at 40K (48.4 against 47.9 tok/s) and 5% slower at 162K (24.4 against 25.7), and
prefills 30% slower at 40K. The 12 short chats are level (62.7-63.7 tok/s). The RTX 3090 has not been
measured with a mix; its sizes are the same, so a mix trades context for perplexity there. Details
in [quality-trade-experiments.md](maintainer/quality-trade-experiments.md#per-layer-kv-precision---kv-dtype-mixes).

### Qwen4 models

Qwen3.8-Flash-Next, Qwen4-35B-A3B and Qwen4-27B take `int8` (what the launchers use), `rk8v4` or
`rk4v4`. Builds for the Tesla V100 (`sm_70`) take `int8` only and refuse the other two at startup.
These models keep a small search index beside the KV cache, which stays the same size in every format:

| KV | Bytes per token and attention layer, index included | vs `int8` |
|---|---:|---:|
| `int8` | 1,120 | — |
| `rk8v4` | 880 | −21% |
| `rk4v4` | 624 | −44% |

(Two KV heads, as on Qwen4-35B-A3B.) Saved conversations in the context cache shrink with the format
too. **The effect on answer quality has not been measured**, so both 4-bit formats are opt-in here.
[KV value centring](maintainer/kv-value-centring.md) and per-layer mixes don't apply to these models.

One attention call on an RTX 3090 (2027-01-01, `ninfer_qsa_bench` at a 32,768-token cache, 24 query and 2
KV heads, median of 60; an Op measurement, not a model speed):

| Tokens in the call | `int8` | `rk8v4` | `rk4v4` |
|---|---:|---:|---:|
| 1 | 21.5-23.6 us | 20.5 us | 19.5-20.5 us |
| 4 | 55-56 us | 54 us | 38 us |
| 8 | 89-90 us | 88-89 us | 62-63 us |
| 1,024 | 1.79-1.80 ms | 1.69-1.71 ms | 1.68 ms |
