# KV transform

An optional, calibrated change of basis around the `rk4v4` cache. The cache keeps its size, its format and its
attention kernels; the 4-bit rounding error does less damage. It is off unless a transform file is given:

```
ninfer-serve qwen3_8_27b.ninfer --kv-dtype rk4v4 --kv-value-means qwen3.8-27b.kvbasis
```

The file takes the place of [value centring](kv-value-centring.md), so it is passed through the same option. It is for
one GPU and a cache that is `rk4v4` in every layer; anything else is refused at startup.

## What it does

Per layer and KV head, with 256 x 256 matrices `K` and `V` and the calibrated means `mu_k` and `mu_v`:

```
k' = K (k - mu_k)      v' = V (v - mu_v)      q' = K^-T q      a = V^-1 a' + mu_v
```

`q'.k' = q.k - q.mu_k`. The last term is the same for every key a query sees, so the softmax drops it, and attention
over the stored rows is exact apart from rounding. Value centring is the special case `K = I`, `V = H`.

`K` is chosen so that equal rounding noise in every stored coordinate harms the layer's output least. With `C` the
covariance of the keys, `M` the second moment of the queries weighted by how much each head's output matters, and
`V diag(l) V^T` the eigendecomposition of `M^1/2 C M^1/2`:

```
K = H diag(l^-1/4) V^T M^1/2        H: the normalised order-256 Hadamard transform
```

The values use the same formula, with the metric of the output projection and the gate. The query's and key's
matrices also hold an `H` that cancels the one inside the `rk4v4` kernels.

## Where it lives

- `execution/kv_transform.{h,cpp}`: the file (`NKVBASE1`, 33.8 MB for the 27B), its checks and the device copy.
- `ops/head_basis.h`: `x = A x + c` per KV head on tensor cores. Query, key and value go in one launch, because
  launches cost more than the arithmetic on a one-token step.
- `TextContext::attention_core` maps the inputs and the output. Installing a graft maps its rows as well.
- The context-store binding holds the file's digest, so sessions stored under another setting are misses.

## Quality

Qwen3.8-27B, 2027-01-02. KLD against a BF16 cache at the same positions, decode window 8, on eight 32K coding-agent
sessions, second half scored. Only tokens the assistant wrote count (51,725): a chat-tuned model cannot predict user
and tool text, so those positions say nothing. Ranges are 95% block bootstraps.

| Sessions | `rk4v4` today | with the transform | ratio |
|---|--:|--:|--:|
| four used to choose between calibrations | 0.00361 | 0.00291 | 0.81 (0.76-0.86) |
| four held back until the choice was made | 0.00245 | 0.00212 | 0.86 (0.82-0.92) |
| all eight | 0.00292 | 0.00244 | 0.84 (0.80-0.87) |

The ratio is below 1 in each session: 0.78 to 0.92. **Perplexity does not show a clear gain**: +0.06% over the BF16
cache with the transform and +0.14% without, which is too close to separate. The bar set before measuring was a ratio of
0.70, which this misses; it is offered because it costs no memory and little speed. The session logs are private, so
these figures cannot be reproduced from the repository.

## Speed

RTX 3090, `ninfer_bench`, no speculation, runs alternated with today's `rk4v4`:

| Workload | Decode | Prefill |
|---|--:|--:|
| one user, 256 tokens (four pairs) | 48.68 to 48.21 tok/s (-1.0%) | |
| one user, 61,440-token prompt (two pairs) | 45.59 to 45.36 (-0.5%) | 1,385 to 1,383 (-0.2%) |
| four users, 24,576 tokens each (two pairs) | -0.4% | 1,566 to 1,560 (-0.4%) |

With MTP a prototype's rounds took 27.1 ms, against 27.0 and 27.1 ms. Do not compare MTP tokens per second between
caches: the texts diverge, and the acceptance with them. Not measured: other cards, DFlash2.

## Calibration

The 27B's file was fitted on the held-out corpus (393,216 tokens of code, chat, encyclopaedia and papers) in 32K
windows. Keys are rotated by position, so a fit on short windows misses the slow rotations. Attention depends only on
relative positions, so the key and query moments are averaged over positions up to 131,072. A fit on 4K windows
scored 0.92 where this one scored 0.81.

The capture hook and scripts are on the branch `exp/kv-weighted-codec`, in `tools/experiments/kv_basis`, with what
was tried and dropped: smaller formats, and Muse Glimmer's `k8i4` (0.89 in simulation, not built).
