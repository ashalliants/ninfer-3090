# DSpine draft head (Qwen3.8-27B): port status and hand-off

Status as of 2026-12-01: **works end to end, measured, and not faster than DFlash2 on a 3090**
(ties at K=7, loses at wider blocks; see "Findings"). This is a draft PR so the work survives;
read "Findings" and "What to do next" before touching anything. Default recommendation: close it
unless you have a card or workload where verify is cheaper than the draft.

## What this is

[Tencent's DSpine](https://arxiv.org/abs/2609.36173) is a 5-layer block drafter, like our DFlash2
head, with one change: after every draft layer each block position receives a gated message from
the position before it (the "code bridge"), so a block's guesses fit together. Tencent publishes a
head for Qwen3.8-27B: `tencent/Qwen3.8-27B-DSpine-b16` (Apache-2.0, 4.05 GB BF16, block 16).
It was proposed after a Reddit post claiming 160 vs 105 tok/s over DFlash2 on one RTX PRO 4500.
That baseline was a weak llama.cpp stack; ours already does 121-137 tok/s chat on a 3090.

Reference code: <https://github.com/Tencent/DSpine>. The clean standalone forward is
`dspine_mlx/dspine_mlx/model.py` and `bridge.py`; the serving kernels are
`sglang_dspine/kernels/dspine.py` and `sglang_dspine/runtime/worker.py`.

## How it fits the engine

DSpine rides the **`dflash2` component slot** (`--spec dflash2`), selected by the artifact's draft
architecture `DSpineDraftModel`. No new backend, flag or enum. An artifact holds one of the two heads.

| | DFlash2 | DSpine |
|---|---|---|
| Layer mixing | dynamic grouped convolutions | bridge write after every layer |
| Attention inside the block | non-causal | causal (a block prefix equals a shorter block) |
| Window / draft ring | 2048 (40 MiB per state image) | 8192 (~160 MiB) |
| Target layers tapped | 5,19,33,47,61 | 1,16,31,46,61 |
| Block | K up to 15 | 16 (K=15) |
| Proposal | unary top-16 + predecessor/successor codebooks | unary top-16 + serial transition walk (TG/TSV tables) |

Backbone tensors have the same shapes as DFlash2's, so the loader, `context_kv_materialize`, the
Q8 recipe and the speculative round plumbing are shared.

### The bridge, per layer `l` (all BF16 between steps, FP32 inside; mirrors `bridge.py`)

```
raw      = residual stream after attention + MLP            [H=5120, columns]
rms      = sqrt(max(mean(raw^2), tiny));  normalized = bf16(raw / (rms + eps))
code     = sqrt(C) * proj / (|proj| + eps)   proj = read_l @ normalized      (C = 1024)
           anchor column (block position 0): sqrt(C) * codebook[anchor_token]
q,s,v    = gate @ code, predecessor_gate @ code, prev @ code                  (R = 512 each)
message  = 0 at the anchor, else bf16(sigmoid(q[c] + s[c-1] + bias) * v[c-1])
out      = raw + rms * (write_l @ message)   on non-anchor columns
next in  = rmsnorm(out) * next layer's input_layernorm   (the final norm after layer 5)
```

### The proposal walk (replaces `candidate_selector_path`)

Candidates are the target head's top-16 on the final hidden. For mask position `i` with sender
token `j` (the anchor for `i=1`, else the token chosen for `i-1`) and candidate `k`:

```
m_j     = bf16(sigmoid(q[i] + TSV[j][:R] + bias) * TSV[j][R:])
edge[k] = unary[k] + (rms[i] / soft_scale[i]) * dot(TG[cand_k], m_j - message_soft[i])
```

`TG[v] = bf16(bf16(lm_head[v] * final_norm) @ W_last)` and
`TSV[v] = bf16(bf16(sqrt(C) * codebook[v]) @ [G_p; A]^T)` are vocabulary tables Tencent's worker
builds at startup. We build them once at conversion (`tools/convert/dspine_tables.py`) from the
target's BF16 head and store them in the artifact (+0.76 GB, plus the 0.5 GB codebook).
Greedy picks the lowest-rank maximum; temperature > 0 draws from the softmax of `edge/T` with the
same counter RNG and retained `q` as DFlash2, so lossless rejection sampling is unchanged.
This is algebraically Tencent's "exact sender" refinement with the per-row norm denominator held at
the draft's own value (the argmax is identical; the sampled distribution's temperature differs
slightly). **Unverified against Tencent's code token for token** (see below).

## What changed in this PR

- `include/ninfer/ops/dspine_bridge.h`, `src/ops/dspine_bridge/dspine_bridge.cu`: skinny BF16 GEMM
  (`dspine_linear`, plain SIMT, K%256==0, T<=128), `dspine_read_normalize`, `dspine_code`,
  `dspine_message`, `dspine_write`, `dspine_selector`. Test: `tests/ops/test_dspine_bridge.cpp`.
- `sliding_window_attention`: new `causal_query_block` argument (default false) and window 8192.
  Test: `tests/ops/test_sliding_window_causal.cpp`.
- `context_kv_materialize`: ring capacity 2048 or 8192 (the kernel masked with a hard-coded 2047).
  Prompts wider than one call's 2048 columns are appended in pieces
  (`append_dflash2_context_pieces` in `execution/draft.cpp`).
- Q8 linear shape `[5120, 4096]` (the head's attention output; no fused add exists for it, so the
  schedule is projection + `residual_add`). Selection copied from the neighbouring `[5120, 4608]`.
- Engine: `DSpineConfig` / `DSpineWeights` / `DSpineParameters`, loader bindings
  (`dflash2/bridge/...`), `run_dspine_backbone` in `execution/draft.cpp`, startup workspace planning.
- Tooling: `tools.convert.dspine_tables`, converter support for the `DSpineDraftModel`
  architecture, `--only-component` and the `dspine_head` recipe, and
  `tools.artifact.add_component --replace` (swap a drafter into an existing artifact without
  re-reading the text weights).

## Building an artifact (the path used for every number below)

```powershell
# 1. Tencent's head plus the target's config/tokenizer and the shard holding lm_head.weight (18 of 18)
hf download tencent/Qwen3.8-27B-DSpine-b16 --local-dir DSPINE
hf download Qwen/Qwen3.8-27B --include "*.json" --include "*.txt" --include "*.jinja" --local-dir QWEN
hf download Qwen/Qwen3.8-27B model-00018-of-00018.safetensors --local-dir QWEN
# 2. the two vocabulary tables (GPU; take the GPU lock)
python -m tools.convert.dspine_tables --draft DSPINE --target QWEN --out PREPARED
# 3. the head alone as a donor artifact (text weights are not read; 20 s)
python -m tools.convert --model QWEN --recipe dspine_head --components text,dflash2 `
  --source dflash2=PREPARED --only-component dflash2 --out donor.ninfer --device cuda
# 4. swap it into a copy of the production 27B artifact
python -m tools.artifact.add_component models/qwen3_8_27b.ninfer donor.ninfer out.ninfer `
  --component dflash2 --replace
```

Run it with the usual flags (`--spec dflash2 --draft-tokens N --lm-head-draft --kv-dtype rk4v4`).
A/B with `tools/bench/run_chat_decode.py --arm name=SERVE;model=ARTIFACT` (interleaved, reports
acceptance and tokens per round). Everything takes the GPU lock (`CLAUDE.md`).

## Findings (RTX 3090, 12 chat/code prompts, 256 tokens, greedy, rk4v4, **no n-gram copying**)

| head | K | tokens/round | decode tok/s |
|---|---|---|---|
| DFlash2 | 7 | 3.69 | 123-128 |
| DSpine | 7 | 3.55 | 117-118 |
| DSpine | 11 | 3.88 | 104 |
| DSpine | 15 | 3.88 | 101 |

- At its native 16-wide block DSpine accepts ~5% more tokens per round than DFlash2 on chat/code
  prompts (Tencent's own 27B chat figure is +9%; their gains are larger on code, +17-22%).
- A DSpine round costs ~39 ms at K=15 against ~29 ms for DFlash2 K=7. At K=7 the head itself is only
  ~1 ms slower, so the bridge kernels are not the problem; the extra ~10 ms looks like the target
  verifying 16 columns instead of 8. **This is inferred from round times, not profiled.**
### Code-only prompts with `--ngram-draft-tokens 15` (production C1 setting), 12 prompts, 384 tokens, 2 reps interleaved

| head | K | tokens/round | decode tok/s (rep 0 / rep 1) |
|---|---|---|---|
| DFlash2 | 7 | 5.18 | 176.9 / 174.1 |
| DSpine | 7 | 5.39 | 175.7 / 173.9 |
| DSpine | 11 | 6.22 | 164.6 / 164.9 |
| DSpine | 15 | 6.40 | 161.7 / 162.3 |

- DSpine accepts more per round (+4% at K=7, +24% at K=15) but every extra column costs more
  verify time than it earns: K=7 ties DFlash2, wider blocks lose 6-8%. On this workload the
  throughput optimum is the narrowest block, where DSpine has no advantage.

**Verdict (2026-12-01): not worth shipping on a 3090 for the 27B.** No configuration measured beats
DFlash2. It could only win where verify is cheap relative to the draft (a card with spare
compute, or large batch) or on traces much more predictable than these prompts (Tencent's agent
tasks). Neither was tested.

- Not measured: agent traces, concurrency > 1, temperature > 0, long context, other cards.

## Known gaps and risks

- **Not checked token for token against Tencent's reference.** Acceptance in the expected range is
  the only evidence the forward is right. A real check: dump target features for one prompt, run
  `dspine_mlx` / the PyTorch worker on them, compare the draft ids from the same context.
- `dspine_linear` is a plain SIMT kernel; it was not tuned or profiled. The bridge moves ~80 MB of
  weights per round (about 0.1 ms at memory speed).
- VRAM: +~1.3 GB (codebook, TG, TSV) and a 4x larger draft ring. 262K-context fit on 24 GB is unmeasured.
- The Q8 `[5120,4096]` shape reuses another shape's tile selection untested at its edge widths; the
  Q8 linear and context-materializer test suites were not re-run after these changes.
- V100 / sm_70 not tried (the GEMM is plain CUDA but untested there).
- Sampling: the distribution differs slightly from Tencent's (see above); lossless by construction.
- `ninfer_dspine_bridge_test` and `ninfer_sliding_window_causal_test` were run as STANDALONE
  executables locally; they are registered normally in the PR (the bundle was not built here).
- No docs/performance.md, README or model-card changes: the speed rule in CLAUDE.md applies only if
  this ships as faster, and it is not.

## What to do next

1. (Done, see above: no win on code prompts with n-gram copying.) Worth redoing only on real agent
   traces, at concurrency > 1, or on a card where verify is cheaper.
2. Profile a DSpine round (nsys; `nsys launch` stays attached to the server, run it as its own
   process) and split draft time from verify time at K=15.
3. If verify width is the cost, a narrower block (K=7..11) with the better acceptance per position is
   the lever; adaptive draft windows (`draft_window_policy.h`) already pick K per request.
4. Only then tune `dspine_linear` or fuse the bridge kernels, and consider other targets
   (35B-A3B / Inkling would need their own DSpine heads; none are published).
