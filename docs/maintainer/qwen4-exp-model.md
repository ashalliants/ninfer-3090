# Qwen3.8-Flash-Next (`qwen4exp`) model

The mathematics, instance config and logical parameters of the qwen4exp model as NInfer runs it
from the ISTA DASLab GSQ-RCO IQ2_XS GGUF. The composition is lifted from Infernix (`a3edb450`,
`src/models/qwen4_exp`, Apache-2.0); the weights stay the GGUF's GGML blocks. Status and the staged
plan are in [flash-next-plan.md](flash-next-plan.md); formats in [tensor-formats.md](tensor-formats.md).

The model runs through the Program and Engine (one to eight lanes) and `ninfer-serve`; the whole forward is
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

## Qwen4 instances (dense 27B, 35B-A3B)

The same `qwen4exp` architecture also loads the Qwen4 open-weight models. Qwen4-35B-A3B runs from
Unsloth's Q8_0 GGUF (see [Qwen4-35B-A3B from Unsloth's Q8_0 GGUF](#qwen4-35b-a3b-from-unsloths-q8_0-gguf)).
The 27B's geometry below is still the pre-release assumption. Every value is read from the GGUF
metadata (nothing below is a constant in the engine), and the synthetic geometries in
`tests/convert/qwen4_exp_synthetic.py` are the one place that spells them out.

| Quantity | Qwen4-27B | Qwen4-35B-A3B |
|---|---|---|
| Hidden H, streams S, hyper-connection rank | 5120, 4, 640 (320 is also reported; read from `hyper_connection.low_rank`) | 2048, 4, 256 |
| Blocks | 64: 3 GDN + 1 QSA per 4 | 40: 3 GDN + 1 QSA per 4 |
| GDN | 16 key / 48 value heads of 128 | 16 key / 32 value heads of 128 (Qwen3.6-35B-A3B's; not stated by the leaked config) |
| QSA | 24 query / 4 KV heads of 256, rotary 64, indexer 4 x 128, ratio 4, budget 2048 tokens (512 blocks) | 16 query / 2 KV heads of 256, rotary 64 (partial 0.25), indexer 4 x 128, ratio 4, budget 2048 tokens |
| Feed-forward | dense SwiGLU, intermediate 14336 (`feed_forward_length`) | 256 experts (intermediate 512), top 8, shared expert 512 |
| PLE | none | one layer (its 1-indexed id from `ple.layers`), embedding 2048, n-gram 3, 8 heads per order |
| RoPE | plain (no `rope.dimension_sections`), theta 1e7 | plain, theta 1e7 |
| Vocabulary | 248,320 | 248,320 |

What differs from Flash-Next, and where:

- **Feed-forward kind.** `TextConfig` holds exactly one of `moe` and `dense`. A dense block runs
  `ffn/gate`, `ffn/up` (GGML), SiLU-mul, `ffn/down` (GGML) where the MoE ran; its LoRA site is
  `mlp.down_proj` (`ffn_down`; the routed model's is `mlp.shared_expert.down_proj`). The dense MTP
  drafter's SwiGLU is BF16 (`mtp.layers.0.mlp.{gate,up,down}_proj`). A dense model has no expert
  banks, so the Program builds no expert residency, cache, staging, stream or CPU miss service, and
  startup refuses the expert-only options (`--partial-ram-residency`, `--cpu-verify-misses`,
  `--prefill-cpu-share`, `--shared-expert-stream`, `--moe-*`, `--expert-cache-mib`,
  `--expert-state`, and `--vision`, whose encoder borrows expert-cache frames).
- **No PLE layer.** `TextConfig::ple` is empty: no n-gram volume, hash, PLE state section or
  `ple_conv_commit`; the `--ngram-*` options are refused and the converter writes no volume.
- **Head counts and widths.** The QSA attention kernels are instantiated for (24, 2), (24, 4) and
  (16, 2) query/KV heads (`kQsaHeadPairs`). The GGML registry (`ggml_shapes.h`) holds the Qwen4
  projections at K 5120, 6144 and 14336 (27B) and 2048, 4096 and 512 (35B-A3B); the decode chains
  compile K 512, 2048 and 14336 too, and the GGML head serves K 2048, 2560 and 5120. Pairs other
  than Flash-Next's run as two linears (`linear_pair_ggml_supported`), bit for bit the same.
  BF16 projections without a tuned table (the hyper-connection mixers at S*H 20480, GDN a/b, the
  indexer, the drafter) take the generic BF16 route (`shapes/generic.cu`), which also serves
  `linear_columnwise` for any shape. The composed hyper-connection mixer serves H up to 6144. The
  fused BF16 mixer serves S = 4 with H = 2560 or 2048: at H = 2048 K1a takes 13 rows a CTA and K1b
  26 features a CTA. The int8 mixer and the fused read serve H = 2560 and 2048 (K1b's
  features a CTA stay 32, one A8 group, so H = 2048 runs 64 CTAs); Qwen4-35B-A3B makes the int8 copies by
  default on sm_80+ when the expert cache keeps 95% of the experts beside them (Program constructor).
- **Formats.** The dense projections must be in a registered linear format: IQ4_XS, IQ3_S, Q4_K,
  Q5_K, Q6_K or Q8_0 (IQ4_NL and Q2_0 for the shared-expert down). There is no linear route for
  IQ2_*, IQ3_XXS or IQ1_M, so an "IQ2" or "IQ3_XXS" mix may use those types only for routed
  experts, in a pair an expert record holds (`GGML_RECORD_FORMATS`: IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS,
  IQ3_S or IQ4_XS gate/up with a Q2_0 or IQ4_NL down, and a few all-IQ2/IQ1 pairs). The 27B, being
  dense, therefore needs at least IQ3_S for its projections: an IQ2 27B needs IQ2 linear kernels first.

### Making a GGUF from the Hugging Face checkpoint

llama.cpp's `convert_hf_to_gguf.py` writes the BF16 GGUF; `llama-quantize` then sets the mix. Keep
the precision-critical control tensors (`BF16_PARAMETERS` in `tools/convert/qwen4_exp.py`) BF16 and
the dense projections in a registered format, for example:

```bash
# Qwen4-27B (dense): IQ3_S projections, IQ4_XS embedding, Q6_K head; controls BF16.
llama-quantize --token-embedding-type iq4_xs --output-tensor-type q6_k \
  --tensor-type 'hc_.*=bf16' --tensor-type 'output_hc_.*=bf16' --tensor-type 'ssm_(alpha|beta)=bf16' \
  --tensor-type 'indexer\..*_proj=bf16' --tensor-type 'ffn_down=q4_k' --tensor-type 'attn_(k|v)=q6_k' \
  Qwen4-27B-BF16.gguf Qwen4-27B-IQ3_S.gguf IQ3_S

# Qwen4-35B-A3B (routed): IQ2_S expert gate/up with IQ4_NL downs (the ggml_rec_iq2_s_iq4_nl record;
# use iq3_s for the IQ3 mix), dense parts IQ4_XS, controls BF16.
llama-quantize --token-embedding-type iq4_xs --output-tensor-type q6_k \\
  --tensor-type 'hc_.*=bf16' --tensor-type 'output_hc_.*=bf16' --tensor-type 'ssm_(alpha|beta)=bf16' \\
  --tensor-type 'ffn_gate_inp.*=bf16' --tensor-type 'ple_(key|value)=bf16' --tensor-type 'indexer\\..*_proj=bf16' \\
  --tensor-type 'ffn_(gate|up)_exps=iq2_s' --tensor-type 'ffn_down_exps=iq4_nl' \\
  --tensor-type 'attn_.*=iq4_xs' --tensor-type 'ffn_.*_shexp=iq4_xs' --tensor-type 'ssm_out=iq4_xs' \\
  Qwen4-35B-A3B-BF16.gguf Qwen4-35B-A3B-IQ2_S.gguf IQ2_S
```

These command lines are untested. llama.cpp's support for the architecture (its tensor names and
which tensors it keeps F32) has to be checked against the release. For the 35B-A3B, converting Unsloth's
published Q8_0 GGUF (below) needs no requantization.
The converter refuses a dense projection, head or embedding in a format with no engine route, naming
the tensor, so a wrong mix fails at conversion, not at load.

### Qwen4-35B-A3B from Unsloth's UD-Q4_K_XL GGUF (RTX 3090)

The same recipe converts Unsloth's `UD-Q4_K_XL` (36 GB in two files). Its routed experts are Q4_K, Q5_K and
Q6_K, which the Q8_0 build did not need, so this build added the K-quant expert records and the one-off
embedding rewrite below. The published artifact is
[WarlaxZ/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090](https://huggingface.co/WarlaxZ/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090)
(`scripts/download-model.sh qwen4-35b-a3b-q4-k-xl`); the [model card](../../model-cards/Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090/README.md)
has the files, hashes and measurements.

- **Expert records.** Per layer, gate/up and down are one of Q4_K+Q5_K, Q5_K+Q6_K or Q4_K+Q6_K, and the drafter's bank
  is Q5_K+Q5_K (`ggml_rec_q4_k_q5_k`, `ggml_rec_q5_k_q6_k`, `ggml_rec_q4_k_q6_k`, `ggml_rec_q5_k_q5_k`). They are
  built for the [E, 2048, 512] narrow route only; the wide route does not take them.
- **Exact arithmetic.** A Q4_K or Q5_K value is `c*m*w - o` (scale, 6-bit sub-block multiplier, code, and the
  sub-block's minimum), which `src/ops/common/canonical_ggml.h` adds as step 4b: after the integer dot product,
  `partial = fma(-(o*d_s), float(S_s), partial)` with `S_s` the exact sum of the 32 activation codes. Q6_K needs no
  offset. The GPU kernels (`expert_decode.cuh`, `moe_layer.cu`), the scalar CPU decoder and the AVX2 one run
  this identically, so a CPU-served miss equals a GPU-served one bit for bit
  (`ninfer_offloaded_moe_qwen4_test`, `ninfer_offloaded_moe_cpu_test`).
- **Token embedding.** Unsloth stores it as IQ4_NL, which the embedding gather does not take. The converter
  stores it as Q8_0 with the same values (`iq4_nl_as_q8_0`: the block scale stays and the codebook entries become
  the int8 values), 0.25 GB larger. The loader also takes a Q5_K embedding and a Q5_K drafter bank.
- **Converting.** Read from disk, not over HTTP: a single stream from WSL measured 0.3 MB/s on 2026-12-04, where
  Windows `curl.exe` with 24 parallel range requests reached 6-16 MB/s. The conversion took 55-84 s from
  local files and wrote a 25.3 GB artifact and an 11.7 GB n-gram volume (the model is bound to its own volume).
- **Serving on WSL.** `RLIMIT_MEMLOCK` is 64 MB there and the server refuses to start; raise it for the server's
  process only (`sudo prlimit --memlock=unlimited:unlimited --pid <shell>`). `--moe-gate-up-registers` was
  refused by this model until 2026-12-07; it now serves the [256, 2048, 512] experts and is on by default,
  with `--moe-precast-input` (see "Round cost on the RTX 3090" under the DFlash2 drafter).
- **Measured on the RTX 3090** (315 W, 32,768 context, 600 greedy tokens, median of three; throttle reasons
  sampled only at the end of each run, so not yet validated as thermal-clean): MTP with 2 drafts
  210.8 tok/s over code, story, thinking, Chinese and French, against 202.0 for 3 and 193.6 for 4 (5 and 7 not re-measured). The drafter scores the tokenizer-derived 90,068-token list by default (`--mtp-draft-vocab auto`; 144 MiB of VRAM); with the full head it was 200.3, 187.7, 174.3, 162.6 and 143.8 for 2, 3, 4, 5 and 7 drafts. One flag at a time on top of that: `--mtp-staged-drafts` 200.1, `--cpu-verify-misses` 196.3, `--moe-fused-route` 199.6, `--ngram-prefetch` 197.9 (each against the 200.3 full-head baseline, so none helps); `--hot-embedding-rows` is refused (needs an IQ4_XS or Q6_K embedding).
  (Before the in-place K-quant expert decode, which skips the shared-memory staging of the expert rows: 190.4, and 177.6, 166.2, 155.8, 138.1.)
  Two drafts won on every prompt. Prefill, long contexts, two lanes and quality (perplexity, benchmarks) were not
  measured, and `tests/convert/qwen4_exp_verify.py` was not run on this file.
- **DFlash2 beside MTP on the RTX 3090** (2026-12-06, v0.24.0's `ninfer-serve`, the same UD-Q4_K_XL artifact, 315 W, 32,768
  context, one request, 600 tokens, `predicted_per_second`, median of three, A B B A with two server starts per arm,
  throttle reasons sampled every 5 s through the run: power cap and idle only). `--spec dflash2 --draft-model DIR
  --draft-tokens 7 --draft-min-p 0.5` with every other flag as for MTP2. New prompts (code, story, a word problem, a
  maths sum, Chinese, French), so the MTP2 column is this sitting's own, 206.2 against the table above's 210.8.
  Greedy, MTP2 -> DFlash2: code 206.6 -> 202.7, story 187.5 -> 178.5, word problem 234.3 -> **312.9**, maths 224.3 ->
  **271.7**, Chinese 193.0 -> 192.8, French 209.6 -> **231.2**; mean of the five (no maths) 206.2 -> **223.6** (+8.4%).
  Temperature 0.6, seed 7: 199.6 -> **218.0** (+9.2%), with code and story 4-5% slower. Greedy answers were
  byte-identical on all six prompts in all four passes. The drafter costs about 0.75 GiB: 7,324 experts cached
  (71.5%) against 7,671 (74.9%) with 17.4 GiB free. A first run of the same A/B timed whole requests instead of
  using the server's figure and had one thermal-bit throttle sample near the end of an MTP2 pass; it agreed in
  direction (DFlash2 about +5% on the same mean) and is not quoted. Not measured: long contexts, prefill, quality, draft
  counts other than 7. `download-model.sh qwen4-35b-a3b-q4-k-xl` does not fetch the drafter yet.

### Qwen4-35B-A3B from Unsloth's other mixes (UD-IQ2_S to UD-Q6_K_XL)

The same recipe takes twelve more of Unsloth's quants of `unsloth/Qwen4-35B-A3B-GGUF`. Each picks a (gate/up, down)
pair per layer, and their downs are IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K or Q6_K, so this added ten expert records.
The pairs below were read from the published GGUF headers (2026-12-06). "Drafter" is the NextN block's bank,
which has one type throughout.

| Quant | Layer pairs (gate/up + down) | Drafter |
|---|---|---|
| UD-IQ2_S | IQ2_S+IQ3_XXS, IQ2_S+IQ3_S, IQ3_XXS+IQ3_S | Q4_K |
| UD-IQ2_M | IQ2_S+IQ3_XXS, IQ3_XXS+IQ3_S | Q4_K |
| UD-Q2_K_XL | IQ3_XXS+IQ3_S, IQ3_XXS+IQ4_XS | Q4_K |
| UD-IQ3_XXS, UD-IQ3_S | IQ3_XXS+IQ3_S, IQ3_S+IQ4_XS, IQ4_XS+Q4_K | Q4_K |
| UD-Q3_K_XL | IQ3_S+Q4_K, IQ4_XS+Q4_K | Q4_K |
| UD-IQ4_XS | IQ4_XS+Q4_K | Q5_K |
| UD-IQ4_NL | IQ4_XS+Q4_K, Q4_K+Q5_K | Q5_K |
| UD-Q4_K_S | IQ4_XS+Q5_K, Q4_K+Q5_K | Q5_K |
| UD-Q4_K_M | IQ4_XS+Q5_K, Q4_K+Q5_K, Q5_K+Q6_K | Q5_K |
| UD-Q6_K | Q5_K+Q6_K, Q6_K+Q6_K | Q8_0 |
| UD-Q6_K_XL | Q6_K+Q6_K | Q8_0 |

- **Expert records.** `ggml_rec_iq2_s_iq3_xxs`, `ggml_rec_iq2_s_iq3_s`, `ggml_rec_iq3_xxs_iq3_s`,
  `ggml_rec_iq3_xxs_iq4_xs`, `ggml_rec_iq3_s_iq4_xs`, `ggml_rec_iq3_s_q4_k`, `ggml_rec_iq4_xs_q4_k`,
  `ggml_rec_q4_k_q4_k`, `ggml_rec_iq4_xs_q5_k` and `ggml_rec_q6_k_q6_k`. The loader also takes a Q4_K or Q6_K drafter
  bank. Like the UD-Q4_K_XL records, they run on the [E, 2048, 512] narrow route only. The down kernel reads
  every format by 32-value sub-block, so a 512-value down row is two blocks of any of these types. The gate/up
  decoders were already there; Q6_K gate/up is new on that route. The CPU route (scalar and AVX2) decodes
  every format already, so a CPU-served miss equals the GPU bit for bit (`ninfer_offloaded_moe_qwen4_test`,
  `ninfer_offloaded_moe_cpu_test`). sm_70's FP16 tensor-core prefill kernels (`expert_hmma_sm70.cu`) do not take
  these pairs: a wide call of these layers runs the canonical narrow kernels instead. The RTX 3090 build reads a
  Q4_K down in place, like the other K-quants; its IQ3 and IQ4_XS downs are staged.
- **UD-IQ4_XS, measured on the RTX 3090** (2026-12-07, commit `11546b67`; first measured 2026-12-06 at
  `7cba05c`, figures below). Converted from the real GGUF with no
  converter change in 76 s on the CPU: a 20.9 GB model (863 objects) and an 11.7 GB n-gram volume, which differs from
  UD-Q4_K_XL's only in its volume id (shard 2, the engram, is byte-identical between the two quants). Every routed
  expert fits in VRAM (10,239 frames; 9,974 beside the DFlash2 drafter), so it serves without reading experts from
  host RAM. A B B A, two server starts per arm, median of three, 315 W, throttle sampled through the run (power cap
  and idle only), five-prompt greedy means on 2026-12-07 with `--moe-gate-up-registers`: **171.4 tok/s without
  drafts, 248.6 with MTP2, 269.3 with DFlash2 beside MTP** (276.6 over six prompts with maths). On code: 172.1,
  246.1 and 244.8. The day before, without that night's two kernel changes (see "Round cost on the RTX 3090"),
  the same means were 159.9, 231.0 and 241.5. In that sitting the int8 hyper-connection mixers, on by default
  here because the expert cache keeps 95% of the experts beside them, accounted for +10% without drafts, +11%
  with MTP2 and +5% with DFlash2 (`--no-hc-int8`: 145.0, 208.9, 229.6). Holding the n-gram volume in RAM with
  `--ngram-ram-mib auto --ngram-flag-wait` added 1.8% with DFlash2 in another sitting. Against other engines:
  [docs/performance.md](../performance/measurement-log.md#qwen4-35b-a3b-against-other-engines-reported-rtx-3090-figures-2026-12-06).
  Not measured: quality (perplexity, KL divergence, tasks), prefill, long contexts.
- **The rest not measured.** No speed, quality or end-to-end serve has been run on the other quants yet. Only their
  headers were checked: every one passes the converter's checks (tensor names, shapes and formats), and the
  synthetic GGUF tests convert each pair byte for byte.
- **Still refused.** UD-IQ1_S (IQ1_S gate/up), UD-IQ1_M, UD-IQ2_XXS and UD-IQ2_XS (IQ2_XS or IQ2_S downs) have
  no expert route. UD-Q5_K_S, UD-Q5_K_M and UD-Q5_K_XL store the PLE table (`per_layer_token_embd`) as Q5_1, which
  the reader does not take. UD-Q8_K_XL has BF16 shared experts and drafter experts.

### Requantizing the experts of a converted artifact

`python -m tools.convert.requant_experts BASE OUT --gate-up q5_k --down q6_k [--mtp keep|q6_k] [--imatrix FILE]
--ggml-base libggml-base.so` writes a copy of a qwen4exp artifact whose routed-expert banks are re-encoded to another
registered record (`ggml_rec_q5_k_q6_k` here); every other object, binding and component is copied byte for byte, so
the dense weights stay Q8_0, the vision tower stays, and the base's n-gram volume still applies. Each record is
decoded to FP32 and encoded by llama.cpp's own `ggml_quantize_chunk` (from its ggml-base library, CPU only),
weighted per expert by a llama.cpp importance matrix if given (Unsloth publishes one for Qwen4-35B-A3B,
`imatrix_unsloth.gguf_file`, 389 MB; it has no entry for the NextN drafter, which is then encoded unweighted).
`--sample N` encodes N experts a bank and prints the relative error, writing nothing.

The use is Qwen4-35B-A3B on a 32 GB Tesla V100: the Q8_0 experts (32.7 GiB) cannot all be resident, while Q5_K
gate/up + Q6_K down records (2.20 MiB an expert, 22.0 GiB) all fit beside the Q8_0 dense weights, both drafters,
vision and a long context, and sm_70's prefill warp kernels read both formats. Requantizing Q8_0 values costs little:
on layers 13 and 20 the result is 3.6% (gate) and 1.8% (down) relative RMS from the Q8_0 weights, against 3.8% and
1.9% for Unsloth's own UD-Q5_K_XL experts of the same layers (quantized from BF16) measured the same way. The
imatrix lowers the importance-weighted error by 3-11% a layer.

Measured on such a build (`qwen4_35b_a3b_q5k_q6k_vision.ninfer`, the router's Qwen4-35B-A3B since 2026-12-07)
against the Q8_0 vision artifact, Tesla V100 at 200 W, router flags (DFlash2 + n-gram copies, 1,048,576 context,
INT8 KV, vision), A B B A, no thermal throttling: all 10,239 expert frames resident (100% hits, against 83-92% for
Q8_0); a fresh 16.8K-token prompt TTFT 12.5 s against 15.5 s; a follow-up of +1.2K tokens 1.4 s against 3.7 s;
decode after that prompt 106-113 tok/s against 97, and 169 against 162 tok/s on code. Quality is not measured:
`ninfer-perplexity` does not score this model yet, so there is no KLD against Q8_0.

### Updated MTP weights (Qwen, 2026-12-07)

Qwen re-published Qwen4-35B-A3B's MTP weights (`Qwen/Qwen4-35B-A3B` commit `e45bb95`, "Update MTP weights
(1207)": shards 31-33 of 33). Unsloth re-published every GGUF (`unsloth/Qwen4-35B-A3B-GGUF` `400b911`; the
previous release is `85a5118`). Compared over range requests, for Q8_0 and UD-Q4_K_XL: the metadata and the
tensor tables (name, type, shape, offset) are identical, shard 2 is byte-identical (its LFS hash), and of shard 1
all 30 `blk.40.*` tensors changed (the NextN block: every norm, projection, mixer, the router, the shared expert
and the expert banks) while every other tensor sampled at its start, middle and end (881) is unchanged.

`tools.convert.graft_mtp` rewrites an artifact's 29 drafter objects in place
([weight-conversion.md](../weight-conversion.md)). It converts the drafter with `build_model(drafter_only=True)`
and the `qwen4_exp_gguf` recipe, maps the conversion's objects to the artifact's through the bindings, and refuses
any difference in objects, shapes, formats, layouts, bindings, uses, the text config or the `mtp` component. It
stages the objects on disk (little RAM), saves the old bytes and a manifest of SHA-256s, writes, and reads back:
the drafter must match, and the directory, every file header and 1 MiB of non-drafter bytes either side of each
run of drafter objects must be unchanged. The artifact id stays, so the expert-state file still applies.
Checked on the V100 box: each artifact's drafter was byte for byte the old GGUF's conversion (`--base-model`);
the Q5_K/Q6_K-expert requant's drafter is the Q8_0 build's (`requant_experts --mtp keep`); and after the graft a
conversion through the full `build_model` (every text parameter built, not `drafter_only`) produced the same 29
objects as the grafted Q8_0 artifact. Greedy answers stayed byte-identical in every run below, as they must: a
draft never changes the output.

On the Tesla V100 (200 W, no thermal throttling: every sample's throttle reasons were 0, at most 53 C) through
`ninfer-serve` (`2f78b3f5c`) with the router's flags at a 65,536-token envelope (INT8 KV, `--prefill-chunk
4096`, `--cpu-verify-misses`, staged drafts, `NINFER_SM70_TENSOR_CORES=1`), greedy, six prompts (code, prose,
Chinese, French, a word problem and returning a 140-line Python file with one rename; 512 tokens, the edit
1,200), the warm run of each, A B B A between the old and the new drafter swapped in place:

Q5_K/Q6_K-expert build (the router's), tok/s:

| | code | prose | Chinese | French | maths | edit | geometric mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| MTP2, old drafter | 157.4-157.5 | 140.4-140.5 | 132.3 | 120.5 | 150.9 | 159.6 | 142.8 |
| MTP2, new drafter | 171.6-172.0 | 151.6 | 132.1-132.2 | 129.9 | 171.8 | 175.9 | **154.3** (+8.1%) |
| MTP3, old drafter | 162.2 | 138.5 | 131.2 | 120.4 | 150.3 | 158.6 | 142.7 |
| **MTP3, new drafter** | **193.6-194.4** | **156.7-156.8** | **135.6-135.7** | **130.0** | **191.4-191.5** | **201.3-205.9** | **166.0** (+16.3%) |
| DFlash2 + MTP + copies, old | 238.4-238.5 | 159.4 | 132.0-132.2 | 124.4-124.6 | 219.0-219.1 | 334.3-334.5 | 189.1 |
| DFlash2 + MTP + copies, new | 238.9-239.1 | 161.7-161.9 | 130.4 | 128.7 | 221.6-221.9 | 334.3 | 190.7 (+0.8%) |

Acceptance at each draft position given the earlier ones were accepted (the server's `mtp:` line), pooled over
the five prompts other than the edit: MTP2 0.770 / 0.642 with the old drafter, 0.761 / **0.715** with the new;
MTP3 0.761 / 0.637 / 0.494 against 0.730 / **0.696 / 0.671**. The new drafter's later drafts hold up, so a third
draft now pays (with the old one MTP3 was no faster than MTP2). With DFlash2 beside it, MTP drafts only the rounds
DFlash2 is unsure of, at most 2, so the router's DFlash2 setup gains little.

Q8_0 build (the published one), the same conditions, tok/s:

| | code | prose | Chinese | French | maths | edit | geometric mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| MTP2, old drafter | 138.1-138.7 | 130.1-130.6 | 118.3-118.9 | 125.9-126.0 | 142.7-143.0 | 141.4-141.5 | 132.6 |
| MTP2, new drafter | 148.4-148.5 | 136.8 | 117.7-117.8 | 127.2-127.3 | 156.6 | 157.4-157.5 | **139.9** (+5.5%) |
| MTP3, old drafter | 137.1 | 128.9-129.8 | 116.4-117.8 | 124.6-124.9 | 144.8-145.0 | 140.5-141.4 | 132.0 |
| **MTP3, new drafter** | **159.7-160.4** | **141.4-141.8** | **120.6-121.3** | 125.2-125.5 | **172.0-173.2** | **179.4-180.9** | **148.4** (+12.4%) |
| DFlash2 + MTP + copies, old | 169.0-169.6 | 138.6-138.8 | 114.8-114.9 | 123.1-123.3 | 180.1-180.6 | 251.7-251.9 | 157.2 |
| DFlash2 + MTP + copies, new | 168.9-169.1 | 137.5-137.7 | 113.3-113.4 | 120.0-120.1 | 181.9-182.2 | 252.4-256.5 | 156.4 (-0.5%) |

Acceptance by position: MTP2 0.789 / 0.620 old, 0.736 / 0.702 new; MTP3 0.782 / 0.617 / 0.457 old,
0.720 / 0.676 / 0.613 new. With the new drafter MTP3 is 6.1% faster than MTP2 on the Q8_0 build and 7.6% on
the requant (with the old one it was 0.5% slower and level), so the launcher's MTP-alone default is now 3
drafts (`NINFER_DRAFT_TOKENS=2` restores two). DFlash2 + MTP, the launcher's default with the drafter, is
unchanged within noise (-0.5% and +0.8%).

MTP4 with the new drafter, against MTP3 in 3 4 4 3 order the same session: Q8_0 151.4-152.2 against 147.9
(+2.6%; code 168.2-169.2 against 159.3, edit 190.1-192.2 against 179.3, French 124.4-124.6 against 125.1), the
requant 169.7-170.3 against 165.8-166.4 (+2.4%); acceptance by position 0.714 / 0.680 / 0.614 /
0.571. MTP4 with the old drafter was not measured. The published artifacts carry the new drafter since 2026-12-07
(V100 Q8_0 revision `ba1040f`), so `NINFER_DRAFT_TOKENS=4` is the better choice with them (+2.4-2.6% above); the
launcher's default is still 3, a separate decision.

### Qwen4-35B-A3B from Unsloth's Q8_0 GGUF

The converter reads the GGUF straight from Hugging Face with HTTP range requests
(`tools/convert/sources/remote.py`), so the 60 GB source (two shards of 38.2 and 21.8 GB) never
lands on disk:

```bash
python -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu \
  --model https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --out qwen4_35b_a3b_q8_0.ninfer --ngram-out qwen4_35b_a3b_q8_0.ngram
```

On the V100 box, at about 60 MB/s, this took 26 minutes. It writes a 38.6 GB artifact in two files
and a 21.8 GB engram (n-gram) volume. Keep the volume on NVMe. The tokenizer is synthesized from the
GGUF vocabulary. `--resource tokenizer.json=<Qwen's tokenizer.json>` checks it against Qwen's file;
the conversion above ran with that check, and the two were identical.

What the conversion and the engine handle for this checkpoint:

- **Q8_0 throughout.** The experts become `ggml_rec_q8_0_q8_0` records. The token embedding, the
  output head and the engram rows stay Q8_0. llama.cpp's merged tensors are split back. The NextN
  block becomes the MTP drafter, whose experts stay Q8_0 and whose matrices are read as BF16. The
  engram table's padding (512 rows) is inferred from the table.
- **A BF16 n-gram volume** (issue #771). The engram rows are Q8_0 here, from a BF16 checkpoint table.
  `tools.convert.ngram_reencode` writes a BF16 volume of the same rows under the same volume id (checking
  every row against the Q8_0 volume), and the engine adopts a volume's own row format when its row count and
  id match the artifact's `ngram_table` (`ngram_table_from_header`, `LoadPlan::adopt_ngram_volume`);
  `ple_embed` copies BF16 rows. 256-byte rows, 16 per block: a 41.0 GB volume and a 256 MiB host row cache
  (136 MiB for Q8_0). The reporter measured no decode or prefill change on a V100; not measured on the
  RTX 3090, whose artifacts have IQ4_NL volumes the tool does not re-encode
  ([weight conversion](../weight-conversion.md#a-bf16-n-gram-volume-for-the-q8_0-artifact)).
- **UD-Q8_K_XL was not picked.** Its dense projections are BF16, which run on the generic BF16 route
  and read about twice the bytes per token. Q8_0's dense projections hit the tuned Q8_0 shapes.
- **Tokenizer and template.** Qwen4 marks `<think>` and `<tool_call>` as special tokens; they are
  presented as text. Qwen4 writes `</think>` with no line breaks, so the reasoning split, the
  tool-call and JSON grammars and the thinking-budget text use the bare marker. The template knows
  only xhigh, high, low and off. The API's seven efforts map onto them: none to off, minimal and low
  to low, medium and high to high, xhigh and max to xhigh.
- **1M context.** QSA's envelope cap is 1,048,576 tokens. The block selection is a general radix
  select with a bin-overflow fallback, and its scratch is sized by the envelope. `ninfer_qsa_test`
  covers selection over 262K blocks, a small context in a 1M envelope and attention at position
  1,000,000. KV pages grow into expert-cache frames only as a chat grows, so a short chat at 1M keeps
  79.3% of the experts cached (79.6% at 262K). With one lane (`--max-concurrency 1`) that holds for
  a request that leaves `max_tokens` out as well: it is admitted with its prompt and one 4,096-token
  unit of output (at least the pool's 32,768-token base) and grows a unit at a time as it decodes
  (issue #765; `program/lazy_kv_extent.h`). Before, its output limit was the rest of the context, so
  admission backed the whole `--max-context` pool before the first token (the report measured 12 GiB
  and 43% of the expert frames at 1M on a V100). With several lanes each request still backs its whole output
  limit at admission: a growth part-way through could meet another lane's lent frames or VRAM.
- **Vision (images and video).** Unsloth's `mmproj-BF16.gguf` is the same Qwen3.5 tower as
  Flash-Next's (27 blocks of width 1152, two temporal frames, a 2 x 2 merger, no deepstack) with the
  merger projecting to 2048, so `--mmproj` converts it unchanged and the engine runs it through
  Flash-Next's vision path (`--vision`; the encode borrows expert-cache frames). Run 2026-12-04 on
  the V100: a test image, a test video (24 frames of a moving ball) and a chart image with text and
  numbers were all described correctly. Text decode is unchanged by `--vision` (A B B A, within
  noise) and it holds 10 MiB of VRAM between images; figures in [tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). `python -m tools.convert.add_mmproj BASE MMPROJ OUT` adds the
  tower to an artifact already converted, copying every base object unchanged, so the 60 GB GGUF is
  not streamed again; the vision artifact on the V100 router was made that way (39.5 GB).
  With `--partial-ram-residency` (#764: the only mode that starts on a 32 GB Windows machine, where
  Windows refused the full mode's single ~17 GiB pin with 22 GiB free) the frame pool lends nothing, so
  the encode runs in a dedicated 512 MiB device buffer instead (`kPartialVisionArenaBytes`, a fixed term
  of the device plan, so the expert cache is sized without it): the handoff at its start, held until the
  prompt's last call as a lent handoff is, the window after it. The frontend's per-image bound
  (`--vision-max-merged`) is lowered to the largest item that fits (`vision_arena_item_tokens`), so
  larger images are downscaled rather than refused. Run on an RTX 3090 (WSL, 2026-12-14) with the
  UD-IQ4_XS artifact plus Unsloth's `mmproj-BF16.gguf` grafted by `add_mmproj`: the bound is 6,641
  merged tokens (window 483 MiB and handoff 25.8 MiB at 6,592 tokens, encoded in 2.4 s); photos of
  768 x 1024 up to 5388 x 3368 were described correctly, two images of 5,936 tokens together encoded
  in one pass, and two of 10,780 tokens were refused (524 MiB needed). That refusal, and the lent-frame
  one, are `RequestError(MediaBudgetExceeded)`, so the server answers 400, not 500 (a client would
  retry a 500). The warm-up encode takes about 0.1 s on Linux.
- **CPU miss service.** The service now covers [2048, 512] experts and Q8_0, with an AVX2 decoder.
  `--cpu-verify-misses` and `--prefill-cpu-share` are accepted for this model. When every expert of a
  call is cached, the planning kernel returns at once (4.4 us instead of 13.8).
- **Decode-path kernels.** Each Q8_0 projection pair runs in one launch, and the K = 4096 projection
  reads a staged activation. The GDN control projection and gates run in fewer launches.
- **Draft head.** The MTP draft head gets an IQ4_XS copy at load. It is lossy, but only for drafts:
  the verify decides every token.
- **Narrow-call input uploads.** These copy only the start of each IO region they use.

Measured on a Tesla V100 32 GB, 200 W, 2026-12-04. Each figure is the mean of warm runs of 512 tokens
at temperature 0.6, with `--spec mtp --draft-tokens 3 --mtp-joint-acceptance --mtp-staged-drafts
--gdn-async-commit --shared-expert-stream --gdn-head-map --moe-precast-input --cpu-verify-misses
--kv-dtype int8` and a 262,144-token envelope. There was no thermal throttling.

| | story | code | Chinese | French | thinking |
|---|---:|---:|---:|---:|---:|
| First serving build, without `--cpu-verify-misses` | 72-75 | 62-63 | 65 | 63 | 56-57 |
| First serving build | 84 | 98 | 79 | 86 | 103 |
| This branch, MTP3 | 108.9 | 138.5 | 102.2 | 110.6 | **135.6** |
| **This branch, MTP2** | **109.8** | **139.4** | **103.7** | **111.8** | 133.5 |

12 greedy answers are identical before and after every kernel change in this list. At 1M context
the speed is the same, as measured with `--cpu-verify-misses`. Prefill ran at 1,140 tok/s at 251K
tokens and 842 tok/s at 840K, and a needle is found at both lengths. With the tensor-core expert kernels
(below) it runs at 1,269-1,342 tok/s at 285K, against 1,151-1,183 with them off (A B B A, 2026-12-05);
840K was not re-measured. Since 2026-12-07 the next prefill call's n-gram rows are read on a worker thread
(`start_rows_prefetch`, two pinned slots) from the start of each call rather than after its launches:
real-text prompts of 24.7K and 99K tokens prefill in 15.9 s and 61.4 s against 17.8-18.1 and 65.4-66.2
(1.55k and 1.62k tok/s, `NINFER_SM70_TENSOR_CORES=1`, chunk 1024; tables in
[tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b)). The PLE layer is layer 1, so a prompt's first call
(nothing prefetched) still waits for its rows after layer 0: ~0.7 s at a 4,096-token call on the V100
host's drive, less with `--ngram-ram-mib`.

Measured, no gain:
- reading a batched prefill call's own n-gram rows on the worker thread while its front runs
  (`advance_prefill_batch`, prototype `db545b517` on branch `ar/qwen4-batch-rows-prefetch`: one read
  for every member, started before `run_front`). The next-call prefetch above does not apply to batches,
  because their members are almost always on their last call. nsys on the V100 (2026-12-07, UD-Q4_K_XL,
  the router's batch flags, bursts of 8 x 250, 8 x 1,000 and 4 x 500 tokens, experts warm) shows how long
  the device waits for the rows before their upload: 0.01 ms a call (at most 0.02) with
  `--ngram-ram-mib auto`, at chunk 4096 and 1024, because the front's 3-28 ms of device work outlasts a
  read from RAM. With the table on the drive it waits 245 ms a call (48-409), and the prototype cut that
  to 137 ms in one run (not repeated, output not compared). It was not merged because no router entry
  batches with its table on the drive: the batch entry (UD-Q4_K_XL) holds the whole table in RAM. That
  holds only while the table fits beside the weights. On the Q8_0 build, whose experts take most of the
  RAM ledger, `auto` holds only about 36% of the table, and the Q5_K/Q6_K build about 84%, so most or some
  rows come from the drive. Revisit before batching either of those (or any build whose table does not
  fit in RAM): re-measure the wait as below, then A/B the prototype with identical batches. To
  find the wait in nsys, look for `upload_pinned_kernel`: the rows go up through a kernel that reads
  mapped pinned memory, not through a memcpy;
- 4 drafts instead of 3, which measured the same. 2 drafts edge 3 by 0.25% on the geometric mean
  in an A B B A run: faster on prose and code, slower on thinking. The router serves 2;
- streaming (evict-first) expert loads;
- one kernel for the router projection, top-k and dispatch: 36 us against about 25 us for the
  three, because the routing tail runs in one CTA after the projection's fence;
- a tree top-k in `route_column`;
- splitting the verify graph into segments.

The RTX 3090 has not run this model (NOT RUN).

### DFlash2 drafter (Qwen4-35B-A3B)

`--spec dflash2 --draft-model DIR --draft-tokens 7` drafts with RadixArk's DFlash2 release
([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), pinned at
`cb9d9b21`, 754 MiB; `download-model.sh qwen4-35b-a3b` fetches it into `qwen4-35b-a3b-dflash2/`
beside the model) **beside** MTP, not instead of it. The code is
`src/models/qwen4_exp/program/dflash2_drafter.{h,cpp}` on top of the shared `dflash2::Program`
(`src/models/dflash2/`, moved there from Inkling-2's tree; Inkling-2 keeps a thin adapter).

The release: 5 causal GQA layers (hidden 2048, 16/2 heads of 128), a 2,048-token sliding window,
blocks of 8 (the anchor and 7 mask tokens), a rank-256 selector without a softcap, taps
`target_layer_ids [19, 23, 27, 31, 35]`. It borrows the target's token embedding (no norm) and output
head, both Q8_0 here.

**The taps.** With four hyper-connection streams, "the output of layer L" is not one vector. The
drafter reads layer L + 1's **mixed attention input** (`xa`, the `attn_hc` mix of the streams that
layer L wrote). Found offline against the release with a PyTorch reference on 7 greedy replies
(2026-12-04, code at stride 8, tokens a round with 7 drafts): that tap 5.30; the summed streams 3.43;
the summed streams of the layer before 3.05; the MoE block's input 2.76; layer L's own mixed input
2.64; any one stream 1.54-2.28; the MoE block's output 1.11. With it, at stride 3: code 5.1, maths
6.3, reasoning code 6.0, chat 1.8-3.5, story 1.9 tokens a round. The forward copies those five
columns (FP32, the last 2,048 of a call) into tap buffers (`execution::DrafterTaps`) in `layer()`,
`layer_rows()` and `layer_rows_verify()`.

**Rounds.** The drafter follows the lane: it commits every position each forward call settles (a
prefill chunk, a forced call, a plain round, a verification's accepted prefix) with its token. A call
that continues another history (a restored prefix) rewinds onto what the window shares, or restarts
with an empty context there. A round drafts with DFlash2 when the drafter holds the history up to the
anchor and the row is not grammar-constrained, keeping the drafts while their **joint** probability
(the selector's, multiplied along the block) stays at least `--draft-min-p` (default 0.5). Otherwise,
MTP drafts the round as before, at most 2 drafts. A DFlash2 draft costs about 2.4 ms on the V100, so
after a round that kept no draft, DFlash2 rests for 1, 2, 4, then 8 rounds. The MTP cells stay current
through DFlash2 rounds, so the two drafters alternate freely. Verification is MTP's (the same
graphs, `--mtp-joint-acceptance`, `--cpu-verify-misses`, `--gdn-async-commit`), so the output is the
same as MTP's: greedy answers are byte-identical to MTP2's on every prompt measured.

VRAM: the drafter (Q8_0 matrices, BF16 selector codebooks, rings, workspace) and its taps take
about 0.8 GB, planned as `ProgramDevicePlan::bytes.dflash2` and held from the plan's check until the
drafter is built, so the expert cache gives up 239 of its 8,175 frames (77.5% of the routed experts
cached instead of 79.8%). It needs `--max-concurrency 1`.

Tuning, all on the V100, greedy, 512 tokens (tok/s; MTP2 the same day: code 152, maths 158, chat 138,
story 119):

| Rule | code | maths | chat | story |
|---|---:|---:|---:|---:|
| Each draft's own probability at least 0 / 0.3 / 0.5 / 0.7 | 166 / 170 / 196 / 200 | 256 / 256 / 274 / 262 | 121 / 131 / 148 / 148 | 81 / 93 / 107 / 104 |
| **Joint probability at least 0.5, rest after a round that kept none** | **205** | **278** | **149** | **111** |
| ... and rest after a round that verified fewer than 1 / 2 / 3 drafts | 202 / 193 / 183 | 274 / 274 / 268 | 148 / 138 / 138 | 113 / 115-117 / 117 |
| Rests capped at 4, 8, 16 or 32 rounds | the same | | | |

Where prose loses: drafting every round but never using the drafts costs story 14% (101 against
118 tok/s), keeping the drafter's context current only 1%. The remaining story loss is the rounds
whose kept drafts fail. Measured, no gain: drafting through MTP's reduced IQ4_XS draft head (90,068
rows, a sixth of the full head's bytes) instead of the full Q8_0 head. Story +2.5% and greedy code +2%,
but maths accepted 5.34 tokens a round instead of 6.12, so the geometric mean fell to 123.9 from 125.4
(A B B A). Running the draft as a CUDA graph (it is about 100 eager launches) is the next lever.

Final figures, 2026-12-05 (after the review fixes: the drafter commits only rounds that ran a forward, and rewinds
onto its own history after an exact cache hit), Tesla V100 at 200 W, no thermal throttling (sampled every 5 s through the run), served
through `ninfer-serve` with a 262,144-token envelope and `--mtp-joint-acceptance --mtp-staged-drafts
--gdn-async-commit --shared-expert-stream --gdn-head-map --moe-precast-input --cpu-verify-misses --kv-dtype int8`,
in A B B A order (MTP2 = `--spec mtp --draft-tokens 2`; DFlash2 = `--spec dflash2 --draft-model DIR --draft-tokens 7
--draft-min-p 0.5`), warm means of 512-token replies:

| tok/s | story | code | Chinese | French | thinking | geometric mean |
|---|---:|---:|---:|---:|---:|---:|
| MTP2, temperature 0.6 (the published set, seed 7) | **109.9-110.0** | 139.3-139.7 | **103.8-103.9** | **111.7-112.0** | 133.6-133.8 | 118.9-119.0 |
| DFlash2, temperature 0.6, seed 7 | 105.2 | **162.2-163.2** | 95.7-95.8 | 108.4-108.6 | **162.6-163.1** | **123.6-123.8** |
| MTP2, 8 seeds | **108.1** | 131.5 | **103.9** | **107.8** | 140.2 | 117.4 |
| DFlash2, 8 seeds | 102.0 | **156.9** | 94.6 | 107.1 | **165.3** | **121.8** |

| tok/s, greedy | code | maths | chat | story |
|---|---:|---:|---:|---:|
| MTP2 | 148.0-148.9 | 154.3-155.0 | 136.3-136.8 | **118.8-119.0** |
| DFlash2 | **185.9-187.2** | **252.4-253.6** | **144.1-144.8** | 112.1-112.3 |

Greedy answers are byte-identical between the two on all four prompts. Sampled output depends on the drafts (the
draws that accept or reject them), so one seed is one trajectory: the 8-seed rows are one reply per prompt for each
of seeds 1-6, 8 and 9. Before the review fixes the drafter's first commit after a prefill or an exact hit re-wrote
the prompt's last position from the wrong tap column; it measured 125.1-125.5 on seed 7 but 121.1 over the 8 seeds,
against 121.7-121.8 after (A B B A, greedy the same within 1%). DFlash2 is the launcher's default when the drafter
is downloaded (+4% on the geometric mean, +17% on code and +22% thinking at seed 7, +64% on greedy maths; 3-8%
slower on long prose and Chinese).

Concurrency (the same day, greedy, mixed prompts): two requests at once with `--max-concurrency 2` served 93.1
tok/s in total (MTP2) and 93.8 (plain), against 120.3 queued one at a time with MTP2 and 122.0 with DFlash2. A
second lane gives up MTP for both rows unless `--mtp-rows-verify` is on. With it (2026-12-05) both rows keep MTP
and the answers are identical (md5 per prompt), but two lanes still serve no more than one: 118.5 tok/s in total
with MTP2 and 107.7 with MTP3, against 119.5-120.2 queued with MTP2 and 123.0 with DFlash2. The lanes exactness
test (`--exact --mtp 3`) passes on the Flash-Next artifact. So one lane stays the default for the Q8_0 build,
whose experts do not all fit in VRAM.

On the UD-Q4_K_XL build (every expert in VRAM; 2026-12-06, V100, 200 W, 400-token answers, greedy,
thinking off, `--max-concurrency 8 --spec mtp --draft-tokens 2` with the batch flags) the rows verify
helps a little at two requests and not at all above. Two requests kept in flight (16 requests, one A/B
pair): 135.6 -> 142.0 tok/s in total, mean request 5.90 -> 5.63 s (74% of 4,787 drafts accepted). A burst
of 1 / 2 / 4 / 8 requests (A B B A) gave 123.4-123.7 / 134.8-135.0 / 196.2-198.4 / 235.6-236.9 tok/s with
and without it: at two, the slowest request (51% accepted) set the burst's end. At 3 or more a round of
B rows at W columns must fit `kMaxForwardRows` (8), so with 2 drafts no more than 2 rows batch and the
rest decode plain. Until 2026-12-06 a rows round with fewer rows than the Engine has lanes failed on this
model (PLE records sized per lane, viewed as the round's columns; Flash-Next has no PLE); it now passes
`ninfer_qwen4_exp_lanes_real_test --exact --mtp 2 --concurrency 4`. DFlash2 across lanes would need
rounds of 8 columns per row, well past that cap, so it is not planned.

#### Round cost on the RTX 3090

Where a DFlash2 + MTP round goes on the RTX 3090 (UD-IQ4_XS, code, 2026-12-06; nsys with graph-node tracing
on Windows, then the same build timed under WSL): about 10.9 ms a round at 237 tok/s and 2.6 tokens a
round, of which the GPU is busy all but about 0.5 ms, so the lever is kernel time, not launch gaps or the
host. Per round: the graphs' kernels 8.9 ms (the dense GGML Linears `ggml_mmvq` 2.78 ms, including the
verification's Q6_K output head at 521-559 µs a call; the routed experts' gate/up 1.42 ms and down 0.70 ms;
the int8 mixers' K1b 0.76 ms and K1a 0.71 ms; the fused router 0.62 ms), and on a DFlash2 round the draft:
2.18 ms of GPU time (CUDA events) against about 1.9 ms of kernels, the 7-column Q6_K head 636 µs of it.

Kept (each bit for bit the same output; greedy answers identical on all six prompts):

- **The int8 mixer's K1b splits m into its FP16 mma operands once per thread block** instead of in every
  warp (`hyper_connection_mix_int8.cu`): 14.1 -> 12.0 µs at 3 columns (ncu, base clocks, cold caches);
  +0.5-1.5% with DFlash2 + MTP and +0.4-1.8% with MTP2 over the six prompts (A B B A against the build
  before it).
- **The register gate/up kernel** (`--moe-gate-up-registers`, Basalt's, until now Flash-Next only; now on
  by default for both models on every card, with `--moe-precast-input`) for
  these 2048-wide expert rows: +1.3-3.3% with DFlash2 + MTP and +1.3-2.6% with MTP2 on UD-IQ4_XS, neutral
  (0 to +1%) on UD-Q4_K_XL, whose K-quant decode and host-RAM experts dominate (A B B A, the same build with
  and without the flag).

Together, against the build before both (`36c27071`, the same sitting, A B B A): +2.0-3.3% with DFlash2 + MTP and
+3.0-3.8% without drafts on UD-IQ4_XS.

Tried, not kept:

- K1b with two warps per 16-row tile, each over half of the K groups: 14.1 -> 12.0 µs at 3 columns and
  15.6 -> 12.6 at 8, but the sum order changes, so the output does too; done bit for bit (the second warp
  hands its group sums to the first, which applies the scales in order) it was slower than the change above
  at 1 column (13.2 µs).
- The fused router (`hc_route`) with 4 or 2 router rows a thread block instead of 8 (65 or 129 blocks):
  slower (16.7 -> 17.8 and 20.8 µs at 3 columns); every block restages x and the routing tail is serial.
- A `cudaStreamQuery` after every graph launch (to push the driver's queue to the card early): a wash.
  `--ggml-decode-mma` (the tensor-core dense path): a 5-8% loss.
- `--draft-min-p` 0.3, 0.4, 0.6, 0.7 against 0.5: within run-to-run noise on every prompt (code 224-237).
  MTP drafts 40% of the rounds on code, 63% on the story and 10% on thinking (the rounds that keep no
  DFlash2 draft, and the rests after them); the threshold does not move that usefully.
- A CUDA graph for the draft (about 100 eager launches): at most about 0.25 ms of a DFlash2 round (1.5%),
  measured as the gap between the draft's GPU span and its kernels; not built.

### N-gram copies beside DFlash2 (Qwen4-35B-A3B)

`--ngram-draft-tokens 15` with `--spec dflash2 --draft-model DIR` (one lane; the launcher's default with the
drafter, `NINFER_NGRAM=off` to drop it). The proposer is the 27B's (`qwen3_5/program/speculative/ngram_proposer.h`):
the Frontend builds each request's index while preparing it (the prompt and the de-numbered runs of its tool
results, so a `cat -n` Read result can be copied without its line numbers), the lane takes it at its first round
and adds its committed output, and before DFlash2 or MTP
drafts, a round looks for the history's last `--ngram-min-match` (12) tokens earlier in it. When they are there and
the copy is longer than the drafter could offer, the round verifies the copy instead (`try_speculate`, `verify(...,
copy = true)`): copy rounds count in `ngram_rounds/drafted/accepted` (the request log's `ngram` counters and the
`mtp:` diagnostic) and move the copy backoff, not MTP's per-position acceptance. A constrained row never copies.

A copy round verifies at most `kMaxCopyDrafts` = 7 tokens (8 columns), so `--ngram-draft-tokens 15` copies 7 a
round here: DFlash2's own verification width. The reason is exactness. Up
to 8 columns every op's route computes each column exactly as the one-column decode does
(`ninfer_qwen4_exp_mtp_real_test`), so greedy output with copies is the plain decode's, bit for bit. A first version
verified 15 copied tokens in one 16-column round. Two things went wrong:
- It was slow. The Q8_0 projections switch from the GGML decode kernels to the MMQ GEMM above 8 columns, and on
  the V100 that took 31 of a 54 ms round (an 8-column round is 24 ms). Running them as two 8-column decode
  passes brought the round to 40 ms and the edits to 352-356 tok/s on the 4-bit build.
- It was not exact. Widening the exactness test to 9, 12 and 16 columns failed from the first column on: the
  attention, the GDN and attention input projections and the convolution plans all branch at 8 columns too. One
  edit's answer changed by a line wrap against plain greedy.

Making every one of those routes column-exact up to 16 would let a copy round take 15 tokens. The Q8_0
projections are (2026-12-07): on sm_70 they run on `mma.m8n8k4` from 5 columns (7 at K = 4096) to 16 with the
one-column GEMV's bits (`ggml_q8_hmma.cuh`; `ninfer_linear_ggml_test` checks every width to 16 against the columns
alone), so they no longer fall to the MMQ GEMM above 8. The attention, the GDN and the convolution plans still
branch at 8, so a copy round still verifies 7 tokens.

Measured 2026-12-06 on the V100 (200 W, no throttling, greedy, A B B A, warm runs; `tesla-v100.md` has the table):
Q8_0, the router's flags, 293.2 -> 345.6 tok/s returning an edited Python file and 239.5 -> 308.9 an edited shell
script (+18%, +29%), code 194.1 -> 193.1 (one copy round of 7, all rejected), story 110.9 -> 111.0. UD-Q4_K_XL:
263.4 -> 305.6 and 243.5 -> 298.9 (+16%, +23%), code and story unchanged. 97-99% of copied tokens are accepted, and
every answer is byte-identical to the run without copies and (checked on the 4-bit build) to plain decoding. RTX
3090: not measured.

`ninfer_qwen4_exp_ngram_copy_test` (the engine test's `--ngram-exact`, MTP 2 beside copies) checks it on the real
artifact: "return this file" from the user message and from a numbered tool result gives plain greedy ids, with
491-493 of ~579 tokens copied, at most 7 a round, the window published as 7 and copy rounds kept out of the
per-position acceptance. Without the Frontend's index the tool-result case copies 11 tokens, and the test fails.

Beside MTP alone (2026-12-16): the CLI and serve now accept `--spec mtp --ngram-draft-tokens 15`; the Program already
proposed copies in `try_speculate` for any MTP round. A copy round takes `copy_drafts()` tokens (15 on sm_70, 7
elsewhere), but at most `kPartialCacheCopyDrafts` (7) when the VRAM expert cache holds under 95% of the routed experts
(Flash-Next): a 16-column round there routes to several times the experts and the misses cost more than the copy saves.
Tesla V100, greedy, byte-identical answers: Q5_K/Q6_K MTP3 edits 494-511 / 543-547 tok/s against 217 / 221; UD-Q4_K_XL
MTP2 509 / 513 against 195 / 194; Flash-Next MTP3 76-77 / 122 against 71 / 87 (55 / 88 with 15-token rounds). Code
and prose unchanged within 2% (`docs/performance.md`). Time decode only after the n-gram table has loaded into RAM:
before that, rows are read from the drive.

### Fresh start fills the expert cache (Tesla V100, 2026-12-07)

On a slow link (under half of x16 Gen3, such as the V100's x4 eGPU) the startup fills every free
expert frame in the background (`select_refill_keys`): experts the saved state has seen
first, most-used first, then the rest. With no saved state, a Q5_K/Q6_K-expert requant whose 10,239
frames hold every routed expert took **TTFT 12.6 s at a 100% expert hit rate** on the first
16,780-token prompt, against 1 min 58 s at 7.2% before (200 W, router flags, fresh start). Warm starts
are unchanged. The published Q8_0 build (about 80% of experts resident) was not re-measured, and the
RTX 3090 was not run: its x16 link does not take this path. Details in
[tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b) and [performance.md](../performance.md).
No model card or chart quotes this figure, so none changed.

### Batch labelling: lanes and batched prefill (Qwen4-35B-A3B UD-Q4_K_XL, Tesla V100)

On the UD-Q4_K_XL build every expert is resident in VRAM. This makes it the build for many short
requests at once. On a labelling job of 160 requests, 8 in flight, it runs **7.79-8.21 requests/s**:
4.82-4.85 without batching, and Qwen3.6-35B-A3B runs 6.67 on the same card. One request at a time it
runs 5.37-5.38 (Qwen3.6: 5.85). The table and the conditions
are in [tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b). What was built for it:

- **Lanes up to 8.** Each lane has its own state slot. A rows round decodes every decoding lane in one
  forward. Its CUDA graphs are keyed by the lane list: a graph binds the lanes' state, logits and
  sampling words. One graph replayed for another lane set read stale logits and produced garbage
  (ascending ASCII runs, `<think>` loops).
- **Batched prefill** (`Program::advance_prefill_batch`, `execution::ForwardSegment`). One forward
  runs several prompts' steps side by side. Projections, PLE, routing and the experts run once over
  all their columns. The causal convolution, the Gated DeltaNet recurrence, KV append, QSA block
  selection and attention run per segment, on that segment's slot. A prompt joins only when it
  needs no expert lease, no vision, no LoRA and no DFlash2, and has no capture pending
  (`batchable_prefill_tokens`). When batching is on, a prompt whose rest fits one step runs through
  every split point, including the thinking-off rewrite frontier at n-2. Without that, each prompt
  took a second step that read every expert for two columns. A resumed request then splits its
  recurrent state differently from a cold one, which matches to rounding, as a batched step already
  does.
- **FP16 tensor-core expert kernels for prefill-width calls** (`expert_hmma_sm70.cu`, calls of 64
  or more columns, `NINFER_SM70_MOE_EXPERT_HMMA=0` turns them off). They decode each Q8_0, Q4_K or
  Q5_K gate/up sub-block, and each Q8_0, Q5_K or Q6_K down sub-block, once per pass as FP16. Each
  pass multiplies two 32-column tiles by WMMA. Registers are capped at 128, so two CTAs share an
  SM where shared memory allows it: Q4_K gate/up (45 KiB a CTA) and Q5_K or Q6_K down (40 or 44
  KiB). Q5_K or Q8_0 gate/up (49 or 61 KiB) and Q8_0 down (52 KiB) run one CTA per SM. On the labelling job, two tiles ran 6.11-6.19 requests/s, against about 5.45 for one or four
  tiles. `ninfer_offloaded_moe_qwen4_test` checks widths up to 4,608. The tensor-core route is held to
  the A8 formula's own distance from exact FP64 plus 2^-8, since above 64 columns the CPU route that
  defines the canonical sums does not serve.
- **Barrier-free warp kernels for the K-quant records** (`expert_hmma_sm70.cu`, namespace `marlin`;
  UD-Q4_K_XL's Q4_K / Q5_K gate/up and Q5_K / Q6_K down; `NINFER_SM70_MOE_EXPERT_MARLIN=<columns>`
  limits them, 0 turns them off). The WMMA kernels above stage each decoded weight step in shared
  memory between two block barriers. A labelling prompt gives each expert about 10 columns, and there
  they were issue-active only ~38% of the time, mostly waiting at those barriers. Here each warp
  decodes its own 8 rows straight into `mma.m8n8k4` fragments, Marlin's approach on sm_70's native
  HMMA shape. Its four quad pairs split each super-block's K four ways, so a row's bytes are read
  contiguously by four lanes. They add their partial sums at the end in a fixed order, so a call's
  bits repeat. Gate and up share each activation fragment read. Loads run one super-block ahead. A
  Q5_K row's qh bytes and a Q6_K block's straddling words (its 210-byte blocks are only 2-byte
  aligned) pass between lanes by shuffle. Only the activations are staged, as a 16-column tile (32 for
  down when the call averages more than 16 columns an expert). Each block finds its (job, row block,
  tile) from a prefix over the launch's jobs, so the grid follows the call's columns, not the widest
  possible job. A row block's tiles are adjacent blocks, so its later tiles find the weights in L2.
  They beat the WMMA kernels at every width measured: expert time per 340-token labelling request
  79 -> 62 ms, and a 9.1K-token prompt 3.88 -> 3.37 s at 4,096-token calls. Q8_0 records keep the
  WMMA kernels.
- **Wider tensor-core GEMM slices** (`ops/linear/common/sm70_tensor_core`). The dense projections'
  FP16 cuBLAS route ran a call as 512-token slices, each with its own conversion, GEMM and epilogue.
  `sm70_staging` still plans 512, then widens the slice, up to 4,096, into whatever room the arena
  has. A 9.1K-token prompt went 3.37 -> 3.09 s on the UD-Q4_K_XL build at 4,096-token calls. The
  Q8_0 build at the router's 1,024-token calls showed no measurable change: 9.1K tokens took 8.7-9.6 s
  with either slice (ABBA, four runs each; its prefill is bound by streaming experts from RAM).
- **sm_70 hyper-connection mix for prefill widths** (`hyper_connection_mix_sm70.cu`, calls of more
  than 16 columns, unless `NINFER_SM70_TENSOR_CORES=0`; `NINFER_SM70_HC_MIX=0` turns it off). The
  composed route ran the norm, two Linear calls (each converting its BF16 weight and activations to
  FP16 and finishing an FP32 result in separate kernels), the gates and the collapse: about 29 ms of a
  340-token labelling request, 82 calls. Four launches replace it, each operand converted to FP16 once.
  `stats` writes the normed streams Rn, `W_down` and `W_up` as FP16, each column or row under its own
  power of two: some of the checkpoint's `W_up` rows reach about 1e36, past FP16's range. `down` is a
  split-K WMMA GEMM into FP32 partials; `gates` sums them in a fixed order and writes m as scaled FP16
  and the injection gates; `up` multiplies 16 features of all four streams at once and collapses them
  in its epilogue. Rn, z, m and u round to BF16 as the composed route rounds them, so its criterion
  holds (worst 0.62 of the bound at T=513). Per request about 29 -> 21 ms; one request at a time
  5.02-5.04 -> 5.37-5.38 requests/s, a 9.1K-token prompt 3.09-3.10 -> 3.06-3.07 s, and batched 8 in
  flight unchanged. `ninfer_hyper_connection_test` adds `W_up` rows scaled by 2^100: where BF16
  rounding of m can move such a row's u by more than 1 across zero, sigmoid(u) is not determined by
  the inputs, and only finiteness is checked there.
- **Endpoint captures written in the background.** At a finish, the lane's 63 MiB state image is
  copied into a VRAM staging buffer, one per lane (`ProgramDevicePlan::endpoint_staging`). The copy
  engine writes it to the pinned Host tier on a low-priority stream, and nothing waits for it. Before,
  the finish waited about 21 ms over the x4 link, and labelling ran at 6.2 requests/s with the cache
  on against 7.0 with it off. `HostTier` records which background write last filled each slab. A
  later `copy()` waits on the GPU only for those slabs, while `read()` and `write()` wait for
  everything. `copy()` takes an idle descriptor set from a pool of up to 8, rather than waiting on the
  host for a gather queued behind a forward. An NVMe tier keeps the synchronous path.
  `ninfer_qwen4_exp_nvme_tier_test` checks the ordering (it fails with the per-slab wait removed). The
  lanes exactness test (`--exact --cache`, with and without `--mtp 2`) passes. Twelve two-turn chats,
  where each second turn resumes from the endpoint, gave identical output with the synchronous and
  the background write.
- **Batched-prefill accuracy.** In `ninfer_qwen4_exp_forward_real_test --rows`, a batched call is held
  to the split-call baseline, not to bit equality. Each prompt prefilled alone in two calls moves the
  logits by 2.4-3.1 (max abs) from one call, and flips one of three first tokens. The batched call
  must stay within 25% of that distance, with as many decode ids agreeing, less one flip per row.
  Measured: 2.22 / 2.42 / 2.74 batched, against 2.37 / 2.83 / 3.05 split.

### Prompt processing from volta-revival-35B (Tesla V100, 2026-12-16)

The `sm_70` prefill kernels and defaults of [ddominet's volta-revival-35B](https://github.com/ddominet/volta-revival-35B)
(Apache-2.0) are ported: tensor-core expert kernels for Q5_K, Q6_K and Q8_0, QSA attention and index scoring on the
tensor cores, FP16 dense and router projections, a chunked gated delta net, the hyper-connection kernels, and wider
prompt calls with expert frames lent to them. Every change is gated on `NINFER_SM70`; an RTX 3090 build takes master's
routes and defaults (NOT RUN there). Through `ninfer-serve`, one request, `NINFER_SM70_TENSOR_CORES=1`, 200 W, peak
70 C, no thermal throttling, A B B A against master, needle-recall prose, every answer correct:

| Prefill, tok/s | port | master |
|---|---:|---:|
| Q5_K/Q6_K-expert requant, router flags (DFlash2 K7 + n-gram 15, INT8 KV, 524,288 context, chunk 4096): 7.9K / 37.6K / 72.8K | 4,725-4,726 / **4,747-4,821** / 4,703-4,738 | 2,742-2,967 / 2,803-2,846 / 2,661-2,700 |
| UD-Q4_K_XL, batch flags (MTP2, 8 lanes, chunk and batch tokens 4096, INT8 KV, 32,768 context): 7.9K / 28.9K | **4,800-4,840** / 4,830-4,839 | 3,142-3,165 / 2,954-2,989 |

The Q5_K/Q6_K build's cold first leg at 7.9K (3,777-3,824) is left out. The Q8_0 build was not re-measured. Decode
is unchanged to slightly better, following the drafts accepted (code / story / explainer, 256 tokens: Q5_K/Q6_K
204-205 / 118 / 159 against 193 / 117 / 144; UD-Q4_K_XL 179 / 127 / 158 against 167 / 122.5 / 145).

Quality: the port's kernels use precise `expf` and true division (with `__expf`/`__fdividef` its KL was 0.0155).
On the router's Q5_K/Q6_K requant (router flags), against a reference with FP32 math (master with `NINFER_SM70_TENSOR_CORES=0`), 28 prompts, top 20 logprobs, the
port's mean KL is **0.0100** and master's with the tensor cores 0.0153. On a 190-item task set (GSM8K 148, AIME25 19,
tool calls 9) the port scores 176/190 and master 175/190. Tables and conditions in
[tesla-v100.md](../tesla-v100.md#qwen4-35b-a3b).

### Status (synthetic checkpoints)

Before the release, everything below ran on synthetic checkpoints of the full geometry with random
weights. They prove the engine computes these models correctly and exactly; the real 35B-A3B
figures are in the section above.

- **Conversion.** `tests/convert/test_qwen4_exp.py` (tiny dense and PLE-free GGUFs) and
  `tests/convert/test_qwen4_exp_synthetic.py` (both full geometries, metadata and shapes). The
  synthetic generator (`python -m tests.convert.qwen4_exp_synthetic --geometry 27b|35b-a3b --layers 4
  --out <stem>`) writes 4 layers of either model, random blocks calibrated to unit gain, and a GPT-2
  byte-level tokenizer so `ninfer-serve` can encode text; both convert (27B: 3.9 GB artifact, no
  volume; 35B-A3B: 2.2 GB and a 4.9 MB volume). The converter refuses a dense projection, head or
  token embedding in a format the engine has no route for, naming the tensor.
- **Against the FP64 reference** (`tools/flash_next/reference.py`, Tesla V100, 12 tokens; 2026-12-03):
  top-1 equal at all 12 scored positions on the 27B and at 11 of 12 on the 35B-A3B (the one
  difference is a near tie: 0.007 apart in the reference, 0.00004 in the engine), top-5 overlap 4-5
  of 5, logits relative L2 2.5-3.9% (27B) and 1.7-7.3% (35B-A3B). `tools/flash_next/block_check.py`
  per op: every mix, dense FFN, MoE and residual within 0.2%, the QSA mixer 1.3%. Decode matches
  prefill.
- **MTP is exact.** `ninfer_qwen4_exp_mtp_real_test` (40 tokens, prompt 30): every verify width gives
  the plain decode's tokens bit for bit, 43 checks on the 27B and 46 on the 35B-A3B. Two kernels had
  to change for that, and both now carry a column-identity test (column t of a T-column call equals the
  one-column call bit for bit, T 2..8, full-mantissa random weights): the generic BF16 route runs a
  column GEMV for T <= 8 (`test_bf16_a16.cpp`), and the GGML decode route is checked for every
  registered format and shape (`test_ggml.cpp`).
- **Serving.** `ninfer-serve` starts both synthetic models (27B with and without `--spec mtp`;
  `--kv-dtype int8` is required, as for Flash-Next), names them Qwen4-27B and Qwen4-35B-A3B, tags their
  log lines with those names, and answers chat requests with identical text with and without MTP.
- **Flash-Next is unchanged.** On the shipped IQ2_XS artifact, prefill (300 tokens) and decode logits
  are bit-identical to master, `ninfer_qwen4_exp_mtp_real_test` passes (46 checks), and serving with
  the router's flags (MTP 7) gives 88.0 / 122.7 / 79.7 / 84.3 tok/s (story / code / zh / fr) against
  master's 88.3 / 123.0 / 79.7 / 84.3, with the same MTP acceptance sequence.
- **Speed (synthetic, 4 layers, V100, not a model figure).** The 27B decode step is dominated by the
  GGML GEMVs. The K = 14336 down projection spilled 400-680 bytes of stack per thread; walking a row in
  chunks of at most 6 sub-blocks per lane (`kMmvqMaxSubsLane`, same accumulation order, same bits)
  took it from 323 to 64 us (IQ4_XS), 725 to 120 us (Q6_K) and 514 to 64 us (Q4_K) at T = 1, and the
  synthetic step from 6.4 to 4.9 ms. The same change speeds up DeepSeek-V4.1-Flash's registered Q5_K
  shapes at K 8192 (131 to 54 us) and 2304 (46 to 17 us); every other registered K holds 6 or fewer
  sub-blocks per lane and compiles to the same code as before. The 35B-A3B test step is the expert
  staging copy (host RAM over the V100's PCIe x4 link), which the serving expert cache removes.
- **Not done:**
  - The RTX 3090 has not run any of this. The changed kernels compile for sm_86.
  - The generic BF16 route is untuned: its column GEMV re-reads the weight per column, which costs
    at MTP widths.
  - The wide MoE route is still H = 2560 only. (The int8 hyper-connection mixer and the fused read serve
    H = 2048 too since 2026-12-06.)
  - The `llama-quantize` recipes above are untested.
  - The 27B has no real checkpoint run.
  - No quality measurements (KLD, perplexity) exist for the 35B-A3B.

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
[serving.md](../serving.md#lora-on-qwen38-flash-next-and-qwen4)). The PEFT reading (settings, the safetensors
table, the digest) is shared with the dense models (`models/qwen3_5/load/peft.h`), as are the device
sites (`qwen3_5::execution::LoraSite`, `LoraPacker`) and the Op (`ops::lora_apply`).

- **Targets.** The three residual writers outside the routed experts:
  `linear_attn.out_proj` (GDN layers, input 6,144 on Flash-Next), `self_attn.o_proj` (QSA layers,
  input 4,096) and `mlp.shared_expert.down_proj` (input 640), and the output head `lm_head` (input
  hidden, output the vocabulary: `A` [r, hidden], `B` [vocab, r]). Anything else, `target_parameters`
  included, refuses. The Qwen4 models load through the same loader (`Qwen4ExpForCausalLM`;
  `src/models/qwen3_5/load/lora.cpp` is the Qwen3.5/3.6/3.8 loader, which still refuses the head).
- **Head.** `LoraTable::head` is one more site after the final norm: `x` is the head's BF16 input
  (`final_mixer`'s output, gathered to the logit columns in `run_back`), the output the FP32 logits
  (`ops::lora_apply` takes FP32 outputs for it, one FP32 rounding of `old + B u`). `Forward::adapt_head`
  runs it after `projection_fp32` in `run_back` (prefill's last column, single-lane decode and the
  single-sequence MTP/DFlash2 verify: one row of `n` logit columns), `run_rows_back` (one column per
  row) and `run_rows_verify_back` (W columns per row), each with the call's own selection, so a row
  that selects no head adapter keeps its logits bit for bit and verification sees the adapted logits
  plain decode sees. The MTP drafter's head (full or `--mtp-draft-vocab`) and `head_logits` (the
  DFlash2 drafter's) stay unadapted. Its rank is padded to the table's `R` like every site; LPFchan's
  Qwen4-35B-A3B adapter (r=37) packs to 40: 19.9 MB of BF16 `B`.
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

## Token log-probabilities

OpenAI `logprobs` / `top_logprobs` (Chat Completions and Responses; [serving.md](../serving.md#chat-log-probabilities))
follow the Qwen3.5 Program's convention exactly: `ops::top_logprobs` over the target's BF16 logits at each
emitted token's position, a softmax over the raw logits of the public vocabulary, before temperature,
presence/frequency penalties, the grammar mask and top-k/top-p/min-p. The Program enqueues it eagerly, after
the round's sampling or acceptance and outside every captured graph, only in a round with a row whose request
asked (`begin_logprobs`); a round with none launches nothing. Its outputs (chosen FP32, top ids and values at
k = 20 for every logits column) sit in the io block, a few KiB.

- A plain round, the prompt's first token (prefill, batched prefill, an exact hit's restored logits) and the
  rows round take one column per row from the logits the sampler read.
- A verification round (MTP, DFlash2 and n-gram copies share `verify`) takes column `j`'s logits against its
  licensed token `j`, so an accepted draft carries the target's probability, never the drafter's; the row keeps
  its first `count` columns. A round batched over lanes (`--mtp-rows-verify`) does the same per row at offset
  `row * W` (`accept_row`).
- After the round's synchronization `with_logprobs` reads the outputs back and gives each asking row one entry
  per licensed token in its `PendingBatch` (`logprobs_rows.h`); the Engine keeps the committed ones.

Tests: `ninfer_qwen4_exp_logprobs_rows_test` (host, the row/column mapping) and
`ninfer_qwen4_exp_logprobs_real_test` (GPU, real artifact: every route above, greedy, alignment, the sampled
token as the first alternative, ids unchanged by asking, an asking and a quiet lane side by side; `--dflash2 DIR`
adds DFlash2).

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

**How many images a prompt may hold.** As many as its context: the shared Qwen3.5 frontend has no
aggregate Vision cap (it had 32,768 merged tokens until 2026-12-07) and never shrinks or drops an
image to make a prompt fit; a prompt past `--max-context` gets `context_length_exceeded`, and the
client compacts. Shrinking old screenshots changed the prompt at the first shrunk image, so an
agent session past the cap re-prefilled about 228K of 241K tokens (4 minutes) on the turn that
crossed it. What still scales with a prompt's images:

- **Host RAM, 12 KiB per image token** (4 raw patches x 1,536 BF16 features): the frontend holds
  every item's prepared patches until the Program takes them, cache hits included, even though the
  Program encodes only the items after its resumed checkpoint. The whole prompt's patches must fit
  `--media-live-mib` (2 GiB: about 170K image tokens, or 150 desktop screenshots of 1,120 tokens);
  past it the request is refused with `media_budget_exceeded` before anything is decoded. The RAM
  ledger counts `min(--media-live-mib, max_context x 12 KiB x lanes)`, which at a 1M context is the
  whole live budget (it counted 384 MiB per lane under the old cap).
- **VRAM, 4-5 KiB per encoded image token** (BF16 at the text hidden width: 2,048 for
  Qwen4-35B-A3B, 2,560 for Flash-Next): the
  encode's handoff holds the merged embeddings of every item the lane encodes, lent from expert
  frames with the 273 MiB window (which is per item, sized for the largest) and returned once the
  prefill has consumed them. A cache hit encodes only the new images (one screenshot: 4.4 MiB); a
  full miss of 100 screenshots lends about 440 MiB. Admission refuses a prompt whose window plus
  handoff, for all its images, exceeds three quarters of the expert frames. Nothing in VRAM is sized
  from the context or reserved for images at startup; the Qwen3.5 Program (27B) encodes item by
  item into a workspace handoff sized for the largest item.

Only the new images need decoding on a cache hit; deferring the others' preparation until the
Program knows its resume point would bound the RAM by what is encoded, and is not done yet.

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
