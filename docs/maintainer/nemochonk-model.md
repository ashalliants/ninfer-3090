# NemoChonk-Nano-95B-A7B (Mistral 5 Nano)

The mathematics, config and logical parameters of `mistralai/NemoChonk-Nano-95B-A7B` as NInfer converts it,
and the state of its support. The architecture is the one vLLM implements as `mistral_large5` (PR #75326, merge
`ca8a384c`). [`tools/nemochonk/reference.py`](../../tools/nemochonk/reference.py) restates it as a slow CPU
PyTorch model, and the kernels are checked against that. Formats are in [tensor-formats.md](tensor-formats.md)
§3.7 and [storage-layouts.md](storage-layouts.md) §8.

## Status

| Piece | State |
|---|---|
| Tokenizer (Tekken v15) | Runtime `Pipeline::Tekken`; identical to mistral_common on 340 texts and 22 chats (`ninfer_nemochonk_tokenizer_test`) |
| Chat template | `tools/chat_templates/mistral5.jinja`, byte-identical to mistral_common's V15 on 22 conversations (`ninfer_mistral5_chat_template_test`) |
| Converter | `--recipe nemochonk`, exact (`tests/convert/test_nemochonk.py`; the real artifact checked byte for byte) |
| Published artifact | [WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090](https://huggingface.co/WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090) @ `cf8e8183` (source revision `001e8a39`), card in [`model-cards/`](../../model-cards/NemoChonk-Nano-95B-A7B-NInfer-3090/README.md); `scripts/download-model.{sh,bat} nemochonk` fetches it and `scripts/run.{sh,bat} nemochonk` serves it |
| CPU reference | `tools/nemochonk/reference.py` (FP32, about 11 GB of RAM, about 20 s a token; greedy output is coherent and the MTP head predicts 22 of 29 next tokens) |
| Output parsing (`[THINK]`, `[TOOL_CALLS]`) | `MistralOutputDecoder`; agrees with vLLM's Mistral parser on 10 replies (`ninfer_mistral5_output_test`); see [Frontend](#frontend) |
| Frontend wiring | `Architecture::NemoChonk`: prompts equal mistral_common's ids on 22 chats, model-card sampling, `</s>` stop (`ninfer_nemochonk_frontend_test`) |
| CUDA kernels and runtime | Runtime written (one to eight lanes decoded together, resident or file-backed experts, decode rounds as CUDA graphs in resident mode, no context cache, MTP speculation by default at one lane and with `--spec mtp` at more; see [Runtime](#runtime)). Its GPU tests pass on an RTX 3090; it serves the real artifact natively on Windows (resident experts: 62 tok/s for one stream, 105 in total for four; 71 for one stream when serving one at a time, with MTP) and under WSL (file-backed; partial residency is not run there yet), with greedy output equal to `reference.py`'s ([performance](../performance/measurement-log.md#rtx-3090-sm_86-nemochonk-nano-95b-a7b-2026-12-22)) |
| Vision encoder | Not converted |

## Shape

| Quantity | Value |
|---|---|
| Hidden D, wide-residual streams S | 3072, 3 |
| Sublayers / blocks | 72 sublayers (`hybrid_layer_pattern`), 40 blocks: 32 GDP and 8 DSA mixers; 4 dense FFNs, 28 MoEs, 8 blocks with no FFN |
| GDP (Gated DeltaProduct) | 24 heads, key 128, value 64, 3 Householder steps a token, causal conv kernel 4 on q, k and v, Mamba-2 output gate |
| DSA (sparse MQA, NoPE) | 16 query heads, 1 KV head of 256, no positional encoding; indexer 4 heads x 128, top 2,048 keys; K, V and indexer keys FP8 with a power-of-two scale per 128 |
| Dense FFN | ReLU² with input soft clamp `relu(16 tanh(x / 16))²`, intermediate 12,288 |
| Latent MoE | 512 routed experts (768 -> 4096 -> 768, ReLU², MXFP4), top 10, normalized sigmoid x 3.16, router bias for selection only; latent down 3072 -> 768 and up 768 -> 3072 with an RMSNorm; one shared expert (4096) |
| MTP | one layer (DSA + MoE, no wide residual), applied up to 3 times |
| Vocabulary | 262,144 (1,000 specials, then 261,144 BPE tokens); untied head, logits in FP32 |

## Forward

Per token, with `S` the streams `[S, D]`:

```
S_0 = [e, e, e],  e = embed(token)
block b:  xm = read_attn(S)                   read(S) = RMSNorm(sum_s sigmoid(read_logit_s) S_s; norm)
          xs = read_shortcut(S)               (MoE blocks: the router and experts read the pre-mixer streams)
          S  = write_attn(S, mixer(xm))       write(S, u)_s = (1 - 0.1 sigmoid(-retention_s)) S_s + 2 sigmoid(write_s) u
          xf = read_ffn(S)                    (blocks with an FFN)
          S  = write_ffn(S, ffn(xf) or moe(xf, xs))
h = RMSNorm(sum_s sigmoid(readout_s) S_s; norm),  logits = output h
```

GDP, per head, from the projections of `xm` (all GDP weights are plain BF16):

```
u = silu(causal_conv4([Wq x; Wk x; Wv x]))      q = l2norm(u_q), k_i = l2norm(u_k,i), v_i = u_v,i  (i = 0, 1, 2)
g = -exp(A_log) softplus(W_decay x + dt_bias),  b_i = sigmoid(W_beta x)_i
S <- exp(g) S;  S <- S + b_i (v_i - S k_i) k_i^T  for i = 0, 1, 2;   o = S q / sqrt(128)
y = Wo(RMSNorm_64(o * silu(Wo_gate x)) * o_norm)
```

DSA: `q = Wq x` [16, 256], `k = Wk x`, `v = Wv x` [256], all MXFP8 linears; K and V are stored FP8. The indexer
scores every visible key: `sum_h w_h / sqrt(512) * relu(qi_h . ki)` with `qi = Wq_b(LayerNorm(x))` and
`ki = LayerNorm(Wk_idx x)` (both FP8 per 128), `w = W_weights x`. Attention runs over the top 2,048 keys only:
`softmax(q . k / 16) v`, then `Wo`.

MoE: `s = sigmoid(W_gate xs)`; experts = top 10 of `s + bias`; `p = 3.16 s / sum(s)` over them;
`z = W_down xs` (768); `r = sum_e p_e W2_e relu2c(W1_e z)`; `y = W_up RMSNorm(r) + shared(xf)`.

## Precision as trained

- The routed experts are MXFP4 (E2M1 codes, one E8M0 scale per 32). The artifact keeps their bytes.
- Every linear that ships a `qscale_weight` is MXFP8. These are the DSA projections, the indexer's `wq_b`, the
  dense and shared FFNs, and `mtp_linear`. The checkpoint's BF16 tensors are *master* weights: the model ran
  `e4m3(clamp(w / s, ±448)) * s`, and that coding changes over 90% of the master values. The artifact stores the
  coded values, which BF16 holds exactly. The loader codes the large ones as
  MXFP8 again ("Coded dense weights" below).
- Activations into the MXFP8 linears are coded MXFP8 per 32 (`params.json quantization`). Activations into the
  experts are coded the same way on vLLM's SM100 path (and are BF16 on Hopper). The reference does both by
  default (`Numerics`).
- The GDP projections, router, latent projections, norms and the embedding/head are BF16. Router biases are
  FP32.

## Conversion

`python3 -m tools.convert --model <consolidated dir> --recipe nemochonk --components text,mtp --device cpu`
(see [weight-conversion.md](../weight-conversion.md)). [`tools/convert/nemochonk.py`](../../tools/convert/nemochonk.py)
reads the pattern into blocks and refuses any config variant the engine does not implement: a GDP decay lower
bound, another router normalisation, tied embeddings, RoPE, a shared top-k. A block's weights sit under its
sublayers' `layers.N.` prefixes (a MoE's under its mixer sublayer's). The tokenizer resources come from
`tekken.json` ([`tools/convert/tekken.py`](../../tools/convert/tekken.py)), and the generation config carries the
model card's sampling (temperature 1.0, top_p 1.0, min_p 0.005).

The artifact is 59.8 GB: 28 + 1 expert banks of 512 x 3,342,336 B, plus 5.1 G BF16 dense values (1.6 G of them
the embedding and head).

## Logical parameters

`B` is a block (0-39). Shapes are `[rows, K]`.

| Parameter | Shape | Source |
|---|---|---|
| `text/token_embedding`, `text/output_head` | [262144, 3072] | `tok_embeddings`, `output` |
| `text/final_norm`, `text/readout_logit` | [3072], [3] | `norm`, `wide_residual_readout.read_logit` |
| `text/blocks/B/attention_norm`, `.../attention_{read,write,retention}_logit` | [3072], [3] | `attention_norm`, `attention_connection.*` |
| `text/blocks/B/gdp/{query,key,value,gate,output,decay,beta}` | [3072,3072] [9216,3072] [4608,3072] [1536,3072] [3072,1536] [24,3072] [72,3072] | `attention.{wq,wk,wv,wo_gate,wo,w_decay,w_beta}` |
| `text/blocks/B/gdp/{query,key,value}_conv` | [rows, 4] | `attention.{q,k,v}_conv1d` |
| `text/blocks/B/gdp/{a_log,dt_bias,output_norm}` | [24] [24] [1536] | `attention.decay.*`, `attention.o_norm` |
| `text/blocks/B/dsa/{query,key,value,output}` | [4096,3072] [256,3072] [256,3072] [3072,4096] | `attention.{wq,wk,wv,wo}` (MXFP8 values) |
| `text/blocks/B/indexer/{query,key,weights}` | [512,3072] [128,3072] [4,3072] | `attention.indexer.{wq_b (MXFP8 values),wk,weights_proj}` |
| `text/blocks/B/indexer/{query_norm,key_norm}[_bias]` | [3072] / [128] | `attention.indexer.{q_input_norm,k_norm}` |
| `text/blocks/B/ffn_norm`, `.../ffn_{read,write,retention}_logit` | [3072], [3] | `ffn_norm`, `ffn_connection.*` |
| `text/blocks/B/ffn/{up,down}` | [12288,3072] [3072,12288] | `ffn.ffn.{w1,w2}` (MXFP8 values) |
| `text/blocks/B/moe/{shortcut_read_logit,shortcut_norm}` | [3] [3072] | `shortcut_moe_reader.read_logit`, `shortcut_moe_pre_norm` |
| `text/blocks/B/moe/{router,router_bias}` | [512,3072] [512] (FP32) | `gate`, `router_biases` |
| `text/blocks/B/moe/{latent_down,latent_norm,latent_up}` | [768,3072] [768] [3072,768] | `routed_expert_{down_proj,norm,up_proj}` |
| `text/blocks/B/moe/{shared_up,shared_down}` | [4096,3072] [3072,4096] | `shared_experts.{w1,w2}` (MXFP8 values) |
| `text/blocks/B/moe/experts` | [512, 768, 4096] `mxfp4_up_down_record_v1` | `experts.E.{w1,w2}.{weight,weight_scale}` |
| `mtp/{embed_norm,hidden_norm,projection,attention_norm,ffn_norm,final_norm}` | [3072] ... [3072,6144] | `mtp_norm_{e,h}`, `mtp_linear`, `mtp_layers.0.*`, `mtp_norm` |
| `mtp/dsa/*`, `mtp/indexer/*`, `mtp/moe/*` | as the blocks' | `mtp_layers.0.attention.*`, `mtp_layers.0.*` (its K/V are BF16: `mtp.dsa.fp8_kv_cache` is false) |

## Frontend

NemoChonk is served through the `qwen3_5` frontend (`src/models/qwen3_5/frontend/`), keyed by
`FrontendOptions::architecture == Architecture::NemoChonk`; set `vision_enabled = false`.

- **Prompt.** `tools/chat_templates/mistral5.jinja` writes `<s>` itself; `tokenizer_config.json` must name `<s>` as
  BOS with `add_bos_token` false (the frontend refuses anything else), and the Tekken `tokenizer.json` has no
  post-processor, so a prompt has exactly one BOS. Reasoning effort maps onto the template's low, high and max
  (`EffortVocabulary::Mistral5`; none, minimal and `enable_thinking` false become low).
- **Sampling defaults** (the model card): temperature 1.0, top_p 1.0, min_p 0.005, no top-k (top_k 0, the whole
  candidate domain), both modes alike. The turn ends at `</s>` (2), from `generation_config.json`.
- **Output** (`mistral_output.h`). A reply is `[THINK]reasoning[/THINK]answer`, then optional calls
  `[TOOL_CALLS]name[ARGS]{json}`. The markers are single tokens read by id ([THINK] 34 and [/THINK] 35 are text
  tokens, [TOOL_CALLS] 9 and [ARGS] 32 control tokens), so marker text the model quotes is only text. The reply
  starts in the answer: the model opens [THINK] itself and may skip it at low effort. The rules follow vLLM's
  Mistral parser, except for calls it cannot return: a call cut mid-JSON, an undeclared name, a call without
  [ARGS] or with text after its JSON comes back as content, verbatim (vLLM returns the partial or `{}` arguments).
  Calls are published when the turn ends.
- **Not supported:** constrained output and constrained tool calls (a JSON or grammar constraint, tool_choice
  required or named, `parallel_tool_calls` false, strict tools) are refused with a message naming Mistral 5, as
  for Muse Glimmer: the grammar engine cannot express the special-token framing. A thinking budget is not
  enforced (there is no early-close control yet; injecting [/THINK] would be one).

## Runtime

`ninfer-serve --model <artifact>` recognises the artifact by its text config (`model_type` `nemochonk_text`) and
serves it with one to eight lanes (`--max-concurrency`, 4 when not given) and no context cache. MTP speculation
([below](#mtp-speculation)) is on by default at `--max-concurrency 1` (two drafts, where memory allows) and off with more
lanes unless `--spec mtp --draft-tokens 1-4` asks for it. Published speeds: [performance](../performance.md).

- **Code.** `src/models/nemochonk/` (config, parameter binding, `execution/forward.{h,cpp}`) and
  `src/runtime/engine/nemochonk_{plan.h,instance.cpp}` (declared in `lane_instance.h`), dispatched from `engine.cpp` beside DeepSeek-V4. It
  reuses the shared `Program` (`src/models/lane_program/program.{h,cpp}`: host sampling, prefix reuse by
  checkpoint), which drives a `lane_program::BatchedForward` (`sequence_forward.h`); NemoChonk's forward is one with one slot
  per lane, DeepSeek-V4's single-sequence forward is served as a one-slot one (`program_device.cpp`), so DeepSeek-V4
  keeps one lane and its messages. The routed experts are resident (`execution/resident_experts.{h,cpp}`,
  `execution/expert_placement.{h,cpp}`) or come from DeepSeek-V4's file-backed `dsv4::FileExpertSource`, reached
  through `prepare_pointers` (below). The kernels are `include/ninfer/ops/nemochonk_*.h`.
- **Kernels, batched over lanes.** A call is T columns in B rows (one slot each), described by device metadata
  (`col_slot`, `col_pos`, `row_begin`, `row_slot`) so grids and launch counts depend only on host values.
  `nemochonk_gdp` runs short rows (decode) recurrently and rows of 32 tokens or more chunkwise (chunks of 16 tokens with
  a per-chunk triangular solve, 16 chunks = 256 tokens per launch pair); state and conv history carry a trailing slot
  dimension, and a row longer than the host's `max_len` traps. `nemochonk_dsa` stores, selects and attends for every slot in
  one call each; the select (radix top 2048, tensor-core scoring for groups of 16 columns or more) is five launches
  per group of columns.
  `nemochonk_mxfp4_experts` groups the call's (column, expert) pairs by expert for T >= 2, so each routed record is
  read once a call however many lanes chose it. The BF16 linears use NemoChonk's registered shapes
  (`src/ops/linear/bf16/shapes/nemochonk_*`; sm_70 keeps the generic route).
- **Lanes and scheduling.** The Engine (`engine_core.h`) runs one worker cycle at a time: a decode round over every
  lane that is decoding, then at most one prefill step of one lane (rotating between prefilling lanes), so a long
  prompt never starves the lanes that decode: they get a token between each of its chunks. The Program runs a decode
  round as one forward call of one-token rows (one per decoding lane), downloads the `[vocab, B]` logits in one copy
  and samples each row on the host under its own sampling and grammar mask. A prefill step is one lane's next chunk of
  up to `--prefill-chunk` tokens, cut down to the Engine's step cap when `--prefill-stall-budget-ms` asks for one
  (served with more than one lane, as are `--prefill-decode-share` and `--prefill-order`). The forward also takes
  mixed calls (decode rows beside a prefill row); the Program does not issue them yet, since the Engine's contract
  keeps decode rounds and prefill steps apart: folding the round into the step would save one decode round per
  prefill chunk, a few percent of a 2,048-token chunk's time.
- **Admission and prefix reuse.** The Engine's lane id only says a lane is free; the Program picks the forward slot.
  Each slot keeps its last sequence after the request ends (the tokens its state covers) and two checkpoints of it
  (`kNemochonkCheckpointsPerLane`), the last at the prompt's end less its last token. A new request takes the free
  slot that skips the most prompt tokens (`prefix_reuse.h`: the slot's whole sequence, or a checkpoint where the
  prompts part), else an empty slot, else the slot released longest ago, so the agent sessions that resend their
  whole conversation each turn keep landing on their own slot and run only the new tokens. A request with
  `allow_prefix_reuse` off reuses nothing and leaves its slot empty.
- **Forward** (`forward.cpp`, as `reference.py`'s `DecoderBlock`): per block `xm = read(attn)`, for a MoE block
  also `xs = read(shortcut)` before the mixer, the mixer (GDP or DSA), `write(attn)`; then, with an FFN,
  `xf = read(ffn)`, the dense FFN or the MoE of `(xf, xs)`, `write(ffn)`. A call runs T columns in B rows (each row
  one slot's tokens from its next position); every per-token part runs over all T columns, and the mixers take the
  call's metadata (`col_slot`, `col_pos`, `row_begin`, `row_slot`), uploaded once per call from one pinned block into
  one device block at fixed addresses. The readout of each row's last position and the head give FP32 logits
  `[vocab, B]`. Prompts run in chunks of up to `--prefill-chunk` (at most 2,048).
- **CUDA graphs.** In resident expert mode (below) a decode call (B one-token rows) runs as a CUDA graph per B
  (1 to the lanes): the first decode call of a B runs eagerly (the kernels' lazy setup happens outside a capture), the
  second is captured on a capture stream and every later one replays it. Before the launch the Program's tokens and
  the column metadata go from one pinned block into one device block at fixed addresses (by the SMs, `upload_pinned`,
  so they never queue behind expert copies); the logits are a fixed `[vocab, lanes]` buffer and the workspace's
  allocations repeat call for call. Grids and workspaces depend only on B and on values fixed for the forward: a
  graphed call passes the slot capacity (`--max-context`) to `dsa_select` as its key bound instead of the rows' own,
  so one graph serves every position (keys past a column's position exit early). Prefill and mixed calls run eagerly,
  and so does everything in file-backed mode. `NINFER_NEMOCHONK_GRAPHS=0` turns graphs off; `NINFER_NEMOCHONK_PROFILE=1`
  does too (it times the stages eagerly).
- **Coded dense weights** (`Model::load_coded`, `include/ninfer/ops/nemochonk_linear.h`). The matrices with 1,536 rows or more are left out
  of the BF16 arena (`Residency::File`), read into two 32 MiB pinned slots and encoded on the device, each value checked: the DSA q/o,
  dense and shared FFNs as MXFP8 (8.25 bits a weight), the GDP q/k/v/output and the head as a low byte and a 4-bit code with a base and
  up to 7 exceptions per 256 values of a row (12.5 bits; the published matrices need at most 4 in a block). 209 matrices, 7.6 GB of BF16, about 3 s
  from the file cache. A matrix with a value its code cannot hold stays BF16. Up to 16 columns `nemochonk_coded_linear` and `nemochonk_coded_head` decode a tile to
  the BF16 words and run the BF16 kernels' instructions; wider calls decode the matrix into the workspace (76 MB) for `ops::linear`: the results are the same bits
  (`ninfer_nemochonk_linear_test`; on the real model, bench `--digest` with and without `--bf16`). The GDP gate stays BF16 (at 1,536 rows the
  coded tile is slower), as do the narrow projections and the router. In isolation the head is 9% faster at one column and 27% slower
  (0.07 ms) at four. `NINFER_NEMOCHONK_CODED=0` keeps everything BF16; sm_70 always does (its linears sum in another order).
- **Linears.** Decode reads about 6 GB of dense weights a token (8.4 GB before they were coded), so it is bound by how close the linears get
  to memory bandwidth and, with several lanes, by whether one weight read serves every column. The BF16 linears
  (GDP q/k/v/gate/output, DSA q/k/v/o, the indexer query, the dense and shared FFNs, the latent projections) run
  through `ops::linear` on NemoChonk's registered shapes (`src/ops/linear/bf16/shapes/nemochonk_*`): up to 16
  columns one sliced-K MMA tile that reads each weight row once for all columns and gives a column the same bits
  at every width (batch invariance), wider calls MMA tiles; BF16 outputs, as vLLM serves them. FP32 outputs stay
  where they decide something: the router (`projection_fp32`, tensor cores from 64 columns), the GDP decay and beta
  controls and the indexer's key and head weights (small exact projections, rounded to BF16), and the head
  (`projection_fp32`'s head route: weights read once for up to 16 columns, FP32 logits as trained). The MXFP8 linears' inputs (DSA q/k/v/o, the indexer query,
  the dense and shared FFNs) go through `nemochonk_mxfp8_fake_quant` first; the routed experts code theirs inside
  the kernel (`act_mxfp8`); the GDP, router, latent and indexer key/weights projections read their input as it is.
- **State, per lane.** Each GDP block's conv windows and recurrent states hold every slot (`[C, K-1, slots]`,
  `[dk, dv, H, slots]`); a slot's slices across the blocks are two strided copies, so a checkpoint is two device copies
  (28 MB). The DSA stores need no copy (a call writes only its own positions and reads only earlier ones). Each DSA
  block keeps FP8 K and V with a scale per 128 and FP8 indexer keys for `--max-context` positions per slot: 660 bytes
  a token a block, 5,280 for the 8 blocks (1.4 GB a lane at 262,144 positions). Four lanes at the serve default of
  8,192 positions take about 0.5 GB with their checkpoints; at 262,144 about 5.9 GB.
- **Routed experts: two modes.** 28 banks of 512 MXFP4 records of 3.34 MB, 47.9 GB in all. Startup picks one and logs
  which and why (`[nemochonk] routed experts: ...`); `NINFER_NEMOCHONK_EXPERTS=auto|resident|file` (auto by default)
  forces one, and a forced `resident` that does not fit is refused, naming the variable, `--ram-headroom-mib` and the
  numbers.
  - **Resident, inclusive** (when the RAM can pin every record beside the headroom, about 50 GiB free with the pinned
    embedding, or all but `ExpertPlacement::max_homeless` of them, about 45 GiB). Every record has a home in pinned, mapped RAM and the device frames are a cache of the homes, run by the
    device (`ops::nemochonk_cache_experts`, from `ResidentExperts::stage` after each MoE block's router). One block marks
    the call's distinct routed records, adds one to each one's use count (decayed with a half-life of 128 calls),
    and gives each one without a frame the frame of the lowest count / age among those the call does not route; the
    record that leaves is read from its home again, so nothing is copied back. A fixed grid then copies the
    missing records home -> frame. So a miss crosses PCIe once and every routed record is in a frame when the experts
    run. There is no host policy, no move between calls and no table upload, `before_call` and `after_call` do nothing, and
    the frames start empty. 512 to 8,192 frames (`kNemochonkCacheMaxFrames`).
    Records may lack a home, up to half the frames: such a record stays in a frame, and when it is the one to leave it
    takes over the home of the most-used cached record (its bytes are copied there), which stays instead. That is there
    because the Windows driver now and then (about one start in ten here) refuses the last pinned chunks, at 42-44 GiB with 6-9 GiB of
    RAM available; retrying for 10 s and smaller chunks did not help. After a refusal two chunks are given back, since
    a 4 MiB pin that followed was refused as well. 1,000 and 1,800 records without a home cost nothing measurable (four
    lanes 57.1 and 58.1 ms a round against 58.4). With more missing it is the exclusive placement in what was pinned.
    The step runs beside the block's mixer: the router reads the pre-mixer stream, so `Forward` routes before the mixer
    and `ResidentExperts::prefetch` starts the step on a second stream, after an event on the compute stream (the router, and the previous
    block's experts, which read the frames it may overwrite); `stage` makes the compute stream wait for it just before
    the experts. Both events are recorded and waited for inside the capture, so the round is still one graph, now with a branch
    a block, and Windows does run the branches at once. The copy uses 16 blocks (`kCacheCopyBlocks`): 8, 16, 24, 32, 82
    and 328 gave one lane 18.9, 19.1, 20.0, 20.2, 21.3 and 21.2 ms a round, because a wide copy takes the SMs the mixer needs; four
    lanes took 53.0, 51.3 and 52.0 with 8, 16 and 24. `ninfer_nemochonk_forward_test` checks the order in the captured graph's edges.
    On routes recorded from four real prompts (bench `--routes`, 512 rounds, 3,600 frames) LRU misses 56 of one
    lane's 280 routed records a round, qwen4_exp's LFRU 51, this score 49 and Belady's optimal policy 24; for four lanes
    308, 277, 278 and 133 of 1,059. 26 scoring formulas over counts and ages landed within 4% of each other, so only
    predicting routes would do better.
    `Forward::Impl::guess` does predict them, for decode rounds of two lanes or more. Before a block writes the streams it
    runs the next block's shortcut read and router on them, and `ResidentExperts::guess` copies the top 4 of each column
    (`ops::nemochonk_cache_guess`) on the copy stream, behind the block's own step and beside its mixer and experts. It takes no
    frame the running step routed (`used == clock`) and none whose record has no home, and changes no count, so the next block's real
    router and step stay the only ones that decide what is read: the logits have the same bits. On 400 real four-lane rounds the
    top 6 are right 88% of the time and the top 10 hold 74% of the real route. Four lanes, 0, 2, 3, 4, 5, 6 and 8 entries: 47.7, 45.9, 43.8,
    43.7-45.2, 45.6, 44.7 and 47.0 ms a round; past 4 the wrong copies delay the right ones. Two lanes 23.7 to 22.6 ms. One lane
    misses about one record a block, and the guess's own router costs what it saves (16.2-16.8 to 17.0 ms), so it does not guess. The copy
    stream has the highest priority, kept in the graph by `cudaGraphInstantiateFlagUseNodePriority` (44.6 ms without). SM loads copy at the copy engine's rate (24-25 GB/s for one record, 26.5 for 16) at any
    grid from 82 blocks up.
  - **Resident, exclusive** (when the RAM can pin at least a partial placement beside the headroom). Each record lives in at
    most one place: the hottest in device frames (about 11 GiB, 3,400 to 3,800 records on a 24 GB card, fewer for a
    longer `--max-context`), the others in pinned, mapped RAM slots read over PCIe in place (about 34.7 GiB when every
    record has one: `ninfer-serve` at 8,192 positions), plus 256 spare slots. The banks are read once at startup, bank after bank in file
    order (progress through the startup log). Each MoE block's router writes its ids into a fixed route log and the
    experts kernel reads the block's address table (`I64 [512]`), which is always complete: no expert id goes to the
    host during a call, so a decode round is one graph. Between calls (`ResidentExperts::before_call`), with no
    extra synchronization: the previous call's route log, downloaded behind it and complete once the Program has read
    the logits, steps the LFRU policy qwen4_exp also uses (`core/expert_lfru.h`, one step per bank per call, at most 128
    new records wanted per call, each only if it outranks the one it replaces); moves whose copies have finished are
    published (the table names the new place; the old place is free); new moves start into places freed earlier, at
    most 128 promotions (slot to frame) and 128 demotions (frame to slot) a call, on two copy streams that wait for every
    call enqueued before the boundary. The table is uploaded on the compute stream before the next call, a record
    switches place only after its copy has completed, and the kernel reads the same bytes from either place, so the
    placement never changes a result. A promotion's slot is free only once its copy completes, so the moves run at
    about half the spare slots a call: with 16 spare slots the placement was capped at 8 moves a round and 80% of the
    routed records in VRAM on the real artifact, whatever the budget. One lane needs 32 to 40 moves a round. Four lanes
    asking different questions need 128: 36%, 56% and 70% of routed records in VRAM with 8, 64 and 128 moves (190,
    140 and 108 ms a round); 256 and 512 move more for 73% but run slower (117 and 119 ms), so 128 moves and 256 spare
    slots are the defaults. Four lanes sharing one prompt (sampled apart) route far more alike, so measure with one
    prompt per lane (the bench's `--prompt-ids a,b,c,d`).
  - **Staged misses.** After each MoE block's router (and the faults, below), `nemochonk_stage_misses` copies the
    block's routed records that sit in RAM slots into 32 VRAM staging slots (`ResidentExpertOptions::staging_records`,
    107 MB) and the experts kernel reads a per-call copy of the table naming them (`ResidentExperts::stage`). One
    block plans the copies (an address inside a RAM slot chunk is a RAM record), then a fixed grid of 328 blocks
    copies with four 16-byte loads in flight a thread: the experts kernel's own reads of a record in place kept few
    bytes in flight and left PCIe mostly idle. A block with more routed RAM records than slots reads the rest in
    place. The bytes are the same, so the results are. Measured below the engine (`--staging 0` against 32, real
    prompts, ABBA): one lane 25.4-28.0 to 23.8-24.3 ms a round, four lanes asking different questions 105.4-105.8 to
    74.8-75.5 ms.
  - **Partial residency** (when fewer slots can be pinned than records outside the frames: Windows locks only about
    its free memory less 7 to 10 GB, so a 64 GB desktop usually cannot pin all 32.8 GiB; WSL's 30 GB never can). The
    slots that fit are pinned, and the coldest records stay in the artifact file with a null table entry. After each
    MoE block's router, `nemochonk_expert_faults` (one small kernel) looks for routed records with no place: none,
    it returns (about 1 us inside a graph); otherwise it posts them to a mailbox in mapped pinned memory and waits on
    the device, while the fault server (a host thread in `ResidentExperts`) evicts the least recently used record in a
    slot for each (a clock), reads the record from the file into that slot and replies with the table updates, which
    the kernel writes before the experts read the table. A decode round stays one graph; only a round that routes a
    record from the file waits for it (a 10.7 us round trip plus the read). The server writes slots on the host, out of
    stream order, so it takes only a slot no call can still read: one it evicts (every earlier call has finished, and
    the entry is nulled before the stream goes on), or a free slot once it has settled. A slot a promotion freed goes
    to the moves at once (their copies wait for the calls that could read it) and settles when an event behind the
    next table upload completes, a per-slot release serial ignoring stale notices. The moves may hold at most
    `spare + 4 x moves` slots (in transit, or freed and not settled); past that a frame record drops to the file
    rather than being demoted, and promotions wait. So a fault always finds a victim when there are
    `min_partial_slots` (a bank's experts, those, and one: about 4.2 GiB at the defaults). Nothing on the host waits
    for the GPU while holding the lock the server needs, since a call may be waiting for the server: a boundary whose
    last table upload has not run publishes its finished moves later. The server spins only while a call is in
    flight. A pin the OS refuses part way keeps what it got, less the headroom. On the real model with 19.3 GiB of
    slots, a 7,713-token prompt prefilled in four back-to-back chunks at 291 tok/s (TTFT 26.5 s, against 0.35 to 0.8 s
    for a short prompt): prefill routes most of each bank, so its chunks fault many records in.
  - **File-backed** (otherwise, and the fallback). The banks stay in the artifact file. After each MoE block's router,
    the expert ids of every column go to the host (one synchronization per MoE block; the shared expert and the latent
    projection are queued before it so they run meanwhile), so a decode round's lanes share each block's expert reads.
    `FileExpertSource` reads missing records into a pinned RAM cache (`--expert-cache-mib`, 8 GiB by default; one call
    may need all 512 experts of a block, 1.7 GB) and promotes hot ones to a device tier sized from the memory left
    once the forward exists, less the lanes' checkpoints (`NINFER_NEMOCHONK_EXPERT_VRAM_MIB` overrides, 0 turns it
    off; it sets resident mode's frames too). `prepare_pointers` hands the experts kernel one address per expert: its
    device frame, or else its pinned RAM slot read over PCIe in place (zero-copy; nothing is staged). Four threads read
    a call's missing records (`NINFER_NEMOCHONK_READ_THREADS`; 1 for a hard disk). Calls are eager. Under WSL's ~30 GB
    the misses dominate a decode round, and a larger pinned cache is slower, not faster: it takes the page cache the
    reads go through (a 20 GiB cache read its fewer misses slower than 12 GiB did).
- **Memory plan.** Before anything is pinned or read: the expert mode, from the frames the free VRAM should leave
  (the free VRAM less the dense weights, the lanes' state and checkpoints, the workspace, resident mode's tables and
  a 16 MiB allowance per decode graph, less 1.5 GiB of headroom (`kNemochonkExpertVramHeadroomBytes`; serving takes about 0.2 GiB more after the frames are sized, the desktop the rest), at most 16 GiB) and the RAM the other records
  need (`nemochonk_resident_fit`, `choose_nemochonk_expert_mode`: the pinned slots plus `--ram-headroom-mib`, 4 GiB by
  default, against the physical RAM available); in file-backed mode the expert cache against the available RAM; then
  the dense weights (6.1 GB), every lane's state and checkpoints, the forward's workspace and a 1 GiB reserve against
  the free VRAM (`nemochonk_device_need`, `check_nemochonk_device_fit`); a refusal names `--max-context` and
  `--max-concurrency`, `--prefill-chunk` or `--expert-cache-mib`. In resident mode the frames are sized again once the
  forward and Program exist, from the real free memory; if not even a partial placement then fits, or an allocation
  fails below it, auto falls back to file-backed (logged) before anything is read. Kernel-size limits (the DSA kernels are built for 16 x
  256 heads and a 4 x 128 indexer) are checked at load (`check_kernel_support`). The DSA selection's workspace scores a
  call's columns in as few groups as fit in 256 MiB (every column of a chunk at the default 8,192 positions, 256 at
  262,144), since each group re-reads the slot's whole indexer-key store.
- **One lane's bits, whatever runs beside it.** Every kernel of a decode call gives a column the bits it has alone, the
  DSA mixers included: `dsa_select` and `dsa_attention` take `column_order` in decode calls, since the attention otherwise
  sums more keys to a block the more columns it has, and FP32 sums depend on that. Until 2026-12-22 they did not, so
  three or more lanes gave other last bits than one, and greedy answers parted: four 400-token answers served together
  all differed from the same prompts served alone, and all four are the same text since
  (`ninfer_nemochonk_dsa_test`, "column order").
- **DSA top-k near ties.** The indexer scores a group of 16 or more columns on the tensor cores and smaller groups on
  the SIMT path, which sum in different FP32 orders, so a key whose score is nearly tied with the 2,048th may be
  selected for a token when it is decoded and not when the same token is prefilled (or the reverse). Decode and
  prefill logits of one token can therefore differ by more than rounding; a graph and an eager decode of the same
  token score their keys alike (the forward test checks graphed rounds against eager ones).
- **Default lanes.** Without `--max-concurrency`, ninfer-serve asks the Engine for the model's default
  (`artifact_default_max_concurrency`, include/ninfer/engine.h): 4 for NemoChonk (`kNemochonkDefaultLanes`), which fit
  easily at the default context (above); 1 for every other model. An explicit `--max-concurrency` always wins.
- <a id="default-drafting"></a>**Default drafting.** Without `--spec`, ninfer-serve asks `artifact_default_mtp_drafts` (include/ninfer/engine.h):
  two drafts for a NemoChonk artifact with its MTP layer at one lane, none otherwise. The choice is marked
  `SpeculativeOptions::backend_by_default`, and startup drops it wherever it would cost speed or fail: when the plan
  has no RAM for the inclusive placement with the MTP bank in it, when the device memory does not hold the layer
  (`nemochonk_keep_default_drafts`), or when the OS pins less than planned and the placement comes out exclusive (startup then
  runs once more without the layer, about 14 s longer). The last one happens on a machine with RAM to spare: 1 of 5
  starts on 2026-12-23 with 51 to 54 GB free was refused at 40.6 GiB (12,544 homes kept, about 12,554 needed with the bank).
  Any other failure once the layer is being loaded restarts the same way (`start_nemochonk`), and a log line gives the reason. `Engine::options()` then carries no backend, so the metrics and the request log report what runs. An explicit `--spec mtp` is never dropped for the exclusive placement.
  `ninfer-cli` keeps speculation off: it answers once, and loading the bank costs more than drafting saves.
- **Refused options** (`plan_nemochonk_options`): more than eight lanes, pausing a prefill for the queue
  (`--prefill-yield-remaining-ms`), and the rules of the single-lane route shared with DeepSeek-V4 (except
  `--ram-headroom-mib`, resident mode's RAM headroom): `--spec` other than `mtp` or `none`, `--draft-tokens` without `mtp`,
  `--spec mtp` with file-backed experts (served without speculation, with a log line),
  vision, a host context cache, `--kv-dtype`, `--engram-dir`, layer slices and the other options this route would
  ignore.
- **Tests.** `ninfer_nemochonk_plan_test` (header only, host-only: the options, the lanes, the memory arithmetic and
  refusals, the expert mode's choice and refusals), `ninfer_nemochonk_expert_placement_test` (host-only: resident
  mode's placement over a fake device: the initial spread, every record in exactly one place, moves only into places
  no table entry names, a hot set reaching the frames, random routes with late copies converging on the policy's
  wanted set), `ninfer_nemochonk_program_test` (host-only: the Program's lane logic over a fake batched forward:
  batched rounds, the slot and reuse choice, cancellation and faults, prefill steps between rounds, DeepSeek-V4's
  single-lane messages), `ninfer_nemochonk_load_test` (cpu: the config and its refusals; with the fixture, every
  parameter's name, shape and format), `ninfer_nemochonk_forward_test` (gpu: the forward against `reference.py`'s
  logits on the tiny fixture, prompt and three decode steps, chunked prefill, checkpoint restore, three slots decoded
  in one call and a mixed call against each alone, the device tier, wide linear tiles against decode tiles; resident mode
  against file-backed: the prompt, decode steps eager, captured and replayed, and twelve rounds over three slots with B
  changing and records moving, each B captured once), `ninfer_nemochonk_streams_check` (gpu, after the forward test:
  `tools/nemochonk/check_streams.py` runs each reference sublayer on the prompt's wide streams the forward wrote after
  every sublayer, with `NINFER_NEMOCHONK_DUMP_STREAMS`, and holds the forward's error relative to the sublayer's update
  to 3x what rounding the reference's linear outputs to BF16 costs, + 0.01). The fixture
  comes from `tools/nemochonk/make_runtime_fixture.py` (the converter's test checkpoint at the kernels' sizes), which
  CTest runs first when `NINFER_TORCH_PYTHON` names a Python with torch and safetensors.
- **Why a per-sublayer check.** The tiny random fixture amplifies rounding: a few BF16 steps move an MXFP8-coded
  activation a whole E4M3 step. With only its linear outputs rounded to BF16 (as the runtime serves them),
  `reference.py` moves its own logits by up to 0.6 and changes its top-1, and the forward's logits differ from it by
  up to 0.91 with every sublayer correct: fed the forward's streams, each sublayer is within 1.0x to 2.4x of that
  rounding (2026-12-21). End to end the forward test therefore checks only gross errors (centred cosine >= 0.7, max
  |diff| <= 1.5; K and V swapped give 0.07 to 0.37), and the streams check catches a sublayer off by 10% (0.10 against
  bounds of 0.02 to 0.07). On the real artifact, greedy decoding through `ninfer-serve` reproduces `reference.py`'s
  30 tokens for "What is the capital of France?" and its first 26 for the Fibonacci prompt (`~/ninfer-models/nemochonk/
  golden`), then takes a near-tied word differently.
- **Benchmark.** `ninfer_nemochonk_decode_bench <model.ninfer> --lanes B` (`bench/models/nemochonk`; build it with
  `-DNINFER_BUILD_BENCHMARKS=ON -DNINFER_STANDALONE_BENCHES=ninfer_nemochonk_decode_bench`) runs decode rounds below the
  Engine and reports their time, the expert reads and, with `--profile`, per-stage times. Give it a real prompt
  (`--prompt-ids`, e.g. a golden dump's `prompt_ids`): from random ids the model drifts into degenerate text whose routes
  repeat, and the caches then hit far more than on real text (43 tok/s against 22 with one lane, under WSL).
  Under WSL (file-backed, 12 GiB RAM cache, four read threads, idle RTX 3090, 2026-12-21, not published): a real
  prompt decodes at about 22 tok/s with one lane and 28 tok/s in total with four, the misses' disk reads taking about
  half of each round; `ninfer-serve` measured 16 tok/s for one stream. WSL's RAM holds about half the experts, so this
  mode is disk-bound there.
- **Native Windows, file-backed** (RTX 3090, driver 621.47, idle card, no throttling in the 2 s samples, artifact on
  the local NVMe, `--expert-cache-mib 20480`, four read threads, 2026-12-21). Bench on the golden capital prompt after
  256 warm rounds: 24.5 ms a round with one lane (40.8 tok/s; 2.6 misses a round), 79.4 ms with four (50.4 tok/s in
  total; 18.5 misses). `ninfer-serve` (four lanes, greedy, 400-token answers after one 400-token warm-up request):
  23.0 tok/s for one stream, 28.7 tok/s in total for four at once (7.5 each), TTFT 0.7 to 2.9 s for 22-36-token
  prompts; the cache was still warming, which the bench's warm rounds hide. Greedy output equals the WSL build's.
- **Native Windows, resident, inclusive, tokens chosen by a block scan** (`models/host_sampling.h`; same card and settings as the next
  entry, 2026-12-22, published; ABBA against its build, peak 69 C, no throttling): 105.3-105.7 tok/s in total for four different questions
  against 97.8-98.0, and 61.7-62.2 for one stream (65.1-65.6 decode) against 59.1-59.2; at temperature 0.7 and top-p 0.95 105.9-106.1
  against 91.5-92.9, and 62.2-62.4 against 57.2-57.4. The same answers, sampled ones included. A row costs 0.03 ms (0.06 sampled) for 0.34 (0.55).
- **Native Windows, resident, inclusive, the next block's records copied ahead** (same card and settings as the next entry, 2026-12-22,
  published then; ABBA against its build with 1.5 GiB of headroom, peak 66 C, no throttling): 97.4-97.8 tok/s in total for four different
  questions against 88.1-88.5, and 59.3-59.4 for one stream (62.4 decode) against 58.5-58.6; the same answers in all four sessions.
- **1.5 GiB of headroom instead of 2** (4,309 to 4,469 records in VRAM, ABBA): 87.7-88.5 tok/s for four against 84.0-85.6, 58.4-58.7
  for one against 56.2-58.0; at least 1,062 MiB of the card stayed free. With 1 GiB (4,662 records) four gave 89.6, but only about 400 MiB stayed free.
- **Tried and dropped: fewer launches.** One launch for the GDP q, k, v and gate (19% faster by itself), and the residual write fused with the
  reads after it, gave the same bits and no faster rounds (17.3-17.7 ms against 17.0-17.4 with one lane).
- **Native Windows, resident, inclusive, coded dense weights** (same card and settings as the next entry, 2026-12-22, published then;
  ABBA against BF16 in the same build, peak 67 C, no throttling): 58.1 tok/s for one stream (61.0-61.1 decode) against 50.1-50.4,
  and 85.5-86.2 tok/s in total for four different questions against 73.1-73.4; the same answers in all four sessions. 4,309 records
  in VRAM against 3,638. Bench: one lane 19.1 to 16.5 ms a round, four 55.2 to 47.5, the same bits in every logit.
- **Native Windows, resident, inclusive, copies beside the mixer** (same card and settings as the next entry, 2026-12-22,
  published then; ABBA against its build, peak 70 C, no throttling): 49.2-49.5 tok/s for one stream (51.6-51.9 decode) against
  39.0-42.4, and 68.7-72.1 tok/s in total for four different questions against 62.8-63.5; the same answers in all four sessions.
  Bench: one lane 22.5 to 19.5 ms a round, four 57.8 to 54.5.
- **Native Windows, resident, inclusive** (same card and settings as the next entry, 2026-12-22, published then; ABBA against
  its build, peak 69 C, no throttling): 41.4-42.2 tok/s for one stream (43.2-44.1 decode) against 36.9-37.2, and 64.6-65.0 tok/s in
  total for four different questions against 48.9-50.3; the same answers in all four sessions. Bench: one lane 23.3-23.7
  to 21.4-21.6 ms a round, four lanes 71.8-72.5 to 59.0-60.8.
- **Native Windows, resident, exclusive, staged misses** (same card and conditions, 2026-12-22, published then; peak 65 C, no
  throttling). `run.bat nemochonk`'s settings (four lanes, 32,768 tokens each; 3,606 records in VRAM with the token
  embedding in pinned RAM, 34.2 GiB of slots pinned): 36.8-37.1 tok/s for one stream (38.5-38.7 decode on a 400-token
  answer) and 50.0 tok/s in total for four different questions (13.1-13.2 each), in two fresh sessions; TTFT
  0.23-0.7 s alone, 1.4-1.7 s for four arriving together; the golden capital prompt's greedy output unchanged.
- **Native Windows, resident, misses read in place** (2026-12-21, published then). 3,157 records in VRAM, 35.6 GiB
  pinned: 32.4 tok/s for one stream (36.5 decode on a 400-token answer) and 30.3-30.5 tok/s in total for four
  different questions (7.9 each); TTFT 0.35-0.8 s alone, 1.9-2.2 s for four arriving together. At 8,192 tokens a lane (3,430 records in VRAM) the four
  served 32.8 in total. Bench, one lane, golden capital prompt: 18.1-18.6 ms a round fully resident (54-55 tok/s),
  19.3 ms with 20 GiB of slots (partial: 1.2 records a round from the file, 1.5 ms serving them), against 24.5 ms
  file-backed. Four lanes with one prompt each (`--prompt-ids a,b,c,d`, the four smoke questions): 140 ms a round
  at 64 moves, 108 ms at 128 (70% of routed records in VRAM), 120 ms partial with 20 GiB of slots. Pinning: Windows lets a process lock about its free
  memory less 7 to 10 GB, so full residency needed about 47 GB free; with less the startup now pins what fits.
- **Where four lanes lose.** A round of four different questions routes roughly 1,060 distinct records over the
  28 banks; with 4,950 frames 182 of them miss, 608 MB or about 23 ms of copies in a 47.5 ms round, part of it hidden behind the
  mixer. More VRAM for frames and predicting routes are the levers left.
- <a id="mtp-speculation"></a>**MTP speculation** (`--spec mtp --draft-tokens N`, N from 1 to 4; resident experts
  only). The forward drafts with the MTP layer (`draft()`: argmax of the MTP head, chained N steps), verifies a row of
  the last token and its drafts in one call (`verify()`: logits for every column, a GDP state snapshot after each
  column) and rolls a row back to its accepted prefix (`keep()`); every call also runs the MTP layer's lag pass, which
  stores its K/V for the positions just processed. The Program (shared with DeepSeek-V4) samples each verified column
  in order with the request's own sampling and accepts a draft only when the sample equals it, so the output is the
  one plain decoding gives, sampled or greedy. Rows under a grammar and rows with one token of budget left do not
  draft. By default only a lone lane drafts (`ProgramOptions::drafting_rows`), its drafts end where their joint
  probability falls below 0.4 (`draft_min_joint`), and `DraftPolicy` (`src/models/lane_program/draft_policy.h`)
  compares bursts of drafting and plain rounds and runs the kind that gives more tokens per millisecond. These decide
  speed only. `--draft-tokens` is required; `--ngram-draft-tokens` and `--mtp-batch-drafts` are refused, since nothing
  here implements them. A draft call runs one depth for all its rows, no deeper than the context leaves each. Verify and
  draft shapes keep at most two graphs per draft (`ForwardLimits::speculation_graphs`, set by the instance), and startup
  reserves 16 MiB for each beside the decode graphs. When the experts are not resident the MTP layer is not loaded;
  if a resident placement fails after the weights are loaded, startup runs once more without it. Tests: `ninfer_nemochonk_forward_test` (verify columns equal decode calls bit for bit, rollback,
  checkpoints, draft logits against the fixture's golden), `ninfer_nemochonk_program_test` (a fake forward whose
  drafts are wrong every third time: commits, budgets, cancellation, the policy), `ninfer_nemochonk_plan_test`.
- **What MTP gains on an RTX 3090** (Windows, resident, 2026-12-22; `ninfer_nemochonk_decode_bench`, greedy). Verify and
  draft calls run as CUDA graphs, one per shape, and verify calls guess the next block's records. One lane, a real prompt
  (p0): 65-66.7 tok/s plain; two drafts 55.7 before the graphs and guesses and 69.2 after, one draft 67.9, three 62.3.
  One later repeat with two drafts gave 50.1 and was never explained; two more on an idle card gave 69.4 and 68.7
  against 65.3-65.4 plain. It depends on the text: on three other prompts two drafts
  gave 68.7, 64.0 and 74.3 against 66.2, 68.4 and 65.1 plain. Four lanes lose (111 tok/s in total plain, 95 with one
  draft): each verified column routes its own experts and brings its own misses.
  Served (`ninfer-serve`, four lanes of 32,768, 400-token answers after a warm-up request, ABBA of two fresh sessions each,
  peak 71 C, no throttling, no spill): one stream 63.6-64.6 tok/s with two drafts against 61.0-61.3 plain (at temperature
  0.7: 63.1-63.3 against 61.1), and four different questions 98.2-98.6 in total against 102.3-102.7 (99.0-99.9 against
  104.1-104.6). Four do not draft, so that loss is the price of having the layer loaded: its weights, state and graphs leave
  4,265 records in VRAM instead of 4,468. Every text equals the plain one, sampled ones too. So with several
  lanes MTP stays off unless asked for.
  With one lane it wins (2026-12-23, same method, eight different 400-token answers, two of them sampled): 70.8-71.0 tok/s
  against 64.1-64.2, from no gain on a chat answer to 34% on JSON, with 4,589 records in VRAM instead of 4,716. That
  is the [default](#default-drafting).
- **Next.** Persist the expert usage so a fresh start begins with the hot records in VRAM; decode rows folded into prefill steps; the PCIe levers above.

## Running the reference

```
CUDA_VISIBLE_DEVICES= python tools/nemochonk/reference.py --model /path/to/NemoChonk-Nano-95B-A7B \
    --prompt "What is the capital of France?" --max-new 30
```
