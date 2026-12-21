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
| CUDA kernels and runtime | Runtime version one written (one lane, no context cache, no MTP; see [Runtime](#runtime)); it compiles and its CPU tests pass, but it has **not run on a GPU yet** |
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
  coded values, which BF16 holds exactly. A lossless re-encode to MXFP8 at load (about 1.4 GB less VRAM) is a
  later step.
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

Version one: `ninfer-serve --model <artifact>` recognises the artifact by its text config (`model_type`
`nemochonk_text`) and serves it with one lane, no context cache and no speculation (the MTP layer is converted but
not loaded). Not yet measured on a GPU: no speed figures exist.

- **Code.** `src/models/nemochonk/` (config, parameter binding, `execution/forward.{h,cpp}`) and
  `src/runtime/engine/nemochonk_{plan.h,instance.{h,cpp}}`, dispatched from `engine.cpp` beside DeepSeek-V4. It
  reuses DeepSeek-V4's single-lane `Program` (host sampling, prefix reuse by checkpoint) through
  `dsv4::SequenceForward` (`src/models/dsv4/program/sequence_forward.h`), and its file-backed expert cache
  `dsv4::FileExpertSource` through `prepare_pointers` (below). The kernels are `include/ninfer/ops/nemochonk_*.h`.
- **Forward** (`forward.cpp`, as `reference.py`'s `DecoderBlock`): per block `xm = read(attn)`, for a MoE block
  also `xs = read(shortcut)` before the mixer, the mixer (GDP or DSA), `write(attn)`; then, with an FFN,
  `xf = read(ffn)`, the dense FFN or the MoE of `(xf, xs)`, `write(ffn)`. The readout of the last position and the
  head give FP32 logits. Prompts run in chunks of up to `--prefill-chunk` (at most 2,048), decode one token a call.
- **Linears.** The BF16 weights run through `projection_fp32` (exact FP32 dot products) for calls under 64
  columns, or `projection_tc_fp32` (FP16 tensor cores, FP32 accumulation) for 64 columns or more and for K above
  8,192 (the dense FFN's down projection). Their FP32 results are rounded to BF16 where a kernel takes BF16. The
  MXFP8 linears' inputs (DSA q/k/v/o, the indexer query, the dense and shared FFNs) go through
  `nemochonk_mxfp8_fake_quant` first; the routed experts code theirs inside the kernel (`act_mxfp8`); the GDP,
  router, latent and indexer key/weights projections read their input as it is.
- **State.** Each GDP block's conv window and recurrent state live in one device block, so a checkpoint is one
  device copy (the DSA stores need no copy: a call writes only its own positions and reads only earlier ones).
  Each DSA block keeps FP8 K and V with a scale per 128 and FP8 indexer keys for `--max-context` positions:
  660 bytes a token a block, 5,280 for the 8 blocks (1.4 GB at 262,144 positions). The GDP states are 28 MB.
- **Routed experts.** The banks stay in the artifact file. After each MoE block's router, the expert ids go to the
  host (one synchronization per MoE block; the shared expert and the latent projection are queued before it so they
  run meanwhile). `FileExpertSource` reads missing records into a pinned RAM cache (`--expert-cache-mib`, 8 GiB by
  default; one call may need all 512 experts of a block, 1.7 GB) and promotes hot ones to a device tier sized from
  the memory left once the forward exists (`NINFER_NEMOCHONK_EXPERT_VRAM_MIB` overrides, 0 turns it off).
  `prepare_pointers` hands the experts kernel one address per expert: its device frame, or else its pinned RAM
  slot read over PCIe in place (zero-copy; nothing is staged).
- **Memory plan.** Before anything is pinned or read: the expert cache against the available RAM, then the dense
  weights (10.0 GB), the forward's state and workspace and a 1 GiB reserve against the free VRAM; a refusal names
  `--max-context`, `--prefill-chunk` or `--expert-cache-mib`. Kernel-size limits (the DSA kernels are built for
  16 x 256 heads and a 4 x 128 indexer) are checked at load (`check_kernel_support`).
- **Refused options** (`plan_nemochonk_options`, the single-lane rules shared with DeepSeek-V4): more than one lane,
  `--spec`, vision, a host context cache, `--kv-dtype`, `--engram-dir`, layer slices and the other options this
  route would ignore.
- **Tests.** `ninfer_nemochonk_plan_test` (header only, host-only), `ninfer_nemochonk_load_test` (cpu: the config
  and its refusals; with the fixture, every parameter's name, shape and format), `ninfer_nemochonk_forward_test`
  (gpu: the forward against `reference.py`'s logits on the tiny fixture, prompt and three decode steps, chunked
  prefill, checkpoint restore, the device tier, tensor-core against FP32 linears). The fixture comes from
  `tools/nemochonk/make_runtime_fixture.py` (the converter's test checkpoint at the kernels' sizes), which CTest
  runs first when `NINFER_TORCH_PYTHON` names a Python with torch and safetensors. The forward test's tolerances
  (0.04 absolute on logits spread about 0.4) were set before it first ran and may need calibrating.
- **Next.** Run the GPU test and a real-artifact smoke test; CUDA graphs for decode; MTP speculation; a batched
  expert read per call rather than per MoE block.

## Running the reference

```
CUDA_VISIBLE_DEVICES= python tools/nemochonk/reference.py --model /path/to/NemoChonk-Nano-95B-A7B \
    --prompt "What is the capital of France?" --max-new 30
```
