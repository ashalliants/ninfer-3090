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
| CPU reference | `tools/nemochonk/reference.py` (FP32, about 11 GB of RAM, about 20 s a token; greedy output is coherent and the MTP head predicts 22 of 29 next tokens) |
| Output parsing (`[THINK]`, `[TOOL_CALLS]`) | Not yet |
| CUDA kernels and runtime | Not yet |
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

## Running the reference

```
CUDA_VISIBLE_DEVICES= python tools/nemochonk/reference.py --model /path/to/NemoChonk-Nano-95B-A7B \
    --prompt "What is the capital of France?" --max-new 30
```
