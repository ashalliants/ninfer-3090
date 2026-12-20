# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 (released 2026-12-18) is a 30B dense text model. NInfer runs Meta's INT4 QAT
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

## Kernels

- Linears: `ggml_q4_k` at Glimmer's shapes (`kGgmlLinearShapes`, plus `kGgmlAttentionInputShapes` and
  `kGgmlSwigluShapes` for the fused parents): the dp4a GEMV at decode, MMQ in prefill.
- Attention: causal BF16 attention at [128, 32, 2] with an optional sliding window
  (`softmax_attention`'s D128 geometry). Full layers use the whole context.
- `ops/glimmer.h`:
  - weightless `rms_normalize`;
  - `rmsnorm_residual_add`, the sandwich post-norm joining the residual;
  - `qk_rms_normalize_rope`, the q/k norms and the sliding layers' RoPE in one launch;
  - `logit_softcap`.
- `ops::rmsnorm` has a 256-thread CTA route for widths in (3072, 8192] that are multiples of 512, which
  takes 6656.

KV is BF16 (`--kv-dtype bf16`). The D128 attention and KV append kernels have no quantized KV format yet.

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

## Performance

RTX 3090 (315 W cap, WSL), one request, BF16 KV, greedy, measured 2026-12-20 with no thermal throttling
during the runs (the power cap only):

| | |
|---|---|
| Decode | **48.1 tok/s** (47.97 in a second pass), syv-ai's eight thinking-off chat prompts, 1,024 tokens each (`tools/bench/run_chat_decode.py --spec none`; `none` effort maps to `low`) |
| Prefill | **1.16k tok/s** at 4.5K tokens (served, time to first token) |
| Context | **154,624 tokens** with `--fit-context 32768 --vram-headroom-mib 1024` |

Use the 1 GiB headroom. With the default 256 MiB, `--fit-context` sizes the KV pool to 168,960 tokens and
fills the card. Under WSL (and on Windows) the driver's per-process budget sits about 1 GiB below the
card, so allocations past it move to system RAM, and prefill measured 265 tok/s, a quarter of its speed.
The Qwen3.8 dense models never fill the card this way, because their context ceiling is reached
first. Glimmer's KV is all attention at 52 KB per token, so it fills the card.

Recommended command line:

```
ninfer-serve glimmer15.ninfer --kv-dtype bf16 --max-context 262144 --fit-context 32768 --vram-headroom-mib 1024
```


## Not supported yet

- Speculative decoding: Glimmer has no MTP head. Meta's DFlash2 drafter comes in a follow-up.
- Quantized KV formats (the D128 attention kernels read BF16 only) and a sliding-window KV ring (every
  layer keeps the whole context today, though 39 of 52 only read the last 2,048 tokens).
- The vision tower (`MuseGlimmerForConditionalGeneration`'s image path): text only.
- Launcher profiles and a published artifact: convert from Meta's checkpoint as above.
- Lossy long prefill (`--lossy-prefill-*`): refused at startup. Its scout does not pass the per-layer
  attention inputs Glimmer needs (sliding RoPE, the folded query scale).

## Frontend

Muse Glimmer is served through the `qwen3_5` frontend (`src/models/qwen3_5/frontend/`). The frontend
knows it is serving Glimmer from `FrontendOptions::architecture == Architecture::Glimmer`, the same way
Dsv4 is recognised. Model integration must set that field, set `vision_enabled = false` (the checkpoint
ships `processor_config.json`, not `preprocessor_config.json`), and copy the checkpoint's
`chat_template.jinja` into the artifact unchanged. Two things key off the files themselves instead:

- the reasoning-effort vocabulary keys off the template text ("Expected one of: low, medium, high, xhigh.");
- the tokenizer loads as the Inkling-2 pipeline (the split regex and ByteLevel setup are the same).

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
- Sampling defaults are temperature 1.0, top_p 0.95, top_k 64, in both reasoning modes.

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

### Not supported

- **Constrained output.** JSON-schema and grammar constraints are refused. So are required or named
  `tool_choice`, `parallel_tool_calls: false` and strict tools. The grammar engine works on the
  vocabulary's text, and Glimmer's message framing is made of special tokens that have no text.
  The server's default "basic" tool protection is downgraded to free generation, with calls checked
  after parsing.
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

All three are host-only, `cpu`-labelled tests. Their goldens come from
`tools/glimmer/frontend_golden.py <checkpoint dir>` and are stored in `tests/fixtures/glimmer/`.
