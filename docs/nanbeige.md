# Nanbeige

Nanbeige is a Hugging Face LLM (`Nanbeige/Nanbeige4.3-3B`, 3B parameters) served by
NInfer with a native, self-contained BF16 forward. The model is a 22-layer causal
decoder that runs in two passes per token (`num_loops = 2`, 44 layer visits total),
uses a GQA-style attention block and a dense SiLU MLP, and is fully tied to the
Hugging Face reference for tokenization and numerics. This page documents how to
build the artifact, how the tokenizer works, and the verification status of the
port. The work lives on the `nanbeige` feature branch of the repository; the
upstream PR series (NB-001 … NB-006) is tracked in the backlog.

## What it is

| Field | Value |
|---|---|
| HF model | `Nanbeige/Nanbeige4.3-3B` (and `-GGUF`, `-Dflash2` siblings on HF) |
| Architecture | `NanbeigeForCausalLM` (`model_type: nanbeige`) |
| Hidden size | 3072 |
| Layers | 22 (× 2 loops = 44 visits per token) |
| Vocab size | 166,144 |
| Attention heads | 48 (`head_dim` 128) |
| KV heads | 8 (GQA, 6:1) |
| Intermediate (MLP) size | 10,752 |
| RoPE theta | 1.2e8 |
| RMS norm eps | 1e-5 |
| `skip_loop_final_norm` | false (final norm applied at end of each pass) |
| `tie_word_embeddings` | false (separate embedding and output head) |

All text projections, the embedding table and the output head are stored as BF16
in the artifact. There are no quantized projections in the BF16 recipe.

## Converter usage

Source-weight conversion runs from the repository root with a Python 3.11 environment
that has PyTorch and NumPy. The `nanbeige_bf16` recipe is an ordinary Python function in
[`tools/convert/nanbeige.py`](../tools/convert/nanbeige.py). `--device cpu` selects CPU
conversion (the default uses CUDA).

```bash
python3 -m tools.convert \
  --model /path/to/Nanbeige4.3-3B \
  --recipe nanbeige_bf16 \
  --device cpu \
  --resource chat_template.jinja=/path/to/chat_template.jinja \
  --out models/nanbeige43-3b.bf16.ninfer
```

The chat template is a resource, not a model weight: it is stored in the artifact and
recovered from `tokenizer_config.json` (see [Tokenizer notes](#tokenizer-notes) below).
The produced artifact's `tokenizer.json` and `tokenizer_config.json` are byte-identical to
the source model's (verified). Like all recipes, `--name` sets the public model name and
does not select kernels; runtime execution is selected from the architecture, configuration
and actual bindings stored in the artifact.

> The recipe file and the `src/models/nanbeige/` forward are part of this change set
> (model slice stacked on the tokenizer slice). The pre-built artifact
> `models/nanbeige43-3b.bf16.ninfer` is produced by the command above.

## Tokenizer notes

Nanbeige uses the **Metaspace** pre-tokenizer, which is a built-in Hugging Face
`tokenizers` pre-tokenizer type — not a custom one. From `tokenizer.json`:

```json
"pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false}
```

Key semantics:

- **Byte-level BPE.** The model is byte-level with a byte fallback for unknown
  codepoints. Byte tokens are stored as uppercase-hex strings (`<0x7F>`, `<0xFF>`) with
  `id = byte + 3`.
- **Whole-text BPE (`split: false`).** Every space (0x20) is replaced with `▁`, a leading
  `▁` is prepended if the text does not already start with one, and the entire transformed
  text is treated as a single segment. This means spaces merge across word boundaries and
  the BPE merges run over the whole text, not per-word.
- **Native pipeline in C++.** The port implements `Pipeline::Nanbeige` in
  `src/models/qwen3_5/frontend/tokenizer.cpp`, mirroring the Hugging Face pipeline so the
  runtime tokenizer is independent of Python.
- **Chat template.** The chat template is recovered from `tokenizer_config.json` (the
  `chat_template` field) and stored as an artifact resource.

Verified: the runtime tokenizer output matches the Hugging Face reference for the test
inputs in `tests/models/qwen3_5/test_nanbeige_tokenizer.cpp`
(`tests/fixtures/nanbeige/tokenizer_encode_golden.json`).

## Verified numerics

The C++ forward was compared against an independent FP32 Hugging Face reference. The
comparison reshapes the raw C++ output bytes as `[T, vocab]` (the C++ tensor is declared
`{vocab, T}` but, under the first-dim-fastest convention, lives in memory as `[T, vocab]`
— see `src/core/tensor.cpp::set_contiguous_strides`). The exact-equal fraction is
~0 (0.000001–0.000003), confirming the reference is a genuinely independent FP32
computation, not a circular copy of the C++ output.

Per-sequence-length metrics, C++ (BF16) vs FP32 HF reference:

| L | max abs diff | mean abs diff | argmax agreement | top-10 overlap | min cosine |
|---|---|---|---|---|---|
| 6  | 0.574 | 0.091 | 1.0000 | 9.50 | 0.999767 |
| 10 | 0.684 | 0.101 | 1.0000 | 9.50 | 0.999706 |
| 19 | 1.271 | 0.102 | 1.0000 | 9.68 | 0.998807 |
| 32 | 1.271 | 0.090 | 1.0000 | 9.75 | 0.998807 |

- **Argmax is exact** (agreement 1.0000) for every length tested, and greedy decoding
  reproduces the HF reference token-for-token (`greedy` agreement 1.0000).
- **Minimum cosine to the FP32 reference is 0.9988** (at L=19 and L=32).
- The mean absolute difference (~0.09–0.10, max 1.27) is consistent with BF16
  quantization of weights/activations against the FP32 reference.

Caveats: these were measured with synthetic tokens (`tokens[1..L]`, `L ∈ {6,10,19,32}`)
and `ProgramLimits{.max_context = 32}`. They do not yet cover real text through the
encoder, long contexts, or greedy continuation beyond 32 tokens — see [Known limits](#known-limits).

## Speed baseline

Measured on a single **CMP 100-210 (16 GiB, SM70)** with the driver
`/tmp/nb_bench.cpp` (full forward over `L` tokens, all 44 visits; 1 warmup + 20
iterations, CUDA-event timed). These are **prefill-style** numbers (the full forward
for a sequence of length `L`), not decode steps.

| L | ms/forward | tok/s (prefill-style) |
|---|---|---|
| 1  | 50.26 | 19.9 |
| 2  | 51.60 | 38.8 |
| 4  | 53.53 | 74.7 |
| 8  | 61.38 | 130.3 |
| 16 | 79.53 | 201.2 |
| 32 | 132.39 | 241.7 |

Caveats:

- Single request, single stream, synthetic tokens (`1 + (i % 1000)`), `max_context = 32`.
- `tok/s` is `L / (ms/forward)`; it rises with `L` because the fixed 44-visit overhead is
  amortized. This is not decode throughput.
- Average over 20 iterations (no median), so it is sensitive to co-tenant noise. Re-run on
  an idle box before quoting as official.
- A 12 GiB V100 OOMs when loading the ~7.9 GiB artifact plus workspace; the numbers above
  are from the 16 GiB card.

## Known limits

- **NB-003 — `max_context > 32` → `std::bad_alloc`.** The `TextProgram` fails to allocate
  when `max_context` exceeds 32. Root cause is under investigation (workspace/arena sizing
  for the attention op and temporaries); not yet resolved. The verification numerics above
  were therefore taken at `max_context = 32`.
- **NB-004 — engine/serve wiring.** The Nanbeige `TextProgram` is not yet wired into the
  engine's serve/streaming path (registry → `plan_load` → `materialize_model` → engine
  program → serve). A read-only design for the wiring is in progress.

Both are tracked in the backlog and are the remaining work before the model can be served
end-to-end.
