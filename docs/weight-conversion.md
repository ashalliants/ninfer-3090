# Weight conversion

NInfer's converter creates `.ninfer` artifacts from local weights and a Python recipe. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Run the commands below from the repository root.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts,
and Qwen3.6-35B-A3B groupwise-int. Update your checkout to the current `master` and
[rebuild NInfer](../README.md#quick-start), then run with Python 3.11:

```bash
python3 tools/upgrade_ninfer_v2_to_v3.py \
  models/qwen3_8_27b_nvfp4.ninfer \
  models/qwen3_8_27b_nvfp4.v3.ninfer
```

The output must use a new path. After upgrading, use it directly or rename it to replace the
original file. Stored weight values and formats are preserved. The upgrade also installs the
matching template from `tools/chat_templates/`. Published SHA-256 checksums apply only to
downloaded files.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default; `--device cpu` selects CPU conversion. The input paths below are placeholders for your
local checkpoint directories.

For Qwen3.6-27B floating-point source weights:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --proposal \
  --name qwen3.6-27b \
  --out models/qwen3_6_27b.ninfer
```

The default Qwen3.8-27B artifact (`download-model qwen38-27b`) is built with the `qwen3_8_27b`
recipe, which needs an importance matrix (see `grouped_search` below; the published artifact used
Unsloth's `imatrix_unsloth.gguf` for this model):

```bash
python3 -m tools.convert   --model /path/to/Qwen3.8-27B   --recipe qwen3_8_27b   --source imatrix=qwen3_8_27b.imatrix.safetensors   --source dflash2=/path/to/Qwen3.8-27B-DFlash2   --components text,vision,mtp,dflash2   --proposal   --name qwen3.8-27b   --out models/qwen3_8_27b.ninfer
```

`--components` defaults to `text`. Include only the optional components you want to distribute.
`--proposal` adds the indexed proposal head used by speculative decoding; it uses the repository's
token ranking and defaults to 131,072 rows. The ordinary full-vocabulary output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `qwen3_6_27b` | Q4/Q5 projections, Q6 vocabulary weights | None |
| `qwen3_8_27b` | `grouped_search` with signed scales; Q4/Q5 projections (attention output, GDN output and MLP down are Q4 in the early layers and Q5 from layer 23, 24 and 30), Q4 embedding, Q6 head | `imatrix` |
| `qwen3_6_35b_a3b` | Q4 experts, Q5/Q6 expert down, Q8 shared/projection weights | None |
| `qwen3_6_27b_nvfp4` | Imported NVFP4, selected BF16 projections, Q8 vocabulary weights | `quantized` |
| `qwen3_8_27b_nvfp4` | Imported NVFP4/FP8, FP8 embedding generated from BF16 | `quantized` |
| `qwen3_8_27b_nvfp4_qad` | NVIDIA's quantization-aware-distilled NVFP4/FP8 mix ([nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD)) imported from ModelOpt naming: NVFP4 codes and scales word for word, FP8 codes word for word with the per-matrix scale rounded to BF16 rows (gain within 2^-8); Q8 embedding generated from its BF16 | `mtp` (Qwen/Qwen3.8-27B's MTP tensors; the export keeps only 11 of 15) |
| `nemochonk` | NemoChonk-Nano-95B-A7B (Mistral 5 Nano) exactly as trained: routed experts kept as their MXFP4 bytes (`mxfp4_up_down_record_v1`), MXFP8 linears stored as their MXFP8 values in BF16, everything else in its own words ([nemochonk-model.md](maintainer/nemochonk-model.md)) | None |
| `bonsai2_27b_ternary` | Imported ternary T2 text tower with Hadamard-rotated Uses; the embedding is T2 too, stored inverse-rotated and restored to the primal basis by the runtime on gather | `ternary` (GGUF) |

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

For a Qwen3.8-27B NVFP4/FP8 artifact with DFlash2:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4 \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4.ninfer
```

For NVIDIA's QAD checkpoint, MTP needs the original model's last shard
(`model-00018-of-00018.safetensors`, with its `config.json` and an index naming that shard's tensors):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B-NVFP4-QAD \
  --recipe qwen3_8_27b_nvfp4_qad \
  --source mtp=/path/to/Qwen3.8-27B-mtp-shard \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b-nvfp4-qad \
  --out models/qwen3_8_27b_nvfp4_qad.ninfer
```

For NemoChonk-Nano-95B-A7B, point `--model` at Mistral's consolidated checkpoint (`params.json`,
`consolidated-*.safetensors`, `tekken.json`). The tokenizer resources are generated from `tekken.json` and the
chat template is `tools/chat_templates/mistral5.jinja`; nothing else is needed. CPU conversion takes about four
minutes and writes 60 GB (46 GB of experts):

```bash
python3 -m tools.convert \
  --model /path/to/NemoChonk-Nano-95B-A7B \
  --recipe nemochonk \
  --components text,mtp \
  --device cpu \
  --name NemoChonk-Nano-95B-A7B \
  --out models/nemochonk-mxfp4.ninfer
```

Vision uses the main source, and so does MTP unless `--source mtp=PATH` supplies a separately trained
head under the checkpoint's `mtp.*` tensor names. DFlash and DFlash2 use the corresponding named
source, supplied as `--source dflash=PATH` or `--source dflash2=PATH`. An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

### MiniCPM5-15B-A2.5B

Use the official BF16 safetensors directory with its tokenizer and chat template.
This text-only recipe uses one dense block followed by 27 sparse blocks. Each sparse
block routes to 16 of 160 experts and adds one ungated shared expert.

```bash
python -m tools.convert --model /path/to/MiniCPM5-15B-A2.5B \
  --recipe minicpm5_15b_a2_5b --components text --out minicpm5.ninfer
```

The recipe stores attention, token embeddings and shared experts in Q8. The output
head and routed down projections use Q6, dense down uses Q5, and the other FFN
projections use Q4. The router correction bias stays in FP32. Use plain generation
on a single device. This recipe does not include a draft model or vision tower.

The sparse decode kernels default to floating-point activations. For experimental
integer dot products on Volta, set `NINFER_MOE_DP4A_D3=1` for gate/up or
`NINFER_MOE_DP4A_D4=1` for down before startup. `NINFER_MOE_DP4A=1` enables
both unless overridden by a stage setting. These process-wide switches change
activation rounding and can change generated tokens. Leave them unset when
comparing against the default route.

### Ternary Bonsai 2 27B

`bonsai2_27b_ternary` ([`ternary.py`](../tools/convert/ternary.py)) builds a Qwen3.8-27B artifact
whose text tower comes from PrismML's `Ternary-Bonsai-2-27B-PQ2_0.gguf`. Every text projection
except the GDN A/B controls, the output head and the token-embedding table are stored as
`t2_g128_fp16`: the ternary codes and their per-128 scales are imported without rounding. Those
matrices are Hadamard-rotated in the checkpoint, so each projection's Uses carry the
`hadamard_signs` auxiliary of its input width (three shared vectors in total), and the runtime
rotates the matching activations. The token table has no Use of its own: the runtime restores each
gathered row to the primal basis with the hidden-width signs that the output head carries. The
recipe also undoes llama.cpp's exporter conventions: GDN value heads return from the tiled to the
grouped order, norms from `1 + w` to `w`, and `ssm_a` to `A_log`. Vision and the frontend
resources come from the vanilla Qwen3.8-27B checkpoint, which shares the geometry. The published
artifact's MTP head and DFlash2 adapter are the ones trained against Bonsai 2 itself
(`ProCreations/Ternary-Bonsai-2-27B-MTP` and `-DFlash2`), so both `--source mtp=` and
`--source dflash2=` are required to reproduce it: without `--source mtp`, MTP falls back to the
vanilla checkpoint's head, and a vanilla DFlash2 adapter is not the one the artifact carries. The
exact revisions are in the model card's `artifact-manifest.json`.
A `--proposal` head gathered from the rotated output head inherits its rotation.

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe bonsai2_27b_ternary \
  --source ternary=/path/to/Ternary-Bonsai-2-27B-PQ2_0.gguf \
  --source mtp=/path/to/Ternary-Bonsai-2-27B-MTP/model_mtp.safetensors \
  --source dflash2=/path/to/Ternary-Bonsai-2-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name bonsai2-27b \
  --out models/bonsai2_27b.ninfer
```

A named source whose path ends in `.gguf` opens as a GGUF file; the recipe validates its header,
tensor set and Hadamard metadata before reading anything.

The same recipe builds **Ternary Bonsai 2.5 27B** from PrismML's
`Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf`. That file adds PrismML's MTP head as block 64
(`qwen35.block_count` 65, `qwen35.nextn_predict_layers` 1): an unrotated full-attention layer whose
projections and `nextn.eh_proj` are ggml Q4_0. With `mtp` in `--components` and no `--source mtp`,
the recipe takes the MTP head from that block: it decodes Q4_0 exactly, undoes the same query/gate
interleave and `1 + w` norms as the text layers, and stores the projections in the MTP head's usual
`q8_g32_fp16` (Q4_0 also has one binary16 scale per 32 values, so the requantisation loses very
little, and the full model verifies every draft anyway). Its GDN A/B controls are F32 rather than
BF16; the recipe accepts them only when every value is BF16-exact.

The published 2.5 artifact nevertheless takes Bonsai 2's MTP head and DFlash2 adapter (ProCreations'),
like the Bonsai 2 artifact: on a Tesla V100 (`ninfer_bench -pg 2048,256 --spec mtp --draft-tokens 3`,
INT8 KV, 2026-11-30) ProCreations' head drafts for 2.5 at 75% acceptance, 3.24 tokens per round
and 85.1 tok/s (the published artifact), against 48%, 2.44 and 64.0 tok/s for PrismML's block-64 head (other NInfer ports of
the block-64 head report the same 0.49-0.51 acceptance). No DFlash2 adapter has been trained
against 2.5. Drop `--source mtp` to build with PrismML's head instead:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe bonsai2_27b_ternary \
  --source ternary=/path/to/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf \
  --source mtp=/path/to/Ternary-Bonsai-2-27B-MTP/model_mtp.safetensors \
  --source dflash2=/path/to/Ternary-Bonsai-2-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name bonsai2.5-27b \
  --out models/bonsai2_5_27b.ninfer
```

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_6_27b


def configure(model, recipe, sources):
    qwen3_6_27b(model, recipe, sources)
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method="grouped_absmax",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.ninfer
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32` | `cast_direct` | Direct words through the source reader |
| `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `grouped_absmax`, `grouped_search` | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `nvfp4` | Supply a custom quantizer | `import_encoded` |
| `ggml_q8_0`, `ggml_q4_k`, `ggml_q5_k`, `ggml_q6_k`, `ggml_iq2_xxs`, `ggml_iq2_xs`, `ggml_iq3_xxs`, `ggml_iq4_nl`, `ggml_iq3_s`, `ggml_iq2_s`, `ggml_iq4_xs`, `ggml_iq1_m`, `ggml_q2_0`, `ggml_nvfp4` | None | `import_encoded` from a GGUF |
| `ggml_rec_iq2_s_q2_0`, `ggml_rec_iq2_xxs_q2_0`, `ggml_rec_iq1_m_q2_0`, `ggml_rec_q2_0_q2_0`, and the IQ3 packs' `ggml_rec_iq2_xs_q2_0`, `ggml_rec_iq2_xs_iq4_nl`, `ggml_rec_iq2_xxs_iq4_nl`, `ggml_rec_iq2_s_iq4_nl`, `ggml_rec_iq3_xxs_q2_0`, `ggml_rec_iq3_xxs_iq4_nl`, `ggml_rec_iq3_s_q2_0`, `ggml_rec_iq3_s_iq4_nl`, `ggml_rec_iq4_xs_iq4_nl`, and the V4.1-Flash IQ2_XXS build's eight (IQ1_M, IQ2_XXS and IQ2_XS gate/up; IQ1_M, IQ2_XXS and IQ2_XS down), and Inkling-2-Mini's `ggml_rec_nvfp4_nvfp4` (layers 0-19, fused gate/up, with per-expert fp32 scales beside the bank) | None | `import_expert_records` from a GGUF expert layer, whose gate/up and down types pick the format (`ggml_rec_q2_0_q2_0`: the MTP drafter's fused gate/up) |

`grouped_absmax` stores one FP16 scale per group and signed integer codes. `grouped_search` stores
the same words but chooses each group's scale by minimizing rounding error weighted by an activation
importance matrix. Its parameters are `imatrix` (a file from `tools.convert.imatrix`) and
`negative_scales`:

```bash
python -m tools.convert.imatrix --gguf imatrix.gguf --config /path/to/Qwen3.8-27B/config.json \
  --out qwen3_8_27b.imatrix.safetensors
```

```python
recipe.assign(name, format="q4_g64_fp16", method="grouped_search",
              parameters={"imatrix": "qwen3_8_27b.imatrix.safetensors", "negative_scales": True})
```

The importance file comes from a llama.cpp `llama-imatrix` run on calibration text; parameters it
does not cover (the embedding and output head) are searched without weights. `fp8_row_maxabs` first
rounds input values to BF16, then produces E4M3FN codes and one BF16 multiplier per row.
`import_encoded` preserves compatible code and scale words, including NVFP4's matrix weight divisor.
It does not dequantize and requantize them.

`python -m tools.convert.allocation` measures, per layer, whether a Q5 projection earns its extra
bits. For the attention output, GDN output and MLP down projections (the roles with both Q4 and Q5
kernels) it scores the imatrix-weighted rounding error at each format and writes an `--override`
file that re-spends the previous layer rule's bytes where the error drops most. The score is a proxy:
confirm a proposed allocation with a KLD or perplexity run before adopting it.
`python -m tools.convert.allocation_activations` gives a second proxy on CPU: it runs the
checkpoint layer by layer on held-out text (needs `transformers`) and measures how much noise each
format adds to the residual stream; pass its output to `allocation --metric activation`. The
`absolute` metric produced the shipped rule (`QWEN3_8_27B_Q5_FROM_LAYER` in `official_recipes.py`);
the `activation` candidate was measured and not adopted. The measurements are in
[quality trade experiments](maintainer/quality-trade-experiments.md) and the files in
[`candidates/`](../tools/convert/candidates/README.md).

The exact numeric and packing rules are in [numeric formats](maintainer/tensor-formats.md) and
[storage layouts](maintainer/storage-layouts.md). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An NVFP4 A4 input requires a positive finite activation divisor. `import_encoded` obtains it from
the selected source, or a recipe supplies it through
`recipe.use(..., auxiliaries={"activation_input_divisor": value})`. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For the Dense groupwise recipe, attention Q/K form one Q4 parent and gate/V form one Q5 parent.
The native fused Op receives two weights. To use the supported single-parent FP8 form, an override
can assign all four projections together:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after `qwen3_6_27b` or `qwen3_8_27b`. It leaves the other parameters
under that recipe. The adapter handles source Q/gate row order; the override works with logical
projections. Changing their representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common weight divisor. Automatic grouping is
limited to built-in methods; custom methods can request explicit groups.

Grouping chooses storage. Model execution code chooses the supported fused implementation. The
loader uploads the stored representation, without repacking an inconvenient arrangement.

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_absmax",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_absmax")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `read_encoded` returning
`EncodedRows`, and the format's required divisor accessors. Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

## Convert a GGUF

A `--model` path ending in `.gguf` selects the GGUF route. It supports Qwen3.8-Flash-Next
(GGUF architecture `qwen4exp`) with the `qwen4_exp_gguf` recipe, which stores every value exactly:
block tensors keep their GGML blocks, BF16 and FP32 keep their words, and the one F16 tensor widens
exactly to FP32. A few direct tensors take the representation their Op reads, still without
rounding: the attention and indexer q/k norms are stored as the BF16 `gamma` of the GGUF's
`1 + gamma` (the converter forms `v - 1` exactly and refuses any value without an exact BF16 gamma
that reproduces `v`), `ssm_norm` and `ssm_conv1d` (F32 words that are BF16 words) as BF16, and
`ssm_conv1d` transposed to `[K, C]`; BF16 projections over one input are packed into one parent
(each hyper-connection mixer's down and inject rows, the GDN a and b rows, the PLE key and value
rows). Each layer's routed experts become one expert bank in
`ggml_expert_record_v1`: one record per expert holding its gate, up and down blocks, the unit the
expert cache moves. Name the first file of a split GGUF; the reader finds the others by their
`-0000N-of-0000M` names and checks the split metadata (a shard holding only metadata, as the first
shard of Unsloth's splits is, is accepted).

```bash
python -m tools.convert \
  --model /models/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --recipe qwen4_exp_gguf --device cpu --out out/qwen4exp.ninfer
```

`--model` also takes an `https://` URL, such as a Hugging Face `resolve` link to the first shard. The
converter then reads each tensor with HTTP range requests and never writes the GGUF to disk. It
retries transient failures and stops rather than write a damaged artifact. Qwen4-35B-A3B converts
this way from Unsloth's Q8_0 GGUF, in 26 minutes at about 60 MB/s, to a 38.6 GB artifact and a
21.8 GB n-gram volume:

```bash
python -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu \
  --model https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --out out/qwen4_35b_a3b_q8_0.ninfer --ngram-out out/qwen4_35b_a3b_q8_0.ngram
```

The same command takes Unsloth's other quants in that repository, by swapping the folder and file name:
`UD-IQ2_S`, `UD-IQ2_M`, `UD-Q2_K_XL`, `UD-IQ3_XXS`, `UD-IQ3_S`, `UD-Q3_K_XL`, `UD-IQ4_XS`, `UD-IQ4_NL`, `UD-Q4_K_S`,
`UD-Q4_K_M`, `UD-Q4_K_XL`, `UD-Q6_K` and `UD-Q6_K_XL`. Of these, only `UD-Q4_K_XL` and Q8_0 have been converted and
served end to end so far; for the others only the converter's header checks and the kernels' tests have run.

### Another quant's n-gram volume

A model can read the n-gram volume of another quant of the same model, for example `UD-Q4_K_XL` weights
with the Q8_0 table. The server takes the row format from the volume's header, but each conversion writes a
random volume id into the artifact and its volume, so the other quant's volume is refused with
`n-gram volume does not hold this artifact's table (row count or volume id differ)`. Give a copy of it the id
of the volume that belongs to your model:

```bash
# A copy, so the Q8_0 model keeps working with its own volume (21.8 GB)
cp --reflink=auto out/qwen4_35b_a3b_q8_0.ngram out/qwen4_35b_a3b_q4_k_xl.q8_0.ngram
# Copy the 16-byte volume id from the Q4 model's own volume. conv=notrunc is required:
# without it dd cuts the file to 60 bytes
dd if=out/qwen4_35b_a3b_q4_k_xl.ninfer.ngram of=out/qwen4_35b_a3b_q4_k_xl.q8_0.ngram \
  bs=1 skip=44 seek=44 count=16 conv=notrunc
ninfer-serve out/qwen4_35b_a3b_q4_k_xl.ninfer --ngram-volume out/qwen4_35b_a3b_q4_k_xl.q8_0.ngram ...
```

At startup the server reports `n-gram table: the volume holds the artifact's rows as ggml_q8_0 (the
artifact's are ggml_iq4_nl)`.

**Only do this between quants of the same model.** The id is what stops a server from reading the wrong table,
and after this change nothing else checks it beyond the row count and row size. For Unsloth's `UD-Q4_K_XL` and `Q8_0` GGUFs of
Qwen4-35B-A3B, 20,480 rows sampled across the table on 2026-12-23 were the same rows in the same order,
quantized differently. The id change was tested on small volumes; the full pairing has not been run on a GPU,
and its effect on quality and speed has not been measured. The Q8_0 volume takes 21.8 GB of disk against
11.7 GB for the IQ4_NL one, and `--ngram-ram-mib` holds about half as many rows per MiB.

### A BF16 n-gram volume for the Q8_0 artifact

The Q8_0 artifact's n-gram volume holds the GGUF's Q8_0 rows, but the PLE table is BF16 in the
checkpoint. The reporter of [issue #771](https://github.com/ashalliants/ninfer-3090/issues/771) measured
the rounding on llama.cpp b13171 (Tesla V100, ISTA-DASLab's IQ3_XXS GSQ-RCO weights): swapping only the
n-gram table from BF16 to Q8_0 changed 2.48% of the top-1 tokens over 16 x 4096 tokens of text (KLD mean
0.0081). NInfer's server returns no log-probabilities for this model, so the KLD has not been measured on
NInfer.

To serve the BF16 table, `tools.convert.ngram_reencode` writes a second volume from a GGUF whose
`per_layer_token_embd.weight` is BF16: `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` in
[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), or
`BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf` in `unsloth/Qwen4-35B-A3B-GGUF` (both 41.0 GB; their rows were
byte-identical in a 6,656-row sample). It checks every row against the Q8_0 volume (each Q8_0 value within
0.6 |d| of the BF16 one, so a GGUF of another table is refused) and gives the new volume the old one's id.
The artifact is not rewritten: the server reads the volume's header and serves the rows in the volume's own
format ([storage layouts Section 12](maintainer/storage-layouts.md#12-the-n-gram-volume-outside-the-artifact)).

```bash
python -m tools.convert.ngram_reencode out/qwen4_35b_a3b_q8_0.ngram Qwen4-35B-A3B-ngram-BF16.gguf \
  out/qwen4_35b_a3b_bf16.ngram
ninfer-serve out/qwen4_35b_a3b_q8_0_vision.ninfer --ngram-volume out/qwen4_35b_a3b_bf16.ngram ...
```

What it costs: 41.0 GB of disk against 21.8 GB, 256 MiB of host RAM for the row cache against 136 MiB, and
`--ngram-ram-mib` holds about half as many rows per MiB. Each row read from disk is still one 4 KiB read,
and the reporter measured no decode or prefill change on a Tesla V100 with the volume on NVMe (issue #771).
A setup that holds most of the Q8_0 table in RAM (`--ngram-ram-mib auto` on the V100's Q5_K/Q6_K build holds
84%) holds under half of the BF16 one, so more rows come from disk; that case has not been measured. Only Q8_0 volumes can be re-encoded: the RTX 3090 artifacts (`UD-IQ4_XS`, `UD-Q4_K_XL`) have IQ4_NL
volumes, which the row check does not decode.
`UD-IQ1_S` to `UD-IQ2_XS`, the three `UD-Q5_K_*` quants and `UD-Q8_K_XL` are refused at conversion, with the
tensor named ([which and why](maintainer/qwen4-exp-model.md#qwen4-35b-a3b-from-unsloths-other-mixes-ud-iq2_s-to-ud-q6_k_xl)).

For images and video add `--mmproj` with Unsloth's vision tower from the same repository
(`mmproj-BF16.gguf`, 0.9 GB; download it first, since the converter reads it in many small
pieces). The tower is Flash-Next's, with its merger projecting to the 35B's width of 2048, and the
artifact grows to 39.5 GB. To give an artifact you already converted a vision tower without
streaming the 60 GB GGUF again, `tools.convert.add_mmproj` writes a new artifact with every object
of the old one copied unchanged plus the tower; the n-gram volume still applies:

```bash
python -m tools.convert.add_mmproj out/qwen4_35b_a3b_q8_0.ninfer mmproj-BF16.gguf \
  out/qwen4_35b_a3b_q8_0_vision.ninfer
```

### Muse Glimmer 1.5 images

`download-model glimmer15` fetches `glimmer15-vision.ninfer`, which has the vision tower. It was made from the
text-only `glimmer15.ninfer` with the same tool; to do that yourself you need four files of the full-precision checkpoint; the whole tower is in the last shard (5.2 GB):

```bash
hf download meta-models/Muse-Glimmer-1.5-30B config.json processor_config.json model.safetensors.index.json \
  model-00012-of-00012.safetensors --local-dir Muse-Glimmer-1.5-30B
python -m tools.convert.add_mmproj models/glimmer15.ninfer Muse-Glimmer-1.5-30B/ models/glimmer15-vision.ninfer
```

The new file is 23.4 GB and holds every object of the old one unchanged. To
convert from scratch instead, add `vision` to `--components` and `--source vision=Muse-Glimmer-1.5-30B/` to the
`glimmer_1_5_int4` recipe.

### A newer MTP drafter

When only the MTP drafter changes upstream (Qwen re-published Qwen4-35B-A3B's MTP weights on 2026-12-07, and
Unsloth's GGUFs changed only in their NextN block, `blk.40.*`), `tools.convert.graft_mtp` rewrites just the
drafter's objects of an artifact you already have, in place: 0.6-0.9 GB instead of streaming the whole GGUF again
and writing a second 25-40 GB copy. The drafter is converted by the same recipe code, so the bytes are the ones a
fresh conversion writes; the directory, every other byte, the artifact id and the n-gram volume stay as they were.
It refuses when anything other than the drafter's values would change (objects, shapes, formats, bindings, the text
config), and saves the old bytes to `--backup` first (`--restore BACKUP` puts them back). Stop any server that has
the artifact open first; the tool refuses while one does.

```bash
R=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve
python -m tools.convert.graft_mtp out/qwen4_35b_a3b_q8_0_vision.ninfer \
  --model $R/main/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --base-model $R/85a51187d937d87d799be9a10fa30732ee31432c/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --backup mtp-backup/
```

`--base-model` (optional) first checks that the artifact's drafter is exactly that source's conversion. An
expert requant made by `tools.convert.requant_experts` keeps its base's drafter, so it takes the same command.

The same recipe takes the other Qwen4 models of this architecture: a dense one (the 27B, whose GGUF
has `feed_forward_length` and `ffn_{gate,up,down}` tensors instead of experts) and models with no PLE
layer (no `ple.*` metadata; the converter then writes no n-gram volume and refuses `--ngram-*`).
Their dense projections must be in a format the engine has a linear route for (IQ4_XS, IQ3_S,
Q4_K-Q6_K, Q8_0); IQ2 and IQ3_XXS types are accepted only for routed experts. The geometry
assumptions and example `llama-quantize` mixes are in
[docs/maintainer/qwen4-exp-model.md](maintainer/qwen4-exp-model.md#qwen4-instances-dense-27b-35b-a3b).

Unsloth's Dynamic v3.1 GGUFs (`unsloth/Qwen3.8-Flash-Next-GGUF`, for example `UD-IQ3_XXS/`) convert
the same way. They store the dense projections, token embedding and output head as Q6_K or Q8_0
(the engine reads both), and some tensors the model reads as BF16 in other types: the router, the
shared-expert score, the GDN `a`/`b` projections and the hyper-connection `inject` rows as F32, the
hyper-connection `down`/`up` mixers and the PLE `key`/`value` projections as Q8_0. The converter
stores all of them as BF16 (`BF16_PARAMETERS` in `tools/convert/qwen4_exp.py`): an F32 source must
already hold BF16 words (any other value is refused), and a Q8_0 source is decoded exactly to FP32
and rounded once to nearest even. That rounding is the only one this recipe makes; the converter
prints how many values it touched, and `tests/convert/qwen4_exp_verify.py` checks every such tensor
against its own integer rounding of the GGUF's values. Everything else is still byte for byte.

The PLE n-gram table is not stored in the artifact. The converter writes it after the artifact as
a separate n-gram volume (storage layouts Section 12), by default `OUT.ngram`; `--ngram-out PATH`
places it elsewhere, for example on another NVMe drive, and refuses to replace an existing file.
The artifact records the volume's geometry and a random 16-byte volume id in its text config
(`ngram_table`). To convert again without rewriting the 29 GB volume, pass `--ngram-reuse PATH`:
the converter adopts that volume's id only if its header matches this table's geometry and 512
rows spread over the table (the first and last included) equal the GGUF's rows byte for byte.

`--mtp-gguf PATH` adds the MTP drafter (component `mtp`, architecture `Qwen4ExpMTP`) from Strata's
`mtp-q2_0.gguf` (GGUF architecture `qwen4exp-mtp`, the checkpoint's `mtp.*` tensors). Its BF16
matrices keep their words; its 512 routed experts keep their Q2_0 blocks as one
`ggml_rec_q2_0_q2_0` bank (the fused `gate_up_proj` holds each expert's gate rows, then its up rows);
the indexer's fused `index_qk_proj` splits into its query and key row blocks. Its norms hold the
checkpoint's raw BF16 gamma widened to F32: the embedding, hidden and attention norms are stored as
those BF16 words (unit-offset RMSNorms), and the three hyper-connection mixer norms as
`fl32(1 + gamma)`, the multiplier the mixer Op takes and the same FP32 sum the text GGUF stores for
every text mixer norm. With the drafter the artifact is 40.1 GB (905 s on this host, n-gram volume
reused); the Engine loads the drafter only for `--spec mtp`.

```bash
python -m tools.convert \
  --model /models/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --mtp-gguf /models/mtp-q2_0.gguf \
  --recipe qwen4_exp_gguf --device cpu --out out/qwen4exp-mtp.ninfer --ngram-reuse out/qwen4exp.ninfer.ngram
```

`--mmproj PATH` adds the vision tower (component `vision`) from the model's
`mmproj-Qwen3.8-Flash-Next-BF16.gguf` (llama.cpp's `qwen3vl_merger` export, GGUF architecture
`clip`). The tower is Qwen3.5's vision encoder (27 blocks of width 1152, a 2 x 2 merger to the text
width 2560, no deepstack), so the component takes Qwen3.5's vision config and parameter names and
it is laid out to bind through the same Vision contract. The converter undoes llama.cpp's split of
the temporal patch convolution (`v.patch_embd.weight` and `.weight.1` stack back into
`[1152, 3, 2, 16, 16]`), splits `attn_qkv` into its query, key and value rows, and maps `v.post_ln`
to the merger's LayerNorm and `mm.0` / `mm.2` to its two projections. Every value is stored as BF16
without rounding: the BF16 matrices keep their words, and the F32 tensors (patch convolution, biases,
LayerNorms, the position table), which hold widened BF16 words, are narrowed after a check that
refuses any value that would round. The mmproj carries no resize bounds, so the vision resources
(`preprocessor_config.json`, `video_preprocessor_config.json`) are the Qwen3.5-family processor
settings, copied from the Qwen3.6 checkpoints' files (the Qwen3.8 checkpoint's own were not available
to compare, so the bounds are assumed to carry over); the converter refuses an mmproj whose patch size, frames, merge size or 0.5/0.5
normalization differ from them. The tower adds 0.86 GB; the server runs it with `--vision`.

```bash
python -m tools.convert \
  --model /models/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --mtp-gguf /models/mtp-q2_0.gguf --mmproj /models/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --recipe qwen4_exp_gguf --device cpu --out out/qwen4exp-mtp-vision.ninfer \
  --ngram-reuse out/qwen4exp.ninfer.ngram
```

The text config uses Infernix's Qwen4Exp keys. The GGUF stores the n-gram hash tables literally
(multipliers, head sizes and offsets); the config records Infernix's derivation parameters (seed
1234, prime base 20,000,000, padding to 128 rows), and the converter refuses a GGUF whose literal
tables differ from that derivation.

The full conversion writes a 39.2 GB artifact (two files) and a 29.1 GB volume; on this fork's
host it took 802 s plus 346 s for the volume, at a peak working set of 0.62 GiB. Nothing loads
the artifact yet: the model loader and its tests arrive in a later change, so the Engine, CLI and
server cannot run it. `--subset dev` writes a
2.9 GB development subset instead: one real tensor of each GGML type, the direct tensors of layers
0, 1 and 3, the expert banks of layers 0, 1 and 8 (one of each record format) and a volume of the
first 4,500 n-gram rows. The reader ([`sources/gguf.py`](../tools/convert/sources/gguf.py)) admits
only F32, F16, BF16 and the registered GGML block types, and reads with bounded positional reads;
the measured peak working set was 0.62 GiB for the subset conversion and 0.60 GiB for a pass of the
whole 29.1 GB n-gram volume through the writer.

The tokenizer resources are synthesized from the GGUF vocabulary and merges. A GGUF cannot record
that a `<|...|>` added token is not special (llama.cpp's converter marks those as control tokens), so
the synthesized `tokenizer.json` marks the FIM and repository tokens special. To keep the
Hugging Face flags, pass the original file with `--resource tokenizer.json=PATH`; the converter
accepts it only if its vocabulary, merges and added tokens equal the GGUF's.

### DeepSeek-V4.1-Flash

A GGUF whose `general.architecture` is `deepseek41` (ISTA-DASLab's GSQ-RCO builds of
DeepSeek-V4.1-Flash-1017) takes the `dsv4_gguf` recipe. Like the Qwen route it stores every tensor exactly:
block tensors keep their GGML blocks, BF16 and F32 keep their words, and each layer's routed experts become
one `ggml_expert_record_v1` bank in that layer's own pair of GGML types (GSQ-RCO picks them per layer; the
IQ2_XXS build uses eight pairs, see [tensor formats](maintainer/tensor-formats.md)). Name the first file of the
split GGUF. The converter checks the whole tensor list against the architecture (an unknown, missing,
misplaced or mis-shaped tensor is refused). It writes no Engram volume unless you ask (`--ngram-out`, below).

**The checkpoint's `tokenizer.json` is required**, because the GGUF alone does not say which added tokens are
special (49 of its control tokens, the tool-call and role markers, are not) or what the pre-tokenizer is. Get it
from `deepseek-ai/DeepSeek-V4.1-Flash-1017` and pass it with `--resource`; the converter accepts it only if the
pipeline is the one the runtime implements and its vocabulary, merges and added tokens agree with the GGUF's
token types. The chat template defaults to the GGUF's; `--resource chat_template.jinja=PATH` (only together
with `tokenizer.json`) replaces it with the checkpoint's. `tokenizer_config.json` and `generation_config.json`
are derived. `--subset`, `--mtp-gguf` and `--mmproj` do not apply and are refused.

```bash
python -m tools.convert \
  --model /models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  --recipe dsv4_gguf --device cpu --out out/dsv4-flash.ninfer \
  --resource tokenizer.json=/models/DeepSeek-V4.1-Flash-1017/tokenizer.json
```

The Engram table (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, the build's last shard: name it
`...-00006-of-00006.gguf` beside the others so the split set is complete) is 110 GB and read a few rows per
token, so it is not stored in the artifact. `--ngram-out PATH` also writes it as a separate volume (one row per
4 KiB read, the rows' GGUF bytes exactly, never replacing an existing file; any drive) and binds the artifact to
that volume's id; `--ngram-reuse PATH` binds to an existing volume of the same table (header, size and 512
sampled rows are checked). Without either the artifact records the volume's geometry but no id.

`ninfer` and `ninfer-serve` load the artifact, one request at a time. They read the Engram table only from a
folder given with `--engram-dir DIR`, not from a volume named here. This writes the folder (about 112 GB):

```bash
python -m tools.convert.dsv4_engram_volume \
  /models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf /models/dsv4-engram
```

Without the folder the model still answers, at reduced quality, and startup says so. The routed experts (132 GB)
stay in the artifact file and are read as they are needed, so put it on the fastest drive that has room. The
[DSV4 plan](maintainer/dsv4-flash-plan.md) has the design, the measurements and what is not done.

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0 or request.rows_per_chunk <= 0:
        raise ValueError("clip and rows_per_chunk must be positive")
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.

## Add a speculative component from another artifact

`tools/artifact/add_component.py` copies one component (its config, objects, bindings and uses) from a
donor artifact into a new copy of a base artifact, byte for byte, without the original sources:

```bash
python3 -m tools.artifact.add_component base.ninfer donor.ninfer out.ninfer --component dflash2
```

Neither input changes, and every base object, binding and use is kept as it was, so the base's own
components decode exactly as before. The component's objects must be its own in the donor, and its
uses may reach the base only through parameters both artifacts bind with the same tensor shape
(DFlash2 reads `text/output_head`). The NVFP4 QAD 27B's DFlash2 drafter was added this way from the
Q4/Q5 build (revision 2026-11-27). A drafter trained against another target accepts differently, so
measure it before you make it a default.

## Resources, files and inspection

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds its image and video processor configs. Resources come from
`--model`, except on the GGUF routes, where they come from the GGUF (Qwen3.8-Flash-Next) or, for
DeepSeek-V4.1-Flash, from the required `--resource tokenizer.json=PATH` (see above); `--resource ROLE=PATH`
replaces a selected resource:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.6 Dense/MoE | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |
| Qwen3.8 | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets remain determined by the architecture
and explicit application/request settings.

The default maximum file size is 32,000,000,000 bytes, including framing. Smaller artifacts remain
one file. Larger artifacts use an entry such as `models/my_qwen.ninfer` plus
`my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`, and so on in the same directory. Pass only the
entry path to NInfer and keep all its recorded parts together. `--max-file-bytes` changes the limit.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. Existing output files are not overwritten.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference. Conversion rejects missing logical
coverage, invalid source geometry, unsupported encodings and invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.
