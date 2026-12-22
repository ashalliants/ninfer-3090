# NInfer tools

`tools/` contains artifact conversion and inspection, benchmark orchestration, and serving smoke
checks. To download and run an existing artifact, start with the [project README](../README.md).
To build your own weights, use the [weight conversion guide](../docs/weight-conversion.md).

Run commands from the repository root with a Python environment containing the dependencies
for the selected tool. The maintained environment uses Python 3.11.

Python tools are independent of CMake; there is no `NINFER_BUILD_TOOLS` option.

## Task index

| Task | Location |
|---|---|
| Convert weights with an official or custom recipe | [`convert/`](convert/); [user guide](../docs/weight-conversion.md) |
| Inspect artifact metadata and objects | [`artifact/inspect.py`](artifact/inspect.py) |
| Regenerate the GGML lookup tables or golden decoder fixtures from ggml b11316 | [`artifact/gen_ggml_tables.py`](artifact/gen_ggml_tables.py), [`artifact/gen_ggml_fixtures.py`](artifact/gen_ggml_fixtures.py) |
| Regenerate the MXFP4 expert-bank decoder fixture (`tests/fixtures/mxfp4`) | [`artifact/gen_mxfp4_fixture.py`](artifact/gen_mxfp4_fixture.py) |
| Count the bytes one decoded token reads (roofline denominator) | [`decode_byte_accounting.py`](decode_byte_accounting.py) |
| Predict decode and prefill speed from a model's shape, with no GPU (where do the bytes go, what is a what-if worth, which levers rank highest) | [`perf_model.py`](perf_model.py); [guide](../docs/maintainer/perf-model.md) |
| Find the kernel families running well below the card's bandwidth, from an `nsys` capture | [`kernel_bandwidth.py`](kernel_bandwidth.py), after `scripts/sweeps/decode-step-profile.sh` |
| Predict Flash-Next decode: expert-cache hit rate, MTP, and whether two lanes beat MTP | [`flash_next_perf_model.py`](flash_next_perf_model.py) |
| Compare two Flash-Next builds on the same texts from their `--dump-logits` files: perplexity, top-1 accuracy, paired NLL difference with its error, top-token agreement, KL | [`flash_next/compare_dumps.py`](flash_next/compare_dumps.py) |
| Summarise a Flash-Next `ninfer-serve` benchmark log: median decode and prefill tok/s at 1K, 8K and 30K prompts | [`flash_next/bench_summary.py`](flash_next/bench_summary.py) |
| Replay a recorded expert-routing trace through the VRAM expert cache's LFRU policy and a windowed-statistics alternative (hit rate, promotions per token, cold start). No real trace is committed; the file documents how to record one | [`expert_cache_sim.py`](expert_cache_sim.py), test `test_expert_cache_sim.py` |
| Scope DeepSeek V4.1-Flash with no weights: fetch safetensors headers by range request, size every tensor and tier, check a GGUF build's published size, a NumPy reference for the FP4 experts / router / Engram rows with golden vectors, and the converter's config and tensor map for a V4.1-Flash GGUF ([`convert/dsv4.py`](convert/dsv4.py), headers by range request in [`dsv4/gguf_headers.py`](dsv4/gguf_headers.py)) | [`dsv4/`](dsv4/); [plan](../docs/maintainer/dsv4-flash-plan.md) |
| Run NemoChonk Nano (Mistral 5 Nano) on the CPU from the official safetensors: the PyTorch spec of every op (wide residual, Gated DeltaProduct, DSA sparse MQA and indexer, latent MXFP4 MoE, MTP, the trained MXFP8 / FP8 fake-quant), greedy chat generation and golden fixtures (`--dump`) | [`nemochonk/reference.py`](nemochonk/reference.py) |
| Predict V4.1-Flash decode and prefill on a 3090 with VRAM / RAM / SSD expert tiers, from the measured routing curve | [`dsv4_perf_model.py`](dsv4_perf_model.py) |
| Measure the card's sustained memory bandwidth | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu) |
| One-time upgrade of official v2 artifacts | [`upgrade_ninfer_v2_to_v3.py`](upgrade_ninfer_v2_to_v3.py), with positional `INPUT OUTPUT` paths |
| Run benchmark matrices | [`bench/`](bench/README.md) |
| Check two builds give the same greedy tokens | [`bench/greedy_identity.py`](bench/README.md#greedy-identity-between-two-builds-greedy_identitypy) |
| Keep direct stderr writes under `src/` from growing | [`check_stderr_logging.py`](check_stderr_logging.py); [logging policy](../docs/maintainer/logging.md#direct-stderr-ratchet) |
| Measure external Serve TTFT | [`bench/ttft/`](bench/ttft/README.md) |
| Exercise a resident HTTP server | [`smoke/serve_contract.py`](smoke/serve_contract.py) |
| Exercise thinking preservation through a managed server | [`smoke/serve_thinking_preservation.py`](smoke/serve_thinking_preservation.py) |
| Measure the physical HBM read/copy ceiling | [`hbm_bandwidth_probe.cu`](hbm_bandwidth_probe.cu); [build command](#standalone-hbm-probe) |

## Standalone HBM probe

This maintainer probe has an explicit standalone CUDA build, independent of the CMake benchmark
targets. Build it with the project's CUDA toolkit and run it from the repository root:

```bash
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_86 tools/hbm_bandwidth_probe.cu \
  -o build/hbm_bandwidth_probe
./build/hbm_bandwidth_probe
```

## Artifact workflow

The common converter reads selected local sources and writes a `.ninfer` artifact plus its
`.conversion.json` report. These examples include the optional weights used by the official
artifacts. The input paths are placeholders for local checkpoint checkouts:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b --components text,vision,mtp --proposal \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-27b \
  --out out/qwen3_6_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b --components text,vision,mtp,dflash2 --proposal \
  --source imatrix=/path/to/qwen3_8_27b.imatrix.safetensors \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --name qwen3.8-27b \
  --out out/qwen3_8_27b.ninfer

python3 -m tools.convert \
  --model /path/to/Qwen3.6-35B-A3B-base \
  --recipe qwen3_6_35b_a3b --components text,vision,mtp,dflash --proposal \
  --source dflash=/path/to/Qwen3.6-35B-A3B-DFlash \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --name qwen3.6-35b-a3b \
  --out out/qwen3_6_35b_a3b.ninfer
```

Inspect a result:

```bash
python3 -m tools.artifact.inspect out/qwen3_6_27b.ninfer --objects
```

Recipes, mixed sources, custom methods, resources and sharding are described in the
[conversion guide](../docs/weight-conversion.md). Numeric formats, layouts and framing are defined
by the references linked from the [documentation map](../docs/README.md).

## Benchmark orchestration

`tools/bench/run_ninfer_bench_matrix.py` builds and runs the public-Engine benchmark matrix and
writes ignored local reports below `profiles/bench/`:

```bash
python3 tools/bench/run_ninfer_bench_matrix.py --preset core --dry-run
python3 tools/bench/run_ninfer_bench_matrix.py --preset core
```

See [`tools/bench/README.md`](bench/README.md) and [`bench/README.md`](../bench/README.md) for the
orchestrator and executable contracts.

For request-arrival latency, use the managed Qwen3.8-27B NVFP4/FP8 TTFT campaign. Its measurement
runner remains an external-only HTTP client; the separate controller owns Serve lifecycle and
artifacts. See [`tools/bench/ttft/README.md`](bench/ttft/README.md).

## Serving smoke

After starting `ninfer-serve` in another terminal:

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 \
  --model qwen3.6-27b
```

The client exercises OpenAI, Anthropic, streaming, usage, multimodal, and tool-call response
surfaces against the resident process.

For typed rewrite-checkpoint and thinking-history behavior, the managed smoke script launches a
real server and consumes the repository fixture:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/qwen3_6_27b.ninfer --backend mtp
```
