# NInfer documentation

Start with the [project README](../README.md) to build NInfer, download a published artifact, and
run the CLI or HTTP server.

## User guides

| Document | Purpose |
|---|---|
| [RTX 3090 Linux build](rtx-3090-linux.md) | Docker and native Ubuntu builds for the `sm_86` applications |
| [RTX 4090](rtx-4090-early.md) | which download to use, what is and isn't tested, measuring your card |
| [Tesla V100](tesla-v100.md) | building and running Qwen3.8-27B and Qwen3.8-Flash-Next on a 32 GB V100 (`sm_70`): requirements, launcher defaults, measured performance, limits |
| [CLI](cli.md) | text, chat-history, image/video input, output streams, sampling, MTP, and common runtime options |
| [HTTP serving](serving.md) | OpenAI Responses/Chat Completions, Anthropic Messages, state, streaming, token counting, authentication, and tool calls |
| [Performance](performance.md) | how fast each model runs on an RTX 3090 and a Tesla V100, and against other engines |
| [Measurement log](performance/measurement-log.md) | every dated benchmark and experiment behind those figures |
| [Models](models.md) | every supported model: download, size, how to run it |
| [Launchers and profiles](launchers.md) | `run` settings, overrides, several users, sharing the card with a desktop |
| [Features, APIs and limits](features.md) | what the server supports and what it does not |
| [KV-cache formats](kv-formats.md) | size, accuracy and speed of each format |
| [Several GPUs](multi-gpu.md) | splitting a model over several cards |
| [Building from source](building.md) | build scripts and the toolchain they need |
| [Weight conversion](weight-conversion.md) | official recipes, custom formats and sources, conversion methods, optional components and artifact output |
| [Perplexity](perplexity.md) | fixed-corpus and custom-text causal perplexity, comparison rules, progress, and reports |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode, and long-context inputs |

The executable `--help` output is the exact source for command-line option spelling and defaults.

## Model artifacts

| Model | Weights | Download | Versioned model card source |
|---|---|---|---|
| Qwen3.6-27B | `groupwise-int` | [Hugging Face](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) | [model card](../model-cards/Qwen3.6-27B-NInfer/README.md) |
| Qwen3.6-27B | `nvfp4` | [Hugging Face](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) | [model card](../model-cards/Qwen3.6-27B-nvfp4-NInfer/README.md) |
| Qwen3.8-27B | `groupwise-int`, RTX 3090 recipe (default) | [Hugging Face](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NInfer-3090) | [model card](../model-cards/Qwen3.8-27B-NInfer-3090/README.md) |
| Qwen3.8-27B | `groupwise-int`, upstream | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | [model card](../model-cards/Qwen3.8-27B-NInfer/README.md) |
| Qwen3.8-27B | `nvfp4` | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | [model card](../model-cards/Qwen3.8-27B-nvfp4-NInfer/README.md) |
| Qwen3.6-35B-A3B | `groupwise-int` | [Hugging Face](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | [model card](../model-cards/Qwen3.6-35B-A3B-NInfer/README.md) |
| Qwen3.8-Flash-Next (preview) | GGUF blocks from the GSQ-RCO IQ2_XS GGUF, exact; n-gram volume beside it | [Hugging Face](https://huggingface.co/WarlaxZ/Qwen3.8-Flash-Next-NInfer-3090/tree/c7dfb9694fc3cb3d40298afbfe2e3a8c172241fa) | [model card](../model-cards/Qwen3.8-Flash-Next-NInfer-3090/README.md) |

## Repository-local guides

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Tools](../tools/README.md)
- [Capability evaluation](../eval/README.md)

## Maintainer references

The active references under [`maintainer/`](maintainer/) record current architecture, model,
artifact, and maintenance contracts. These files are not additional user workflows or installed
API documentation.

[Engine architecture](maintainer/engine-architecture.md) is the single top-level reference. The
other references own narrower contracts:

| Document | Responsibility |
|---|---|
| [Engine architecture](maintainer/engine-architecture.md) | model/config/weight ownership, loading-to-execution flow, requests, scheduling, transactions and graphs |
| [Build system](maintainer/build-system.md) | CMake targets, explicit source ownership, CUDA compilation boundaries, presets and developer configuration |
| [Windows development machine](maintainer/windows-dev-machine.md) | the compiler environment, worktree build trees, ccache and profilers on the maintainer's machine |
| [Sharing the RTX 3090](maintainer/shared-gpu.md) | the GPU lock, slow tests and VRAM spill |
| [Publishing speed figures](maintainer/publishing-speed-figures.md) | where each speed figure appears and how to report it |
| [Artifact container](maintainer/artifact-container.md) | v3 directory, objects, logical bindings, Uses, resources and file framing/sharding |
| [Numeric formats](maintainer/tensor-formats.md) | represented values, codes/scales, conversion arithmetic and numerical interpretation |
| [Storage layouts](maintainer/storage-layouts.md) | packing, plane offsets, padding, encoded sizes and view addressing |
| [Qwen3.5 model](maintainer/qwen3_5-model.md) | Dense/MoE mathematics, instance config, logical parameters, MTP, Vision and state semantics |
| [Inkling-2-Mini model](maintainer/inkling2-model.md) | Looped MoE mathematics, GGUF mapping, the text MVP engine and its validation, V100 plan |
| [Qwen3.8-Flash-Next model](maintainer/qwen4-exp-model.md) | qwen4exp mathematics, logical parameters and the GGUF's stored conventions (M0: runs through the real-artifact test) |
| [DFlash and DFlash2](maintainer/dflash.md) | conditioning, masked draft computation, proposal distributions and backend state |
| [Constrained decoding](maintainer/constrained-decoding.md) | GBNF/JSON/choice/regex, tool policies, masks, speculative transactions and observations |
| [Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md) | core design for continuation, retention, incremental resources, preemption and recovery |
| [Paged KV context store](maintainer/paged-kv-cache.md) | typed pools, pages, replicas, address spaces, reservations and consumer views |
| [ReplaySSM GDN](maintainer/replayssm-gdn.md) | raw transition records and faithful commitment of the verified state prefix |
| [Op development](maintainer/op-development.md) | semantic boundaries, source ownership, numerical qualification and performance evidence |
| [Operational logging](maintainer/logging.md) | log ownership, presentation, severity and data policy |
| [Performance model](maintainer/perf-model.md) | predicting decode and prefill speed from a model's shape without a GPU, what it is calibrated on and what it cannot see |
| [Linear benchmark](maintainer/linear-benchmark.md) | pure Linear measurement, metrics and suites |
| [Linear tuning and reports](maintainer/linear-tuning.md) | tuning ranges, priority points, dispatch tradeoffs and final performance report format |
| [Cutting a release](maintainer/release-process.md) | the release flow, the packagers, smoke tests, and the gotchas that nearly shipped a broken archive |
| [Launcher profiles](maintainer/launcher-profiles.md) | `run`, `download-model` and `package-release`, the serving profile per model, and the measurements behind each default |

Model cards contain official artifact facts and source provenance. The
[conversion guide](weight-conversion.md) is the entry point for making an artifact. Exact config
fields, parameter expansion and native supported domains are maintained by the code linked from
these references.
