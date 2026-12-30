# RTX 4090

**Use the RTX 3090 download.** There is no separate RTX 4090 version: follow the [quick start](../README.md#quick-start) as it
stands. Every model that fits the RTX 3090's 24 GB fits the 4090's, with the same settings.

- **Why it runs.** CUDA runs a program built for the 3090 (compute capability 8.6) on the 4090 (8.9).
- **What a 4090 build would add: nothing yet.** Neither card has the FP8 or FP4 tensor cores the newest kernels need, so both use the same
  kernels. The source differs only in how a few FP8 and NVFP4 weight values are unpacked.
- **What we haven't done.** We test and tune on an RTX 3090 and a Tesla V100. No current release has been measured on a 4090,
  and nothing is tuned for it, so the speeds in this project's tables are not 4090 speeds.

If you run one, [open an issue](https://github.com/ashalliants/ninfer-3090/issues) with what you see, good or bad.

## Measure your card

From a [source checkout](building.md), with the server from the release archive and nothing else using the GPU:

```bash
NINFER_BENCH_SERVER=/path/to/ninfer-serve NINFER_BENCH_MODEL=/path/to/qwen3_8_27b.ninfer \
  ./scripts/benchmark-qwen38-3090.sh
```

It serves Qwen3.8-27B to one, two, four and eight requests at once and writes the speeds under `benchmark_results/`. On Windows, set
`SERVER` and `MODEL` at the top of `scripts\benchmark-qwen38-3090.bat` and run it.

## Build for the 4090

Only useful when working on the kernels:

```bash
./scripts/build.sh --arch 89 --build-dir build-sm89      # Windows: .\scripts\build.ps1 -Arch 89 -BuildDir build-sm89
```

Use a build folder of its own: a folder holds one architecture.

## Early measurement (15 August 2026, v0.6)

The one time this project ran on a 4090, months of speed work ago: a rented card, CUDA 12.8.93, an `sm_89` build, Qwen3.8-27B in INT8 with
`int8` KV, MTP3 drafting and greedy output, 1,024 tokens a request. Kept as proof that it runs, not as today's speed.

| Requests at once | End to end, total | Decode, total | Mean first token | Peak VRAM |
|---:|---:|---:|---:|---:|
| 1 | 102 tok/s | 103 tok/s | 112 ms | 18,250 MiB |
| 2 | 162 tok/s | 166 tok/s | 160 ms | 18,562 MiB |
| 4 | 193 tok/s | 199 tok/s | 295 ms | 19,184 MiB |
| 8 | 300 tok/s | 315 tok/s | 644 ms | 20,708 MiB |
