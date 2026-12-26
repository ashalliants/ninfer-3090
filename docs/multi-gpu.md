# Several GPUs: pipeline stages (`--devices A,B,...`)

`--devices 0,1` splits the model's layers into one pipeline stage per GPU. Each stage owns its
layers whole: weights, the KV cache of its attention layers, the recurrent state of its GDN layers
and the scratch it runs in. The point is memory. A model that does not fit one card, or a context
that does not, spreads across several, and every card's memory is usable for KV.

> **Not yet confirmed on two physical cards in this build.** The current engine has been checked with several stages sharing
> one GPU (`--devices 0,0`). The runs on real pairs of cards [below](#measured-on-two-cards-2026-09-21) used the engine before
> it. Compare the output with one card before you rely on a split.

```
ninfer-serve model.ninfer --devices 0,1
ninfer model.ninfer --devices 0,1,2 --stage-layers 20,22,22 --prompt "..."
```

- **`--stage-layers A,B,...`** sets the layers per stage. Without it the split follows each
  device's free memory, so the first GPU, which also carries the embedding and head, takes fewer
  layers and the most KV cache fits on every card at once.
- **The first GPU also holds the embedding, the output head and the round state.** The last stage
  sends the residual back to it, one extra hop per forward pass.
- **It is a memory feature, not a speed feature.** The stages run in sequence and each reads only
  its own weights, so a single stream decodes about as fast as one GPU, minus the boundary hops.
- **Linux only for real multi-GPU.** Repeating one id (`--devices 0,0`) puts several stages on one
  card, saves no memory, and exercises the whole stage path; it is how the path is tested without a
  second GPU, and it works on Windows too.
- **Check vision on a split with `tools/vision_smoke.py`.** It starts `ninfer-serve` with the flags you give
  it, sends a single image and concurrent multi-image requests, and exits 1 on any failure, for example
  `python tools/vision_smoke.py --exe ./ninfer-serve --model models/qwen3_8_27b.ninfer -- --devices 0,1
  --vision-residency overlay --max-concurrency 2 --max-context 24576 --kv-capacity 49152 --kv-dtype int8`.
  (Releases up to v0.16.0 fail overlay vision on a split with "Paged KV page ranges are only defined for a
  single-rank pool"; resident vision is not affected.)
- **Boundary transfers stage through pinned host memory.** Peer access is not needed, and no
  consumer PCIe pair measured so far offers it. Measured with `tools/tp_probe.cu` on rented 2x A4000
  and 2x 3090 PCIe boxes, a staged transfer took about 0.03 ms at a decode-sized payload and several
  milliseconds at a prefill-chunk-sized one, depending on the slot's link width.

## What works with a split

| | Checked |
|---|---|
| **Models** | Qwen3.8-27B and Muse Glimmer 1.5 on the current engine; Qwen3.6-27B on the earlier one |
| **Drafting** | MTP and DFlash2, or none; DFlash2 tree verification with BF16 or D128 k8i4/rk4v4 KV. The draft stays on the first GPU |
| **KV formats** | `int8` and `rk4v4`; Muse Glimmer's `k8i4`. The others are accepted but have not been checked on a split |
| **Images** | The vision tower stays on the first GPU, resident or with `--vision-residency overlay` |
| **Cache** | Prefix reuse, and pausing and replaying a request when KV runs short |
| **Prefill** | Stage 0 of chunk k+1 overlaps the last stage of chunk k through the staged prefill pipeline (one lane, two stages, text only, no checkpoints/MTP/vision/GDN; `NINFER_PREFILL_PIPELINE=0` turns it off; +~260 MiB DFlash feature slot at chunk 4,096): 98,199-token prompt 734.8 -> 1,199.0 -> 1,311.3 tok/s on 2 x RTX 3060 after GQA-shared k8i4 prompt tiles and cuBLAS Q4_K dequant/epilogue tuning (9,099-token prompt 1,476.8 tok/s) |
| **Long-context decode** | 80/96/112/128-query-row grouped verify tiles (two heads share dequantised KV in tiled prompt; 128-row grouped tiles halve verify KV loads): grouped attention 86.96 -> 74.29 ms at 98,199 tokens (-14.6%); decode 103.1 -> 105.7 tok/s on the 64-token nsys check; SM-aware small-T split plan cuts reduce launches 534 -> 62 |

Qwen3.6-35B-A3B is accepted too, with no split result recorded here.

## What the server refuses

These stop at startup with a message when `--devices` lists more than one stage:

- **Models:** Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling-2-Mini, NemoChonk, MiniCPM5, Nanbeige and
  DeepSeek-V4.1-Flash run on one GPU. So does a model file with Hadamard-rotated weights in a later stage.
- **Drafting:** `--mtp-batch-drafts`.
- **Other options:** LoRA adapters (`--lora`), lossy prefill, control vectors (GGUF `--graft` files), `--numeric-tripwire` and `--hot-embedding-rows`.
- **Windows:** two different GPUs. Only a repeated id such as `--devices 0,0` is accepted there.

**Muse Glimmer 1.5 on 2 x RTX 3060 12 GB, 2026-12-25 (Linux, BF16 KV, --devices 0,1).**
The 21.8 GiB artifact loads: the text weights take 13.9 GiB across the two cards and the vision
tower stays in pinned host RAM (--vision-residency overlay). Text serves at 8,192 tokens of context
with --spec none (prefill 392 tok/s, decode 21.5 tok/s on a 157-token prompt), and an image request
under overlay residency answers correctly at 4,096 tokens. With the tuned profile (DFlash2 on)
device 0 has 2.44 GiB free beside the weights and --fit-context 2048 resolves 3,072 tokens, so the
split with drafting on this pair is memory-bound: the default stage split leaves rank 0 the binding
device. DFlash2 tree verification also runs on the split with BF16 and D128 k8i4/rk4v4 KV (`--draft-tree on`, and `auto` where supported): a
165-token prompt decoded at 113.7 tok/s (54 of 120 drafts accepted, 45%) at 3,072 tokens of
context.

**Muse Glimmer 1.5 with quantized KV on 2 x RTX 3060 12 GB, 2026-12-25 (Linux, `k8i4`, `--devices 0,1`).**
Glimmer's `k8i4` cache (int8 keys, int4 values; the only quantized cache its D128 attention profile
takes) runs on the split and cuts KV to 408 bytes a token a layer, 21 KB a token against 52 KB for
BF16. `--profile tuned --kv-dtype k8i4 --stage-layers 19,33 --fit-context 16384` fits 38,912 tokens
of context beside DFlash2 and the overlay vision tower; a 165-token prompt at 19,33 decoded at
126.8 tok/s (41 of 66 drafts accepted) and prefilled at 400 tok/s. `tools/vision_smoke.py` passes on
the split (--stage-layers 20,32, 32,768 tokens, tuned profile): single-image, two concurrent
six-image requests twice, and one follow-up image. The layer split decides how much fits:

| `--stage-layers` | Fitted context | GPU 0 / GPU 1 used |
|---|---|---|
| (automatic) | fails at the 16,384 fit floor: needs 3.14 GiB beside the weights, 2.42 GiB free on device 0 | |
| 17,35 | fails: needs 2.45 GiB, 2.69 GiB free on device 1 | |
| 18,34 | 32,768 | 9,553 / 10,919 MiB |
| 19,33 | 38,912 | 9,879 / 10,739 MiB |
| 20,32 | 32,768 | 10,089 / 10,355 MiB |
| 21,31 | 32,768 | 10,359 / 10,073 MiB |

20,32 holds the same memory on both cards within 266 MiB; 19,33 skews 860 MiB towards GPU 1 and
fits the most context. The tower is in neither count: with `--vision-residency overlay` it is
pinned in host memory and only borrows a window for each image.

At the full 262,144-token context the KV cache is 52 layers x 408 B x 262,144 = 5.18 GiB (2.19 GiB
on a 22-layer rank 0, 2.99 GiB on the 30-layer rank 1), so the working set matters: the same
k8i4/tuned run with the default `--prefill-chunk 4096` and CUDA graphs stops at 38,912 tokens.
`--prefill-chunk 512` frees the 1.78 GiB prefill workspace (0.24 GiB at 512) and
`--no-cuda-graph` frees the 1.66 GiB graph allowance (another ~1 GiB on rank 1), and then 262,144
tokens fit and serve:

    ninfer-serve glimmer15-vision.ninfer --profile tuned --devices 0,1 --kv-dtype k8i4         --stage-layers 22,30 --prefill-chunk 512 --no-cuda-graph         --max-context 262144 --fit-context 16384

KV 262,144 tokens (4,096 pages), runtime 2.43 GiB, GPU 10,969 / 11,113 MiB (the same within
144 MiB, ~1 GiB free each); a 4,246-token prompt prefilled at 650 tok/s and decoded at 168 tok/s
(DFlash2 accepted 28 of 31 drafts), a 165-token prompt at 394 / 150 tok/s. 21,31, 23,29 and 24,28
also fit 262,144 (runtime 2.33 / 2.53 / 2.63 GiB on rank 0). With CUDA graphs on and
`--prefill-chunk 512` the fit stops at 141,312 tokens; eager with `--prefill-chunk 4096` stops
at 123,904. A sliding-window KV ring for the 39 sliding layers would cut the 262,144-token KV from
5.18 GiB to ~1.36 GiB (13 global layers) and buy back the graph and workspace room.

## Measured on two cards (2026-09-21)

These runs came before the current context engine and have not been repeated on it. Two rented Linux boxes (Qwen3.6-27B, int8 KV, no peer access on either): on 2x RTX 3090
(PCIe 3.0 x16) greedy output is byte-identical to one card, decode is 48.5 tok/s against 46.9 on one
card (105.3 against 100.2 with MTP3), prefill is unchanged, and `--kv-capacity auto` resolves the
full 262,144-token context that one 24 GB card refuses. On 2x RTX A4000 the 27B runs at 262,144
tokens with 24.1 tok/s decode (52.6 with MTP3) and 825 tok/s prefill. The tables, the cases checked
and the design are in the [maintainer doc](maintainer/pipeline-parallel-plan.md).
