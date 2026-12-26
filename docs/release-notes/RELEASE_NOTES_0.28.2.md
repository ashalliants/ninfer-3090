# NInfer-3090 v0.28.2

**On Linux, almost all of the memory a Qwen3.8-27B server reserves for the graphics card is now a kind the kernel leaves alone.** v0.28.1 moved the conversation cache; this release moves the other large buffers, about 2 GiB. Answers and speed are the same.

## What this means for you

- **You run Qwen3.8-27B on Linux, on your own or a rented GPU.** Upgrade if your host is short of free memory or runs other heavy jobs. The kernel has much less of the server's memory to keep trying, and failing, to move. **We have not shown that this makes a slow or stalled server faster**, and it does not speed up a healthy one.
- **You run Muse Glimmer 1.5 with images on Linux.** The buffers that make room for an image and hold its result use the same code and move too. Its image encoder and word table stay as they were.
- **You run another model on Linux.** The same buffers move if it uses `--vision-residency overlay` or, for the Qwen models that share the 27B code, `--hot-embedding-rows`. Otherwise nothing changes.
- **You run Windows.** You do nothing and nothing changes.

No default moved, and the server reserves the same amount of memory as before.

## Breaking changes

None found. A comparison of every `"--flag"` string in the programs and scripts, and of every `NINFER_*` variable, between v0.28.1 and this release shows none added and none removed.

On Linux you may see `cudaHostRegister refused, using cudaHostAlloc` at startup for more buffers than before. It means your system did not allow the new kind of memory, and the server went back to the old kind. Nothing else is lost.

## What moved

The server keeps some things in system RAM where the GPU can reach them directly. The old kind of that memory is shared, and the kernel's memory tidying (compaction) keeps trying to move it. The new kind is private, and compaction skips it.

Measured on Qwen3.8-27B, one RTX 3090, WSL2, with room for four requests at once:

| Shared memory still reserved the old way | v0.28.1 | v0.28.2 |
|---|---:|---:|
| Copy of the GPU memory that images borrow | 1,050 MiB | 0 |
| Image encoder | 284 MiB | 0 |
| Image results, 160 MiB per request slot | 640 MiB | 0 |
| Small buffers, and the GPU driver's own | 78 MiB | 78 MiB |
| **Total** | **2,052 MiB** | **78 MiB** |

With the launcher's one-request settings, which also keep the model's word table in RAM, the total went from 2,210 to 78 MiB.

- **Under forced compaction**, pages of the old buffers were caught mid-move in four of four runs, and of the new ones in none of five. Failed page moves fell from 11,500-25,100 a second to 2,500-5,000.
- **Speed is the same**, two servers each way: a 36,900-token prompt read at 2,413-2,432 tokens/s against 2,401-2,433, and answers ran at 110.6-110.7 tokens/s against 109.8-110.8 on the first test prompt. The first word about a large image took 1.98-2.01 s against 1.97-2.04 s. The text was identical in every run.
- **Startup:** the step after the model file is read took 6.8-7.0 s against 8.6-9.0 s. Reading the file takes over a minute and varies by more than that, so you are unlikely to notice.

## Install and upgrade

- **Windows (RTX 3090):** unpack `ninfer-rtx3090-windows-x64-0.28.2-rtx3090.zip`, run `.\run.bat`.
- **Linux (RTX 3090):** unpack `ninfer-rtx3090-linux-x64-0.28.2-rtx3090.tar.gz`, run `./run.sh`.
- **Linux (Tesla V100):** unpack `ninfer-v100-linux-x64-0.28.2-rtx3090.tar.gz`, run `./run-v100.sh`. The 3090 archives do not start on a V100, and the V100 archive does not start on a 3090.
- Checksums: `SHA256SUMS-v0.28.2-{windows,linux,linux-v100}.txt`.
- Coming from v0.27.0 or earlier? Read the [v0.28.0 notes](https://github.com/ashalliants/ninfer-3090/releases/tag/v0.28.0-rtx3090) first: that release changed what a bare `ninfer-serve model.ninfer` does.

## Verification

Every archive passes its inner and outer checksums, and the notes inside match these.

- **Windows zip** (about 1.3 GB): `ninfer.exe`, `ninfer-serve.exe` and `ninfer_bench.exe` start from an unpacked copy with only Windows on `PATH`. Served on an RTX 3090 with `run.bat`: Qwen3.8-27B answered a sum correctly, and read the text, shape and colour in a 1280 x 720 test image correctly.
- **Linux RTX 3090 tarball** (about 480 MB): built and run under WSL2. The same two requests passed on the RTX 3090 with `run.sh`. The running server held 78 MiB of the old shared memory, as in the table above, and nothing fell back to the old kind. `ldd` shows the same libraries as v0.28.1, and `scripts/check-linux-scripts.sh` passes.
- **Linux Tesla V100 tarball** (about 380 MB): built and dependency-checked only, **not served on a real V100**. `--version` and `--help` run, `ldd` matches v0.28.1's list, and the server holds sm_70 code only (339 images; the 3090 archive holds sm_86 only, 337).
- The notes were completed after these checks, so the archives were packaged again and their checksums, versions and start-up checked again. The requests above were not repeated.
- The full test suite was not run for the release. #883 lists the tests that ran for the change.

## What was not measured

- Whether this helps serving speed on a host whose kernel is busy compacting memory.
- Native Linux and more than one GPU: the change was tested under WSL2 on one RTX 3090.
- The Tesla V100. The change is in its archive too, but the card is away for repair.
- Glimmer's image buffers on Linux in the new memory: no image was sent to it for this release.

## Pull requests

#883 since v0.28.1 (and #882, documentation only).
