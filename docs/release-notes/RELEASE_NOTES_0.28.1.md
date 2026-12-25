# NInfer-3090 v0.28.1

**Meta's Muse Glimmer 1.5 now reads images on an RTX 3090, with no loss of text speed, and Linux servers keep their conversation cache in a kind of memory the kernel leaves alone.** Everything else serves as it did in v0.28.0.

## What this means for you

- **You run Muse Glimmer 1.5 and want to send it screenshots or photos.** Download the new model file with `download-model glimmer15` (21.8 GiB), then `run glimmer15` turns images on by itself. A new 1280 x 720 screenshot gets its first word in about 1.6-1.7 s; asking again about the same image takes a fraction of a second. Text answers are as fast as before and one request still gets 65,536 tokens of context.
- **You already have the text-only Glimmer file.** It still runs exactly as before, and the launcher tells you where to get the one that sees images. The text model inside both files is the same.
- **You run `glimmer15-uncensored`.** It reads images too, with the new file.
- **You run a server on Linux with several long conversations.** The cache that keeps conversations in RAM now uses private memory instead of shared memory. On one busy Linux server the old kind had the kernel trying, and failing, to move about 170,000 memory pages a second. **We have not shown that this fixes a slow or stalled server**, and it does not make a healthy one faster (see below).
- **You run any other model, or Windows without Glimmer.** You do nothing and nothing changes.

## Breaking changes

None found. A comparison of every `"--flag"` string in the programs and scripts, and of every `NINFER_*` variable, between v0.28.0 and this release shows none added and none removed. Four things behave differently:

- **`download-model glimmer15` now fetches `glimmer15-vision.ninfer`** (21.8 GiB, was 18.3 GiB for `glimmer15.ninfer`). If a script of yours names the old file, it keeps working with the copy you have.
- **Glimmer turns images on when the model file has them**, in the launchers and in a bare `ninfer-serve glimmer15-vision.ninfer`. The image encoder takes about 3.6 GiB of system RAM, not VRAM. `NINFER_VISION=off` leaves it out.
- **With two or four requests at once, or with drafting off, images cost Glimmer 1,024 tokens** of the context the requests share.
- **On Linux, a new message can appear at startup:** `cudaHostRegister refused, using cudaHostAlloc`. It means your system did not allow the new kind of memory and the server went back to the old kind. Nothing else is lost.

## Muse Glimmer 1.5 with images

Measured on one RTX 3090 at 315 W, native Windows 11, the launcher's settings, one request at a time, each image new to the server:

| Image | Reading the image | First word |
|---|---:|---:|
| 640 x 480 | 0.25 s | 0.70-0.75 s |
| 1280 x 720 | 0.85 s | 1.58-1.74 s |
| 1920 x 1080 | 2.08 s | 3.41-3.58 s |
| 4000 x 3000 (scaled down) | 3.24 s | 5.46-5.59 s |

- **Text speed is unchanged:** the same three answers ran at 162-197 tokens/s with images on and 162-196 with them off.
- **Images work in user messages and in tool results**, so an agent that takes screenshots can use it. Images above 3.2 megapixels are scaled down. `--vision-max-merged` makes them smaller and faster.
- **No video.** A request with a video is refused with a clear message; send frames as images.
- **Accuracy:** the encoder runs at the precision Meta ships (BF16). Against a full-precision reference, its error was at most 6% larger than that of Hugging Face Transformers at the same precision, on six image shapes.
- v0.28.0 can load the new file, but only for text.

## The conversation cache on Linux

The server keeps recent conversations in system RAM (the Host context cache) so a follow-up does not read everything again. On Linux that block is now private memory registered with the GPU driver, instead of shared memory from it.

- **Why:** the kernel's memory tidying (compaction) skips the new kind and kept retrying the old kind. In a local test that forced compaction, pages of the old kind were caught mid-move in five of six runs, and of the new kind in none of six.
- **Speed is the same**, measured on Qwen3.8-27B, RTX 3090, WSL2: prompts read at 2,485-2,505 tokens/s against 2,483-2,498, three test answers were within noise of each other with identical text, and the first word after switching conversations took 3.9 s in both. Reserving 12 GiB at startup took 9.6-11.0 s against 13.0-14.0 s.
- **What is not known:** the server that led to this had stalls, but single requests on it ran at normal speed while the kernel was still failing about 157,000 times a second, so the link to the stalls is unproven.
- This applies to the Tesla V100 archive as well. Windows is unchanged. The separate pinned memory that Qwen4, Flash-Next and NemoChonk use for their experts has not moved.

## Also fixed

- `ninfer-multi-gpu-probe`, a developer tool built from source, links again.
- The README is much shorter, and speeds for every model are in one place you can look things up in: [docs/performance.md](https://github.com/ashalliants/ninfer-3090/blob/master/docs/performance.md).

## Install and upgrade

- **Windows (RTX 3090):** unpack `ninfer-rtx3090-windows-x64-0.28.1-rtx3090.zip`, run `.\run.bat`.
- **Linux (RTX 3090):** unpack `ninfer-rtx3090-linux-x64-0.28.1-rtx3090.tar.gz`, run `./run.sh`.
- **Linux (Tesla V100):** unpack `ninfer-v100-linux-x64-0.28.1-rtx3090.tar.gz`, run `./run-v100.sh`. The 3090 archives do not start on a V100, and the V100 archive does not start on a 3090.
- Checksums: `SHA256SUMS-v0.28.1-{windows,linux,linux-v100}.txt`.
- Coming from v0.27.0 or earlier? Read the [v0.28.0 notes](https://github.com/ashalliants/ninfer-3090/releases/tag/v0.28.0-rtx3090) first: that release changed what a bare `ninfer-serve model.ninfer` does.

## Verification

Every archive passes its inner and outer checksums, and the notes inside match these.

- **Windows zip** (about 1.3 GB): `ninfer.exe`, `ninfer-serve.exe` and `ninfer_bench.exe` start from an unpacked copy with only Windows on `PATH`. Served on an RTX 3090 with `run.bat`: Qwen3.8-27B answered a chat request, and Glimmer answered one and read the text, shape and colour in a 1280 x 720 test image correctly.
- **Linux RTX 3090 tarball** (about 480 MB): built and run under WSL2. The same three requests passed on the RTX 3090 with `run.sh`, and the server's conversation cache was in the new private memory. `ldd` shows the same libraries as v0.28.0, and `scripts/check-linux-scripts.sh` passes.
- **Linux Tesla V100 tarball** (about 380 MB): built and dependency-checked only, **not served on a real V100**. `--version` and `--help` run, `ldd` matches v0.28.0's list, and the server holds sm_70 code only (339 images; the 3090 archive holds sm_86 only, 337).
- The notes were completed after these checks, so the archives were packaged again and their checksums, versions and start-up checked again. The requests above were not repeated.
- The full test suite was not run for the release. The pull requests list the tests that ran for each change.

## What was not measured

- Nothing ran on a Tesla V100 for this release: the card is away for repair. Glimmer has not been tried on one.
- The new Linux memory was tested under WSL2 only, up to 12 GiB and on one GPU. Native Linux, larger caches and several GPUs were not tested.
- Flash-Next shares the image code that changed. It was compiled, but no image was sent to it.

## Pull requests

#878, #879 and #880 since v0.28.0.
