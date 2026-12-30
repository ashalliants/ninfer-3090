#!/usr/bin/env bash
set -euo pipefail

# Downloads one pinned model artifact, verifies it, and only then promotes it to its final name.
#
#   download-model.sh <model>
#
#   qwen38-27b       Qwen3.8-27B, 17.7 GiB. Recommended. The default 27B for every benchmark in this
#                    repository.
#                    This fork's own conversion (WarlaxZ/Qwen3.8-27B-NInfer-3090, recipe
#                    qwen3_8_27b): the imatrix-weighted grouped_search encoder, a 4-bit embedding, a
#                    6-bit head, and mixer outputs and MLP down at 4 bits in the early layers and 5 bits
#                    from layer 23, 24 and 30 on. It carries the
#                    vision, MTP and DFlash2 weights, so one file serves --vision, --spec mtp and
#                    --spec dflash2. Executables older than the 5120x17408 Q4 linear_add route refuse
#                    it at startup. Figures published before 2026-10 were measured against the
#                    upstream neroued pin 1cbd84e7 (v2 18dfc887), 19.0 GiB.
#   qwen38-27b-qad   Qwen3.8-27B from NVIDIA's NVFP4 QAD checkpoint, 19.0 GiB
#                    (WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100, recipe qwen3_8_27b_nvfp4_qad): the same
#                    model as qwen38-27b, quantization-aware distilled by NVIDIA so its NVFP4/FP8 weights
#                    track BF16 more closely (lower perplexity than qwen38-27b on every domain measured),
#                    but slower to decode. Carries vision, MTP and (revision 2026-11-27) the Q4/Q5 build's
#                    DFlash2 drafter (NINFER_SPEC=dflash2). Measured on the Tesla
#                    V100; not yet on the RTX 3090. Needs a build from master after 2026-11-26.
#   bonsai2-27b      Ternary Bonsai 2.5 27B, 8.9 GiB (Bonsai 2 until 2026-11-30). Prism ML's ternary
#                    Qwen3.8-27B (2.125 bits per
#                    weight, Hadamard-rotated) converted by this fork's bonsai2_27b_ternary recipe
#                    (WarlaxZ/Ternary-Bonsai-2-27B-NInfer-3090), with the MTP and DFlash2 heads
#                    ProCreations trained on Bonsai 2, the vision tower and a proposal head. Needs this
#                    fork's t2_g128_fp16 weight format: older executables refuse it at startup.
#   qwen36-27b       Qwen3.6-27B groupwise-int, 16.3 GiB, target_key qwen3_6_27b. A different model
#                    family from qwen3_8_27b, which is why having the latter does not satisfy the
#                    former: four real-model tests -- ninfer_qwen3_6_27b_prefix_real_test,
#                    _score_real_test, _load_plan_test and the Qwen3.6 27B half of the engine suite --
#                    skip without it.
#   qwen36-35b-a3b   Qwen3.6-35B-A3B, 21.2 GiB, the RTX 3090-compatible vision model. The official v3
#                    artifact revision: its artifact-manifest.json lists the text, vision, mtp and
#                    dflash components, and the DFlash bundle (from z-lab/Qwen3.6-35B-A3B-DFlash) is
#                    what --spec dflash needs.
#   qwen38-flash-next  Qwen3.8-Flash-Next (preview; the server runs it on Windows only), this fork's
#                    exact conversion of the ISTA DASLab GSQ-RCO IQ2_XS GGUF with Strata's MTP drafter
#                    and the vision tower (WarlaxZ/Qwen3.8-Flash-Next-NInfer-3090). Three files: the
#                    model, its .part-0001 continuation (both read once, at load) and the 27.1 GiB
#                    n-gram volume, read on every prompt. NINFER_NGRAM_DIR, or the answer to a question
#                    on a terminal, puts the volume in another folder (default: beside the model): a
#                    faster drive, since prefill from NVMe measured 1.1-1.4x that from a SATA SSD.
#                    The launcher is then told with NINFER_NGRAM_VOLUME, which the script prints.
#   inkling2-mini    Inkling-2-Mini (Tesla V100 32 GB or RTX 3090, Linux), 22.3 GiB: this fork's exact conversion of
#                    Unsloth's UD-Q8_K_XL GGUF with the model's DSpark drafter and vision tower
#                    (WarlaxZ/Inkling-2-Mini-NInfer-V100). One file serves --vision and --spec dspark.
#                    Also fetches Inco's DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2, Apache-2.0, 944 MiB)
#                    into inkling2-dflash2/ beside it, for --spec dflash2 --draft-model <that folder>, the
#                    fastest drafter. NINFER_DFLASH2=off skips it.
#   qwen4-35b-a3b    Qwen4-35B-A3B (Tesla V100 32 GB, Linux; not run on the RTX 3090), this fork's exact
#                    conversion of Unsloth's Q8_0 GGUF (Apache-2.0) with the MTP drafter and the vision
#                    tower (WarlaxZ/Qwen4-35B-A3B-NInfer-V100). Three files: the model, its .part-0001
#                    continuation (36.8 GiB together, read once, at load) and the 20.3 GiB n-gram volume,
#                    read on every prompt, so keep it on NVMe (NINFER_NGRAM_DIR, as for Flash-Next).
#                    Also fetches RadixArk's DFlash2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2, 754 MiB) into
#                    qwen4-35b-a3b-dflash2/ beside it, which drafts beside MTP (V100: +22% on code and
#                    thinking, +67% on greedy maths). NINFER_DFLASH2=off skips it.
#                    Serve it with scripts/run-v100.sh qwen4-35b-a3b.
#   glimmer15        Muse Glimmer 1.5 30B (RTX 3090), 21.8 GiB: Meta's INT4 QAT checkpoint, its codes
#                    re-encoded as Q4_K unchanged, with Meta's DFlash2 drafter converted in
#                    (WarlaxZ/Muse-Glimmer-1.5-30B-NInfer-3090, recipe glimmer_1_5_int4). Text and
#                    images. Serve it with scripts/run.sh glimmer15.
#   glimmer15-uncensored  glimmer15 plus an 8 MB LoRA adapter that removes most refusals
#                    (grumd0/Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA, Apache-2.0). Serve it with
#                    scripts/run.sh glimmer15-uncensored.
#   nemochonk        Mistral 5 NemoChonk-Nano-95B-A7B (RTX 3090, preview), 55.7 GiB in two files: the
#                    official MXFP4 checkpoint converted losslessly, its routed experts byte for byte, with
#                    the MTP layer (WarlaxZ/NemoChonk-Nano-95B-A7B-NInfer-3090, recipe nemochonk). Two
#                    files: the model and its .part-0001 continuation. The experts are read from them
#                    while it serves, so keep them on NVMe. Text only, one request at a time. Serve it
#                    with scripts/run.sh nemochonk.
#
# To repin a model, edit its block below: take the size and sha256 from what HuggingFace reports for
# the new revision (X-Linked-Size and X-Linked-ETag on the resolve URL, or the revision's
# artifact-manifest.json), and for qwen36-35b-a3b check the manifest still lists a dflash component.
# Changing a pin makes the staging hazard below live rather than hypothetical.
#
# Environment: NINFER_MODEL_DIR (default: models/ beside this script), NINFER_SKIP_SHA256=1 to accept
# a file on size alone. qwen38-27b also fetches the private `godmode` graft when HF_TOKEN (or
# `hf auth login`) grants access to it; NINFER_GRAFT_DIR and NINFER_GRAFTS=off as in run.bat.
#
# Uses aria2c (16 parallel ranges) when it is on PATH, since single-stream curl against these
# artifacts has been observed to throttle to ~1 MB/s or stall outright; falls back to curl
# otherwise. `apt-get install aria2` / `brew install aria2` to opt in.

usage() {
  printf 'usage: %s <model>\n\n  qwen38-27b (recommended)\n  qwen38-27b-qad (NVIDIA NVFP4 QAD: higher accuracy, slower)\n  bonsai2-27b\n  qwen36-27b\n  qwen36-35b-a3b\n  qwen38-flash-next (preview)\n  qwen38-flash-next-iq3 (preview, Unsloth UD-IQ3_XXS)\n  inkling2-mini (Tesla V100 or RTX 3090)\n  qwen4-35b-a3b (Tesla V100, Linux)\n  qwen4-35b-a3b-q4-k-xl (RTX 3090, Unsloth UD-Q4_K_XL)\n  qwen4-35b-a3b-iq4-xs (RTX 3090, Unsloth UD-IQ4_XS: smaller and faster)\n  glimmer15 (RTX 3090, Muse Glimmer 1.5 30B)\n  glimmer15-uncensored (glimmer15 plus an adapter that removes most refusals)\n  nemochonk (RTX 3090, Mistral 5 NemoChonk-Nano-95B-A7B, preview)\n' \
    "${0##*/}" >&2
}

# Only the qwen38-flash-next models, qwen4-35b-a3b and nemochonk have continuation parts; all but nemochonk
# have an n-gram volume.
# ngram_gib and ngram_title describe the volume in the messages below (Flash-Next's unless a block sets them).
part_sizes=() part_sha256s=() ngram_name='' ngram_repo='' draft_vocab='' dflash2='' uncensored=''
ngram_gib='27.1' ngram_title='Qwen3.8-Flash-Next' serve_hint=''
# glimmer15-uncensored is the glimmer15 file plus a LoRA adapter (fetch_uncensored).
if [ "${1:-}" = 'glimmer15-uncensored' ]; then
  uncensored=1
  set -- glimmer15
fi
case "${1:-}" in
  qwen38-27b)
    artifact='qwen3_8_27b.ninfer'
    owner='WarlaxZ'
    repo='Qwen3.8-27B-NInfer-3090'
    revision='349987303604180bef448d0accbb838b4465d862'
    expected_size=18979828480
    expected_sha256='38304957e3e8b43122ef109e05bad1e18600f8f300e3347fda3092fc51acc381'
    label='the Qwen3.8-27B model (17.7 GiB)'
    tests_variable='NINFER_QWEN3_8_27B_WEIGHTS'
    ;;
  qwen38-27b-qad)
    artifact='qwen3_8_27b_nvfp4_qad.ninfer'
    owner='WarlaxZ'
    repo='Qwen3.8-27B-NVFP4-QAD-NInfer-V100'
    revision='ca21fddeb4077f717f23505144005901f7339a5f'
    expected_size=20386365952
    expected_sha256='7c62491a31ce950f8ad2053861f03843dd1c75064028ab2e072607b6a8dadcb1'
    label='the Qwen3.8-27B NVIDIA NVFP4 QAD model (19.0 GiB)'
    tests_variable=''  # no real-model test reads this artifact
    ;;
  bonsai2-27b)
    artifact='bonsai2_5_27b.ninfer'
    owner='WarlaxZ'
    repo='Ternary-Bonsai-2-27B-NInfer-3090'
    revision='31c41bc865cfbb6e32ec8d99708994c0061ae92b'
    expected_size=9520051456
    expected_sha256='b3f240440abec21a4e59f9a826010a003689765acdc0bcf590f19f095b24a83d'
    label='the Ternary Bonsai 2.5 27B model (8.9 GiB)'
    tests_variable='NINFER_TEST_ARTIFACT'
    ;;
  qwen36-27b)
    artifact='qwen3_6_27b.ninfer'
    owner='neroued'
    repo='Qwen3.6-27B-NInfer'
    revision='3e3d9a3951c452c1ca80bd7a2860c7f3bfc5a829'
    expected_size=17495538688
    expected_sha256='9b610a7d051e7c4dbf89adb604bd269d248b643c8f6c7ef75bdb871af92c6f6b'
    label='the Qwen3.6-27B model (16.3 GiB)'
    tests_variable='NINFER_QWEN3_6_27B_WEIGHTS'
    ;;
  qwen36-35b-a3b)
    artifact='qwen3_6_35b_a3b.ninfer'
    owner='neroued'
    repo='Qwen3.6-35B-A3B-NInfer'
    revision='ee4495803bc4f8015b8a7e22d4cf9b67de8e27c6'
    expected_size=22790484480
    expected_sha256='3e33297645dc33557751be1a3c407a74ed7c00f34909b5d4e8cfdce91b3dbe84'
    label='the RTX 3090-compatible Qwen3.6-35B-A3B vision model (21.2 GiB)'
    tests_variable='NINFER_QWEN3_6_35B_A3B_WEIGHTS'
    ;;
  inkling2-mini)
    artifact='inkling2-mini-q8.ninfer'
    owner='WarlaxZ'
    repo='Inkling-2-Mini-NInfer-V100'
    revision='e348ad671599db1db110447b9d9ebfb898070f67'
    expected_size=23914098432
    expected_sha256='2167c0c0ff2ebb5d9dcf7ea5c8289ce13239bdc5104aac053af79a3b8cf009c1'
    label='the Inkling-2-Mini model for the Tesla V100 and RTX 3090 (22.3 GiB)'
    tests_variable='NINFER_TEST_INKLING2_ARTIFACT'
    dflash2=inkling2
    ;;
  # The n-gram volume is pinned to the commit that uploaded it; the model file and its part are pinned
  # to the revision that published the model card with them. The volume is unchanged in that revision.
  qwen38-flash-next)
    artifact='qwen4exp-iq2xs-mtp-vision.ninfer'
    owner='WarlaxZ'
    repo='Qwen3.8-Flash-Next-NInfer-3090'
    revision='c7dfb9694fc3cb3d40298afbfe2e3a8c172241fa'
    expected_size=32000000000
    expected_sha256='87c871e6cc1b6392e387104e8dfb159283a8a64247f669fbf33355b19b769ef4'
    part_sizes=(9012140032)
    part_sha256s=('1798c63c2f74a05cac71a609701f34368f0ba1e1eeebbf1b7641e83d0dd8d811')
    ngram_name='qwen4exp-iq2xs-mtp-vision.ninfer.ngram'
    ngram_revision='95b1b0169bd25db96ceb772a8a67cc6e87088a1f'
    ngram_size=29127258112
    ngram_sha256='7623459b2385eef4505891c2ff133b3dd8ad4ecd0ad334c901878f3fa1d1b051'
    draft_vocab=1
    label='the Qwen3.8-Flash-Next model (38.2 GiB in two files)'
    tests_variable='NINFER_TEST_QWEN4EXP_ARTIFACT'
    ;;
  # The Unsloth UD-IQ3_XXS build (3.0 bits per routed weight) of the same model. Its n-gram table is the
  # same table, so it reads the volume of the IQ2_XS repo above: one 27.1 GiB file serves both builds.
  qwen38-flash-next-iq3)
    artifact='qwen4exp-ud-iq3xxs-mtp-vision.ninfer'
    owner='WarlaxZ'
    repo='Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-3090'
    revision='196f11834dfe4fc21342f0255bcee034a5120ae7'
    expected_size=32000000000
    expected_sha256='0edec1ba7ba56e3cf0a0a2b3bfa990a7a645243c649265e507cdfa78c37a2fe6'
    part_sizes=(25087457792)
    part_sha256s=('f971f41af085d3e40cd3ef6658f34d09871f3e7145d328c18df1ec3010a021f7')
    ngram_name='qwen4exp-iq2xs-mtp-vision.ninfer.ngram'
    ngram_repo='Qwen3.8-Flash-Next-NInfer-3090'
    ngram_revision='95b1b0169bd25db96ceb772a8a67cc6e87088a1f'
    ngram_size=29127258112
    ngram_sha256='7623459b2385eef4505891c2ff133b3dd8ad4ecd0ad334c901878f3fa1d1b051'
    draft_vocab=1
    label='the Qwen3.8-Flash-Next UD-IQ3_XXS model (53.17 GiB in two files)'
    tests_variable='NINFER_TEST_QWEN4EXP_ARTIFACT'
    ;;
  # Unsloth's UD-Q4_K_XL build of Qwen4-35B-A3B (Apache-2.0), with the model's own MTP drafter and no vision
  # tower. It has its own n-gram volume (the model is bound to it), in the same repository; both files are
  # pinned to the revision that holds them.
  qwen4-35b-a3b-q4-k-xl)
    artifact='qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer'
    owner='WarlaxZ'
    repo='Qwen4-35B-A3B-UD-Q4_K_XL-NInfer-3090'
    revision='32968213d0d64711b23333074e4a13ed751fc937'
    expected_size=25322546944
    expected_sha256='a7ad858b55596addfc21f12e8d565c92be6500a73c68331a9588f1636f2ab219'
    ngram_name='qwen4-35b-a3b-ud-q4_k_xl-mtp.ninfer.ngram'
    ngram_revision='0c189f42c57f8e98d11dc801a76a3f6fd58b4e3b'
    ngram_size=11703123968
    ngram_sha256='6164d00324488b456590710910dea3cf4a9b379140406fe50b0fd6b4a44b1102'
    ngram_gib='10.9'
    ngram_title='Qwen4-35B-A3B'
    serve_hint='ulimit -l unlimited && ninfer-serve <model> --partial-ram-residency --max-concurrency 1 --max-context 32768 --kv-capacity 32768 --kv-dtype int8 --prefill-chunk 1024 --spec mtp --draft-tokens 2 --mtp-joint-acceptance --gdn-async-commit --shared-expert-stream --gdn-head-map --moe-precast-input --prefill-cpu-share 0.4'
    label='the Qwen4-35B-A3B UD-Q4_K_XL model (23.6 GiB)'
    tests_variable='NINFER_TEST_QWEN4EXP_ARTIFACT'
    ;;
  # Unsloth's UD-IQ4_XS build of Qwen4-35B-A3B (Apache-2.0), with the model's own MTP drafter and no vision
  # tower. Smaller than UD-Q4_K_XL (20.9 GB), so every routed expert fits in the 3090's VRAM, and faster on it.
  # It has its own n-gram volume (the model is bound to it), in the same repository; both files are pinned
  # to the revision that holds them.
  qwen4-35b-a3b-iq4-xs)
    artifact='qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer'
    owner='WarlaxZ'
    repo='Qwen4-35B-A3B-UD-IQ4_XS-NInfer-3090'
    revision='e5aed9bde549e1bcf980d2ac4f7ca9fefc703494'
    expected_size=20906075904
    expected_sha256='a9fa65b62cffeaf3f5e69f2436adb21767e49ca0530e4cbcb95d9c482e0d237e'
    ngram_name='qwen4-35b-a3b-ud-iq4_xs-mtp.ninfer.ngram'
    ngram_revision='c4a9e5e06fd93c8802c24879b4460f4a8704fa71'
    ngram_size=11703123968
    ngram_sha256='49ed1369d7c8222e6718e1fad046d42a81b4a5e7e3f2a62947bacee9184fb017'
    ngram_gib='10.9'
    ngram_title='Qwen4-35B-A3B'
    serve_hint='ulimit -l unlimited && ninfer-serve <model> --partial-ram-residency --max-concurrency 1 --max-context 32768 --kv-capacity 32768 --kv-dtype int8 --prefill-chunk 1024 --spec mtp --draft-tokens 2 --mtp-joint-acceptance --gdn-async-commit --shared-expert-stream --gdn-head-map --prefill-cpu-share 0.4'
    label='the Qwen4-35B-A3B UD-IQ4_XS model (19.5 GiB)'
    tests_variable='NINFER_TEST_QWEN4EXP_ARTIFACT'
    ;;
  # Qwen4-35B-A3B (qwen4exp, the Flash-Next engine path) from Unsloth's Q8_0 GGUF, with the MTP drafter
  # and the vision tower. Its volume is not named <model>.ngram, so the launchers pass --ngram-volume.
  # Measured on a Tesla V100 32 GB under Linux only. The MTP draft vocabulary is derived from the
  # tokenizer at load, so there is no draft-vocab file. Also fetches RadixArk's DFlash2 drafter
  # (RadixArk/Qwen4-35B-A3B-Dflash2, 754 MiB) into qwen4-35b-a3b-dflash2/ beside it, which the launcher's
  # profile drafts with beside MTP.
  qwen4-35b-a3b)
    artifact='qwen4_35b_a3b_q8_0_vision.ninfer'
    owner='WarlaxZ'
    repo='Qwen4-35B-A3B-NInfer-V100'
    revision='ba1040f43473854ca29ca16da799b73b05ca73fe'
    expected_size=32000000000
    expected_sha256='dbbadbb297eaca01ef66692ce2518e6fed0fa9e3ad4176a6fc1cf8d46e328df9'
    part_sizes=(7476022016)
    part_sha256s=('e21a1e768b56452b95f377ee7cc16d51e1049e6a5000aaa53a8530efb68fc5b6')
    ngram_name='qwen4_35b_a3b_q8_0.ngram'
    ngram_revision="$revision"
    ngram_size=21845827584
    ngram_sha256='5909bab3535d295ae392c6122a0e225afe3dce608db67c3725df9c8a7cdfb6b3'
    ngram_gib='20.3'
    ngram_title='Qwen4-35B-A3B'
    serve_hint='scripts/run-v100.sh qwen4-35b-a3b on a Tesla V100 (it passes --ngram-volume)'
    label='the Qwen4-35B-A3B model for the Tesla V100 (36.8 GiB in two files)'
    tests_variable=''  # the qwen4_exp real-model tests are written against Flash-Next's artifact
    dflash2=qwen4
    ;;
  # Meta's Muse Glimmer 1.5 (Apache-2.0) with its DFlash2 drafter, pinned to the revision that holds it.
  glimmer15)
    artifact='glimmer15-vision.ninfer'
    owner='WarlaxZ'
    repo='Muse-Glimmer-1.5-30B-NInfer-3090'
    revision='4100f4710509a898dd6334d93e4192b214dd37da'
    expected_size=23441319168
    expected_sha256='0f8ab7b69ca5d00c35ab3dace9a8822ed66ce3e533b814028c28451c234cbfc6'
    serve_hint="scripts/run.sh glimmer15${uncensored:+-uncensored}"
    label='the Muse Glimmer 1.5 30B model (21.8 GiB)'
    tests_variable=''  # no real-model test reads this artifact yet
    ;;
  # Mistral's NemoChonk-Nano-95B-A7B (Mistral 5 Ecosystem Open-Weight License), the official MXFP4 experts
  # unchanged, with the MTP layer. The model file and its part are pinned to the revision that uploaded them.
  nemochonk)
    artifact='nemochonk-mxfp4.ninfer'
    owner='WarlaxZ'
    repo='NemoChonk-Nano-95B-A7B-NInfer-3090'
    revision='cf8e8183b97d1158ed2d73a0025a08dcf0506689'
    expected_size=32000000000
    expected_sha256='321ba2d08c948ca6b72210a4bfce671cf7262ca61cc87c35e4089c92ac69867e'
    part_sizes=(27800478464)
    part_sha256s=('4ac117965b60cb62cb495237d2a70075ce7f100b6985ed0df55d05ff44a1da62')
    serve_hint='scripts/run.sh nemochonk'
    label='the NemoChonk-Nano-95B-A7B model (55.7 GiB in two files)'
    tests_variable=''  # no real-model test reads this artifact yet
    ;;
  -h|--help) usage; exit 0 ;;
  *) usage; exit 2 ;;
esac

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
model_dir="${NINFER_MODEL_DIR:-$root/models}"
model="$model_dir/$artifact"

file_size() { wc -c < "$1" | tr -d '[:space:]'; }

# Verifies a file against expected_size and, unless NINFER_SKIP_SHA256=1, expected_sha256.
# Used both for an existing "$model" (so a same-sized-but-corrupt file is not accepted forever
# just because it happened to pass once, or was replaced out from under this script) and for a
# freshly downloaded "$part" -- one check that cannot drift out of sync with itself. A missing
# sha256sum/shasum fails closed rather than silently promoting an unverified file: the whole
# reason these artifacts are checksummed is to catch a same-sized-but-corrupt file, and silently
# skipping that would defeat it, not just once, but for every future run on that host.
verify() {
  [ "$(file_size "$1")" = "$expected_size" ] || return 1
  [ "${NINFER_SKIP_SHA256:-0}" = '1' ] && return 0
  local actual
  # Hashed from stdin: given a name with a backslash (a Windows path under Git Bash), sha256sum
  # escapes its output line with a leading "\", which would make every hash a mismatch.
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum < "$1" | cut -d' ' -f1)"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 < "$1" | cut -d' ' -f1)"
  else
    printf 'No sha256sum or shasum found; cannot verify %s. Set NINFER_SKIP_SHA256=1 to accept it unverified.\n' "$1" >&2
    return 1
  fi
  [ "$actual" = "$expected_sha256" ]
}

# The qwen38-27b `godmode` graft lives in a private repo. Fetching it is best-effort: with no token,
# or a token without access, the model download still succeeds and the graft is simply skipped.
# Both files are pinned to a revision and sha256, and sit in artifacts/grafts/ beside the repo root,
# where run.bat looks (NINFER_GRAFT_DIR overrides). NINFER_GRAFTS=off skips the fetch.
fetch_graft() {
  [ "${1:-}" = 'qwen38-27b' ] && [ "${NINFER_GRAFTS:-}" != 'off' ] || return 0
  local repo='WarlaxZ/Qwen3.8-27B-godmode-graft' rev='97a02e9bbb37d76af63256152c07fc4eeb4c40c9'
  local dir="${NINFER_GRAFT_DIR:-$root/../artifacts/grafts}"
  local names=(godmode_q38_trained.bin godmode_q38_trained.json)
  local shas=(a0ddecc4ca5db8b84f600d60fbf238c97e21a74069b7182e0e0e595d7a22c391
              2a832ea95cc1dcee1dff2b292b10ef98913594eaf1f74121b01dd03a23dee3b1)
  local i complete=1
  # The graft is a pair the launcher trusts by file presence and the loader needs whole, so every
  # failure below leaves neither file behind: a lone or mismatched file would break a later launch.
  for i in 0 1; do
    { [ -f "$dir/${names[i]}" ] && graft_sha_ok "$dir/${names[i]}" "${shas[i]}"; } || complete=0
  done
  if [ "$complete" = 1 ]; then
    printf 'Graft ready: %s/%s\n' "$dir" "${names[0]}"
    return 0
  fi
  # The token is HF_TOKEN, else the file huggingface_hub reads: HF_TOKEN_PATH, or token under HF_HOME,
  # which itself defaults to huggingface/ under XDG_CACHE_HOME and then ~/.cache.
  local token="${HF_TOKEN:-}" tokfile
  if [ -n "${HF_TOKEN_PATH:-}" ]; then tokfile="$HF_TOKEN_PATH"
  else tokfile="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/token"; fi
  [ -n "$token" ] || { [ -f "$tokfile" ] && token="$(tr -d '[:space:]' < "$tokfile")"; } || true
  if [ -z "$token" ]; then
    graft_drop_half "$dir"
    printf 'Graft: skipped (no Hugging Face token; set HF_TOKEN or run `hf auth login` if you have access).\n'
    return 0
  fi
  if ! mkdir -p -- "$dir" 2>/dev/null; then
    printf 'Graft: skipped (cannot create %s).\n' "$dir" >&2
    return 0
  fi
  # Stage both files and verify both; only then publish the pair.
  for i in 0 1; do
    # The header goes in on stdin: a command line is readable by every user of the machine.
    if ! printf 'Authorization: Bearer %s\n' "$token" | curl -sSL --fail -H @- --output "$dir/${names[i]}.part" \
         "https://huggingface.co/$repo/resolve/$rev/${names[i]}" 2>/dev/null; then
      graft_discard "$dir"
      printf 'Graft: skipped (no access to %s with this token).\n' "$repo"
      return 0
    fi
    if ! graft_sha_ok "$dir/${names[i]}.part" "${shas[i]}"; then
      graft_discard "$dir"
      printf 'Graft: %s failed sha256 verification; not installed.\n' "${names[i]}" >&2
      return 0
    fi
  done
  # Any pair already here is invalid or partial (a verified one returned above). Clear it, binary first,
  # so the new pair never sits beside a leftover half of the old one. Then install the sidecar first and
  # the binary last: run.bat and the launcher trust the .bin, so it must never be visible without its .json.
  rm -f -- "$dir/${names[0]}" "$dir/${names[1]}" 2>/dev/null || true
  for i in 1 0; do
    if ! mv -f -- "$dir/${names[i]}.part" "$dir/${names[i]}" 2>/dev/null; then
      graft_discard "$dir"
      printf 'Graft: skipped (cannot install into %s).\n' "$dir" >&2
      return 0
    fi
  done
  printf 'Graft ready: %s/%s\n' "$dir" "${names[0]}"
}

# Without a token nothing can be fetched, but a lone half of the pair or a staged .part left by an
# interrupted fetch would still break a launch (the launcher trusts the .bin, the loader needs the
# .json), so drop those. A whole pair is left alone even if it does not match the pinned hashes: it
# may be one the user supplied.
graft_drop_half() {
  local bin="$1/godmode_q38_trained.bin" json="$1/godmode_q38_trained.json"
  rm -f -- "$bin.part" "$json.part" 2>/dev/null || true
  if [ -f "$bin" ] && [ ! -f "$json" ]; then rm -f -- "$bin" 2>/dev/null || true
  elif [ -f "$json" ] && [ ! -f "$bin" ]; then rm -f -- "$json" 2>/dev/null || true; fi
}

# Removes the staged and installed graft files so a failed fetch never leaves a partial or mixed pair.
graft_discard() {
  rm -f -- "$1"/godmode_q38_trained.bin "$1"/godmode_q38_trained.json \
           "$1"/godmode_q38_trained.bin.part "$1"/godmode_q38_trained.json.part 2>/dev/null || true
}

graft_sha_ok() {
  local actual
  if command -v sha256sum >/dev/null 2>&1; then actual="$(sha256sum -- "$1" | cut -d' ' -f1)"
  elif command -v shasum >/dev/null 2>&1; then actual="$(shasum -a 256 -- "$1" | cut -d' ' -f1)"
  else return 1; fi
  [ "$actual" = "$2" ]
}

# Flash-Next's MTP draft vocabulary from jesdga's Basalt packs, on request only (NINFER_DRAFT_VOCAB=basalt):
# the 106,299 token ids their drafter proposes from (convert/mtp/rt/draft_vocab.bin in
# huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt, also used by chris83-dev's Lapilli-V100 port). It is
# their file, under their licence (Qwen Community License 1.0, the LICENSE in that repo): this script
# downloads it from their repo, pinned to a revision and sha256, and NInfer does not redistribute it.
# ninfer-serve does not need it: its default on a Tesla V100 (--mtp-draft-vocab auto) derives a list from
# the model's tokenizer, which measured faster. The Basalt list is read only when named:
# --mtp-draft-vocab <model>.draft-vocab.
fetch_draft_vocab() {
  [ -n "${draft_vocab:-}" ] && [ "${NINFER_DRAFT_VOCAB:-}" = 'basalt' ] || return 0
  local rev='fc721830e519ab52012d372e89b90d9a7df30ff2'
  local url="https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/$rev/convert/mtp/rt/draft_vocab.bin"
  local sha='b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91'
  local path="$model.draft-vocab"
  if [ -f "$path" ] && graft_sha_ok "$path" "$sha"; then
    printf 'MTP draft vocabulary ready: %s\n' "$path"
    return 0
  fi
  printf '%s\n' 'Downloading the MTP draft vocabulary from jesdga/Qwen3.8-Flash-Next-Basalt (Qwen Community License 1.0)...'
  if ! curl -sSL --fail --output "$path.part" "$url" 2>/dev/null || ! graft_sha_ok "$path.part" "$sha"; then
    # A stale file that failed its check goes too, so the server never reads an unverified list.
    rm -f -- "$path.part" "$path" 2>/dev/null || true
    printf '%s\n' 'MTP draft vocabulary: skipped (download or sha256 check failed).' >&2
    return 0
  fi
  if ! mv -f -- "$path.part" "$path" 2>/dev/null; then
    rm -f -- "$path.part" "$path" 2>/dev/null || true
    printf '%s\n' 'MTP draft vocabulary: skipped (could not save it).' >&2
    return 0
  fi
  printf 'MTP draft vocabulary ready: %s\n' "$path"
}

# The model's DFlash2 drafter: its publisher's release folder (config.json and model.safetensors), which
# ninfer-serve reads as it is (--spec dflash2 --draft-model <folder>), fetched from their repository rather
# than copied into ours. Inkling-2-Mini's is Inco's (Apache-2.0); Qwen4-35B-A3B's is RadixArk's. Pinned to a
# revision and sha256 like the model; NINFER_DFLASH2=off skips it. A failure stops the script, as for the
# model: rerun to resume.
fetch_dflash2() {
  [ -n "$dflash2" ] && [ "${NINFER_DFLASH2:-}" != 'off' ] || return 0
  local dir rev config_size config_sha256 weights_size weights_sha256 weights_mib
  case "$dflash2" in
    inkling2)
      dir="$model_dir/inkling2-dflash2" rev='4f9088ea66c21f2b99ed657d1941c306b03e84d2'
      owner='incoai' repo='Inkling-2-Mini-DFlash2'
      config_size=1311 config_sha256='d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa'
      weights_size=989975616 weights_sha256='217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee'
      weights_mib=944 ;;
    qwen4)
      dir="$model_dir/qwen4-35b-a3b-dflash2" rev='cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7'
      owner='RadixArk' repo='Qwen4-35B-A3B-Dflash2'
      config_size=2072 config_sha256='62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f'
      weights_size=790326352 weights_sha256='50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'
      weights_mib=754 ;;
    *) return 1 ;;
  esac
  mkdir -p -- "$dir" || return 1
  fetch_file "$dir" config.json "$config_size" "$config_sha256" \
    "$rev" "the DFlash2 drafter's config" drafter || return 1
  fetch_file "$dir" model.safetensors "$weights_size" "$weights_sha256" \
    "$rev" "the DFlash2 drafter ($weights_mib MiB)" drafter || return 1
  printf 'DFlash2 drafter ready: %s\n' "$dir"
  printf 'Serve with:  --spec dflash2 --draft-model %s\n' "$dir"
}

# Muse Glimmer 1.5's uncensoring adapter: grumd0's rank-1 PEFT LoRA of OpenUncensored's edit (Apache-2.0),
# fetched from their repository rather than copied into ours, into glimmer15-uncensored-lora/ beside the
# model, where run.sh glimmer15-uncensored looks. Pinned like the model.
fetch_uncensored() {
  [ -n "$uncensored" ] || return 0
  local dir="$model_dir/glimmer15-uncensored-lora" rev='4479d318f7950b5dd4d5233c4840a7b7fd1aef34'
  owner='grumd0' repo='Muse-Glimmer-1.5-30B-NVFP4-OpenUncensored-LoRA'
  mkdir -p -- "$dir" || return 1
  fetch_file "$dir" adapter_config.json 1139 'b701d9abf7bcd54c2a83c849f9ea89bed21428196bb89f62c9ef4e902bbb63eb' \
    "$rev" "the uncensoring adapter's config" adapter || return 1
  fetch_file "$dir" adapter_model.safetensors 7804440 '2d2f3761dd0d28c0532ddc925390cab998a985851fbc390d1baa0e038818c1e0' \
    "$rev" 'the uncensoring adapter (8 MB)' adapter || return 1
  printf 'Uncensoring adapter ready: %s\n' "$dir"
}

# Fetches one pinned file: folder, name, size, sha256, revision, description, and kind (model, part or
# volume). Returns non-zero unless the file ends at its final name, verified. A file already there that
# verifies is kept without any download.
#
# The download is staged under a revision-scoped name so that curl -C - can only ever resume the same
# file. curl -C - resumes by appending at the current file length, without checking what wrote those
# bytes, so a leftover partial from a different revision -- for instance the previous pin's, on any
# machine that ran an older script -- would be spliced onto the head of this one: a file of entirely
# plausible size that is corrupt throughout. A name that carries the revision means a resume can only
# ever continue the same file, and the checks below are what promote it to the final name.
fetch_file() {
  local dir="$1" name="$2" expected_size="$3" expected_sha256="$4" rev="$5" what="$6" kind="$7"
  local path="$dir/$name" part="$dir/$name.$rev.part" url status=0
  if [ -f "$path" ]; then
    if verify "$path"; then
      if [ "$kind" = model ]; then printf 'Model already present: %s\n' "$path"
      else printf 'Already present: %s\n' "$path"; fi
      return 0
    fi
    printf '%s\n' "Existing $path did not verify against revision $rev; fetching the pinned one." >&2
    # A v2 file from an earlier release does not load any more, but it does not need to be fetched
    # again either: tools/upgrade_ninfer_v2_to_v3.py rewrites it locally in a couple of minutes.
    if [ "$kind" = model ] && [ -z "$ngram_name" ]; then
      printf '%s\n' "If it is the v2 file from an earlier release, you can upgrade it instead of downloading:" \
        "  python tools/upgrade_ninfer_v2_to_v3.py $path $path.v3 && mv $path.v3 $path" >&2
    fi
  fi

  printf '%s\n' "Downloading $what..."
  # The shared n-gram volume lives in another repo (ngram_repo) for the IQ3 build.
  local from_repo="$repo"
  if [ "$kind" = volume ] && [ -n "$ngram_repo" ]; then from_repo="$ngram_repo"; fi
  url="https://huggingface.co/$owner/$from_repo/resolve/$rev/$name"
  if command -v aria2c >/dev/null 2>&1; then
    # 16 parallel ranges over one file, not single-stream curl. On the Vast rental boxes this repo
    # downloads at ~98 MB/s over aria2c against the same throttled-to-~1MB/s (and once outright
    # stalled at 11 of 21 GiB) single-stream curl -- see scripts/multi-gpu-testing/README.md. -c
    # resumes into the same .part name curl would use, and HuggingFace serves ranges fine.
    aria2c -x16 -s16 -c --file-allocation=none -d "$dir" -o "$(basename -- "$part")" "$url" || status=$?
  else
    curl -L -C - --fail --output "$part" "$url" || status=$?
  fi
  if [ "$status" -ne 0 ]; then
    printf '%s\n' 'Download failed. Run this script again to resume.' >&2
    return 1
  fi

  if ! verify "$part"; then
    printf 'Downloaded file at %s failed verification against revision %s. Delete it and run this script again.\n' \
      "$part" "$rev" >&2
    return 1
  fi
  mv -f -- "$part" "$path"
}

# The folder for the n-gram volume: NINFER_NGRAM_DIR, else the answer to a question when there is a
# terminal to ask on, else the model folder.
choose_ngram_dir() {
  local answer=''
  ngram_dir="${NINFER_NGRAM_DIR:-$model_dir}"
  if [ -z "${NINFER_NGRAM_DIR:-}" ] && [ -t 0 ]; then
    printf '\n%s\n%s\n%s\n\n  Model folder: %s\n\n' \
      "$ngram_title reads its $ngram_gib GiB n-gram volume on every prompt, and the model only once," \
      'at load. Prompts were processed 1.1-1.4x faster with the volume on an NVMe drive than on a' \
      "SATA SSD, so put it on your fastest drive ($(( ${ngram_gib%.*} + 1 )) GiB free). The model can stay where it is." \
      "$model_dir"
    read -r -p 'Folder for the n-gram volume (Enter = the model folder): ' answer || answer=''
    [ -n "$answer" ] && ngram_dir="$answer"
  fi
  if ! mkdir -p -- "$ngram_dir" 2>/dev/null; then
    printf 'Cannot create the folder %s for the n-gram volume.\n' "$ngram_dir" >&2
    return 1
  fi
  printf 'N-gram volume folder: %s\n' "$ngram_dir"
}

mkdir -p -- "$model_dir"

# Ask where the n-gram volume goes before anything is fetched, so the downloads can run unattended.
if [ -n "$ngram_name" ]; then choose_ngram_dir || exit 1; fi

fetch_file "$model_dir" "$artifact" "$expected_size" "$expected_sha256" "$revision" "$label" model || exit 1
for i in "${!part_sizes[@]}"; do
  fetch_file "$model_dir" "$artifact.part-$(printf '%04d' $((i + 1)))" "${part_sizes[i]}" "${part_sha256s[i]}" \
    "$revision" "part $((i + 1)) of the model" part || exit 1
done
if [ -n "$ngram_name" ]; then
  fetch_file "$ngram_dir" "$ngram_name" "$ngram_size" "$ngram_sha256" "$ngram_revision" \
    "the n-gram volume ($ngram_gib GiB)" volume || exit 1
fi

printf 'Model ready: %s\n' "$model"
if [ -n "$ngram_name" ]; then
  printf 'N-gram volume ready: %s\n' "$ngram_dir/$ngram_name"
  # The server reads <model>.ngram beside the model unless --ngram-volume (in run.bat,
  # NINFER_NGRAM_VOLUME) names another file. Flash-Next is served on Windows only. Qwen4-35B-A3B's
  # volume has its own name: its launchers pass it from beside the model, or from NINFER_NGRAM_VOLUME.
  if [ -n "$serve_hint" ] && [ "${serve_hint#*<model>}" != "$serve_hint" ]; then
    # A direct ninfer-serve line (no launcher reads NINFER_NGRAM_VOLUME for it): the model's path, and the
    # volume's when it is not beside the model.
    hint="${serve_hint/<model>/\"$model\"}"
    [ "$ngram_dir" = "$model_dir" ] || hint="$hint --ngram-volume \"$ngram_dir/$ngram_name\""
    printf 'Serve with:  %s\n' "$hint"
    printf 'If ulimit -l fails (WSL caps the hard limit at 64 MB), raise it for your shell first:\n'
    printf '  sudo prlimit --memlock=unlimited:unlimited --pid $$  (run in the shell you start the server from)\n'
  elif [ -n "$serve_hint" ]; then
    printf 'Serve with:  %s\n' "$serve_hint"
    if [ "$ngram_dir" != "$model_dir" ]; then
      printf 'The volume is not beside the model, so set NINFER_NGRAM_VOLUME="%s"\n' "$ngram_dir/$ngram_name"
    fi
  elif [ "$ngram_dir" != "$model_dir" ]; then
    printf 'It is not beside the model, so serve with --ngram-volume "%s"\n' "$ngram_dir/$ngram_name"
    printf '(run.bat on Windows: set NINFER_NGRAM_VOLUME to that file).\n'
  fi
elif [ -n "$serve_hint" ]; then
  printf 'Serve with:  %s\n' "$serve_hint"
fi
[ -z "$tests_variable" ] || printf 'Point the tests at it with:  export %s=%s\n' "$tests_variable" "$model"
fetch_draft_vocab
fetch_dflash2 || exit 1
fetch_uncensored || exit 1
fetch_graft "$1"
