#!/usr/bin/env python3
# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""The tiny NemoChonk artifact the runtime tests load, and the reference logits the GPU forward test checks.

    CUDA_VISIBLE_DEVICES= python -m tools.nemochonk.make_runtime_fixture --out DIR

writes DIR/ckpt (a consolidated checkpoint, tests/convert/nemochonk_fixture.py), DIR/tiny.ninfer (converted with
the nemochonk recipe, text and MTP components, as the real artifact) and DIR/golden.json: a prompt, forced decode
tokens, and tools/nemochonk/reference.py's FP32 logits for the prompt's last position and after each decode token,
and the MTP layer's draft (its argmax and logits) at those positions given the decode token that follows. The MTP's
K/V are coded FP8 there as the runtime stores them (the layer was trained with BF16 ones: mtp.dsa.fp8_kv_cache).

The fixture's pattern is the converter test's (GDP + dense FFN, DSA + MoE, GDP + MoE, GDP alone), at the sizes the
CUDA kernels take: the DSA kernels are built for 16 query heads of 256 and a 4 x 128 indexer, and the GDP kernel for
key heads a multiple of 32 wide. The rest stays tiny (D = 64, 4 experts). CPU only: it refuses to run with a GPU
visible.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):  # Windows cannot set an empty variable
    sys.exit("make_runtime_fixture: run with CUDA_VISIBLE_DEVICES=-1 (CPU only)")

import torch  # noqa: E402

from tests.convert import nemochonk_fixture as fixture  # noqa: E402
from tools.convert.__main__ import main as convert  # noqa: E402
from tools.nemochonk import reference  # noqa: E402

# The prompt and the decode tokens fed one by one after it (any ids of the toy vocabulary past its 1,000 specials).
PROMPT = [1, 1040, 1100, 1007, 1213, 1050, 1171, 1099, 1002, 1260, 1133, 1065]
DECODE = [1111, 1201, 1047]


def kernel_sizes() -> None:
    fixture.HEADS, fixture.HEAD_DIM = 16, 256
    fixture.IX_HEADS, fixture.IX_DIM = 4, 128
    fixture.DK = 32


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-golden", action="store_true", help="write the checkpoint and artifact only")
    args = parser.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    # Regenerate from scratch: the checkpoint writer and the converter refuse to overwrite what a previous run left.
    shutil.rmtree(out / "ckpt", ignore_errors=True)
    for stale in [*out.glob("tiny.ninfer*"), *out.glob("streams.bin")]:  # streams.bin: the forward test's dump
        stale.unlink()
    kernel_sizes()
    ckpt = fixture.write(out / "ckpt")
    artifact = out / "tiny.ninfer"
    rc = convert(["--model", str(ckpt), "--recipe", "nemochonk", "--components", "text,mtp", "--device", "cpu",
                  "--out", str(artifact)])
    if rc not in (0, None):
        return int(rc)
    if args.no_golden:
        return 0

    torch.manual_seed(0)
    model = reference.Model(ckpt, reference.Numerics(), with_mtp=False)
    model.cfg.mtp_kv_fp8 = True  # as the runtime stores the MTP's K/V (see the docstring)
    model.mtp = reference.MTP(model)
    state = model.new_state()
    drafts, draft_logits = [], []

    def draft(h: torch.Tensor, ids: list[int], following: int) -> None:
        # The MTP at the positions h covers: each one's next token is the one after it (reference.py's main).
        hm = model.mtp(ids[len(ids) - h.shape[0] + 1:] + [following], h, state.mtp)
        logits = model.logits(hm[-1:])[0]
        drafts.append(int(logits.argmax()))
        draft_logits.append([float(v) for v in logits])

    with torch.no_grad():
        ids = list(PROMPT)
        h = model.hidden(PROMPT, state)
        prefill = model.logits(h[-1:])[0]
        decode = []
        for token in DECODE:
            draft(h, ids, token)
            ids.append(token)
            h = model.hidden([token], state)
            decode.append(model.logits(h[-1:])[0])
    golden = {
        "note": "tools/nemochonk/make_runtime_fixture.py: reference.py FP32 logits (trained numerics) of tiny.ninfer",
        "vocab": int(prefill.numel()),
        "prompt": PROMPT,
        "decode": DECODE,
        "prefill_logits": [float(v) for v in prefill],
        "decode_logits": [[float(v) for v in row] for row in decode],
        "mtp_drafts": drafts,
        "mtp_draft_logits": draft_logits,
    }
    (out / "golden.json").write_text(json.dumps(golden))
    print(f"wrote {artifact} and {out / 'golden.json'}: prefill argmax {int(prefill.argmax())}, "
          f"decode argmax {[int(row.argmax()) for row in decode]}, MTP drafts {drafts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
