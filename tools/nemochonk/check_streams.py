#!/usr/bin/env python3
# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""Each sublayer of the GPU forward against tools/nemochonk/reference.py fed the same input streams.

    CUDA_VISIBLE_DEVICES= python -m tools.nemochonk.check_streams --fixture DIR --streams FILE

FILE is what the forward writes with NINFER_NEMOCHONK_DUMP_STREAMS=FILE for its first single-row prefill call
(ninfer_nemochonk_forward_test's prompt): the header int32 D, S, T, then the wide residual streams [T][S][D] (FP32)
after the embedding and after every sublayer. DIR is make_runtime_fixture.py's output (the checkpoint and the prompt).

Why per sublayer: end to end, the tiny random fixture amplifies rounding. A difference of a few BF16 steps moves an
MXFP8-coded activation across a code boundary (one E4M3 step, about 6%), and the reference itself, with only its
linear outputs rounded to BF16 as the runtime serves them, moves its logits by up to 0.6 and changes its top-1.
Fed the runtime's own input streams, each reference sublayer gives the error that sublayer adds by itself, measured as
an L2 norm relative to the sublayer's update (its output streams minus its input streams; a maximum is dominated by
the few values an MXFP8 code flip moves, a real bug is spread over all of them). The check holds each one to the error
BF16 rounding of the reference's linear outputs adds to the same sublayer on the same input, with a margin (the
runtime also rounds a few activations the reference keeps in FP32). On the fixture the runtime's sublayers are at 0.03
or less against BF16 rounding's 0.003 to 0.022; an update scaled by 0.9 in any one sublayer reads 0.10 and fails, which
the logits do not show (a GDP block scaled so moves them less than the runtime's correct rounding does).

Exit 0 when every sublayer is within bounds, 1 when one is not, 77 (skip) when FILE does not exist (the forward test
did not run on a GPU). CPU only: it refuses to run with a GPU visible.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):  # Windows cannot set an empty variable
    sys.exit("check_streams: run with CUDA_VISIBLE_DEVICES=-1 (CPU only)")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools.nemochonk import reference as R  # noqa: E402

RATIO = 3.0    # the runtime's own relative error may be up to this many times BF16 output rounding's ...
FLOOR = 0.01   # ... plus this
SKIP = 77


def read_streams(path: Path) -> list[torch.Tensor]:
    raw = path.read_bytes()
    D, S, T = (int(v) for v in np.frombuffer(raw, np.int32, 3))
    snaps = np.frombuffer(raw, np.float32, offset=12).reshape(-1, T, S, D)
    return [torch.tensor(a, dtype=R.DT) for a in snaps]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--streams", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.streams.exists():
        print(f"SKIP: {args.streams} not written (the forward test did not run)")
        return SKIP

    golden = json.loads((args.fixture / "golden.json").read_text())
    model = R.Model(args.fixture / "ckpt", R.Numerics(), with_mtp=False)
    cfg = model.cfg
    ours = read_streams(args.streams)
    sublayers = sum(1 + (blk.ffn is not None) for blk in model.blocks)
    if len(ours) != 1 + sublayers or ours[0].shape[0] != len(golden["prompt"]):
        print(f"FAIL: {args.streams} holds {len(ours)} snapshots of {ours[0].shape[0]} tokens; expected "
              f"{1 + sublayers} of {len(golden['prompt'])} (the fixture's prompt)")
        return 1

    # The embedding: exact.
    embed = model.embed[torch.tensor(golden["prompt"])].to(R.DT)[:, None, :].repeat(1, cfg.n_streams, 1)
    failures = 0
    worst = (ours[0] - embed).abs().max().item()
    print(f"{'embedding':22s} own error {worst:.3g}")
    if worst != 0:
        failures += 1
        print("FAIL: the embedding streams differ")

    # Linear outputs rounded to BF16 (the head excluded: its logits stay FP32 in the runtime too) when bf16["on"].
    bf16 = {"on": False}
    linear_call = R.Linear.__call__

    def rounded(self: R.Linear, x: torch.Tensor, chunk: int = 0) -> torch.Tensor:
        y = linear_call(self, x, chunk)
        return y.to(torch.bfloat16).to(R.DT) if bf16["on"] and self.name != "output" else y

    R.Linear.__call__ = rounded

    def check(name: str, before: torch.Tensor, after: torch.Tensor, sublayer) -> None:
        nonlocal failures
        with torch.no_grad():
            bf16["on"] = False
            exact = sublayer()
            bf16["on"] = True
            rounded_out = sublayer()
            bf16["on"] = False
        update = (exact - before).norm().item()
        rounding = (rounded_out - exact).norm().item() / update
        own = (after - exact).norm().item() / update
        bound = RATIO * rounding + FLOOR
        ok = own <= bound
        failures += not ok
        print(f"{name:22s} relative error {own:.4f}  (BF16 output rounding {rounding:.4f}, bound {bound:.4f}; "
              f"max |diff| {(after - exact).abs().max().item():.3g}){'' if ok else '  FAIL'}")

    k = 0
    for blk in model.blocks:
        s0 = ours[k]

        def mixer(blk=blk, s0=s0) -> torch.Tensor:
            xm = R.wide_read(s0, blk.read_attn, cfg.eps)
            return R.wide_write(s0, blk.mixer(xm, blk.new_state()), blk.write_attn, cfg.max_forget)

        check(f"block {blk.b.index} {blk.b.mixer}", s0, ours[k + 1], mixer)
        k += 1
        if blk.ffn is None:
            continue
        s1 = ours[k]

        def ffn(blk=blk, s0=s0, s1=s1) -> torch.Tensor:
            xs = R.wide_read(s0, blk.read_shortcut, cfg.eps) if isinstance(blk.ffn, R.MoE) else None
            xf = R.wide_read(s1, blk.read_ffn, cfg.eps)
            out = blk.ffn(xf, xs) if isinstance(blk.ffn, R.MoE) else blk.ffn(xf)
            return R.wide_write(s1, out, blk.write_ffn, cfg.max_forget)

        check(f"block {blk.b.index} {blk.b.ffn}", s1, ours[k + 1], ffn)
        k += 1

    R.Linear.__call__ = linear_call
    print(f"{failures} sublayer(s) out of bounds" if failures else "every sublayer within bounds")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
