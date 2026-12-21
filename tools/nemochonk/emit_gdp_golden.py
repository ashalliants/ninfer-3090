#!/usr/bin/env python3
# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""Golden vectors for NemoChonk's wide residual and GDP oracles (tests/ops/nemochonk_gdp_ref.h), computed by the
reference's own functions (tools/nemochonk/reference.py: wide_read, wide_write, class GDP) in FP64 at reduced
shapes, from random inputs with a fixed seed.

    CUDA_VISIBLE_DEVICES= python -I tools/nemochonk/emit_gdp_golden.py [--out tests/fixtures/nemochonk/gdp_golden.json]

Layouts in the JSON are the C++ oracle's (see nemochonk_gdp_ref.h): flat lists, ne[0] fastest. The reference keeps
the conv state as [C, K-1]; it is transposed here to the ops' [K-1][C] (channel fastest).

GDP.__call__ only returns the gated-norm output, so the GDP object is built without a checkpoint (its projections
return the given q/k/v/decay/beta/gate inputs, Wo is the identity) and the core output o is recovered from the
argument the reference passes to rms_norm, o * silu(gate), divided by silu(gate). The gates are drawn with
|gate| >= 0.5, so silu(gate) is far from 0 and the division costs only an FP64 rounding.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference as ref  # noqa: E402  (asserts CUDA_VISIBLE_DEVICES is empty)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F64 = torch.float64


class Rand:
    def __init__(self, seed: int) -> None:
        self.g = torch.Generator().manual_seed(seed)

    def uniform(self, shape, lo: float, hi: float) -> torch.Tensor:
        """Uniform in [lo, hi), rounded to BF16 (the ops' input dtype; also exact in FP32 streams/state), widened."""
        x = torch.rand(shape, generator=self.g, dtype=F64) * (hi - lo) + lo
        return x.to(torch.bfloat16).to(F64)

    def away_from_zero(self, shape, lo: float, hi: float) -> torch.Tensor:
        mag = torch.rand(shape, generator=self.g, dtype=F64) * (hi - lo) + lo
        sign = torch.where(torch.rand(shape, generator=self.g, dtype=F64) < 0.5, -1.0, 1.0)
        return (mag * sign).to(torch.bfloat16).to(F64)


def flat(t: torch.Tensor) -> list[float]:
    return [float(x) for x in t.contiguous().reshape(-1)]


def wide_case(r: Rand, d: int, s: int, t: int, max_forget: float, eps: float) -> dict:
    streams = r.uniform((t, s, d), -3.0, 3.0)  # FP32 streams; BF16-representable values keep the JSON short
    read = ref.Reader(r.uniform((s,), -3.0, 3.0), r.uniform((d,), -1.0, 2.0))
    writer = ref.Writer(r.uniform((s,), -3.0, 3.0), r.uniform((s,), -4.0, 4.0))
    update = r.uniform((t, d), -2.0, 2.0)
    embedding = r.uniform((t, d), -1.0, 1.0)
    init = embedding[:, None, :].repeat(1, s, 1)  # Model.hidden: streams_0 = [e, e, e]
    return {
        "D": d, "S": s, "T": t, "eps": eps, "max_forget": max_forget,
        "streams": flat(streams), "read_logit": flat(read.logit), "norm": flat(read.norm),
        "write_logit": flat(writer.write_logit), "retention_logit": flat(writer.retention_logit),
        "update": flat(update), "embedding": flat(embedding),
        "init": flat(init),
        "read": flat(ref.wide_read(streams, read, eps)),
        "written": flat(ref.wide_write(streams, update, writer, max_forget)),
    }


def gdp_case(r: Rand, h: int, dk: int, dv: int, n: int, k: int, t: int, lower_bound: float | None,
             decay_range: tuple[float, float]) -> dict:
    cq, ck, cv = h * dk, h * n * dk, h * n * dv
    q, kk, v = r.uniform((t, cq), -2.0, 2.0), r.uniform((t, ck), -2.0, 2.0), r.uniform((t, cv), -2.0, 2.0)
    wq, wk, wv = (r.uniform((c, k), -0.6, 0.6) for c in (cq, ck, cv))
    decay_in = r.uniform((t, h), *decay_range)
    beta_in = r.uniform((t, h * n), -3.0, 3.0)
    gate = r.away_from_zero((t, h * dv), 0.5, 3.0)
    a_log, dt_bias = r.uniform((h,), -1.0, 1.5), r.uniform((h,), -1.0, 1.0)
    o_norm = r.uniform((h * dv,), -1.0, 2.0)
    eps = 1e-5
    conv0 = r.uniform((cq + ck + cv, k - 1), -2.0, 2.0)  # reference layout [C, K-1], oldest first
    s0 = r.uniform((h, dv, dk), -0.5, 0.5)  # FP32 state; BF16-representable values keep the JSON short

    g = ref.GDP.__new__(ref.GDP)
    g.cfg = SimpleNamespace(gdp_heads=h, gdp_dk=dk, gdp_dv=dv, gdp_hh=n, gdp_decay_lower_bound=lower_bound, eps=eps)
    g.wq, g.wk, g.wv = (lambda x: q), (lambda x: kk), (lambda x: v)
    g.wo_gate, g.w_decay, g.w_beta = (lambda x: gate), (lambda x: decay_in), (lambda x: beta_in)
    g.wo = lambda y: y
    g.conv_w = torch.cat([wq, wk, wv])
    g.A_log, g.dt_bias, g.o_norm = a_log, dt_bias, o_norm

    captured: list[torch.Tensor] = []
    real_rms_norm = ref.rms_norm

    def capture(x, w, e):
        captured.append(x.clone())
        return real_rms_norm(x, w, e)

    st = ref.GDPState(conv0.clone(), s0.clone())
    ref.rms_norm = capture
    try:
        y = g(torch.zeros(t, 1, dtype=F64), st)
    finally:
        ref.rms_norm = real_rms_norm
    o = captured[0] / F.silu(gate.view(t, h, dv))

    return {
        "H": h, "dk": dk, "dv": dv, "n": n, "K": k, "T": t, "eps": eps,
        "decay_lower_bound": lower_bound,
        "q": flat(q), "k": flat(kk), "v": flat(v), "wq": flat(wq), "wk": flat(wk), "wv": flat(wv),
        "decay_in": flat(decay_in), "beta_in": flat(beta_in), "A_log": flat(a_log), "dt_bias": flat(dt_bias),
        "gate": flat(gate), "o_norm": flat(o_norm),
        "conv_state": flat(conv0.T), "state": flat(s0),
        "o": flat(o), "y": flat(y),
        "conv_state_out": flat(st.conv.T), "state_out": flat(st.S),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "tests" / "fixtures" / "nemochonk" / "gdp_golden.json")
    args = ap.parse_args()
    ref.set_precision(True)
    r = Rand(20261221)
    golden = {
        "source": "tools/nemochonk/emit_gdp_golden.py (tools/nemochonk/reference.py in FP64)",
        "wide": [wide_case(r, 12, 3, 2, 0.1, 1e-5), wide_case(r, 8, 2, 3, 0.25, 1e-5)],
        "gdp": [
            # The model's n = 3, K = 4 at reduced heads/dims; T = 5 > K - 1 from a nonzero state.
            gdp_case(r, 2, 8, 4, 3, 4, 5, None, (-3.0, 3.0)),
            # A decay floor that bites (large decay inputs), other n and dv, T < K - 1.
            gdp_case(r, 2, 8, 3, 2, 4, 2, -0.3, (1.0, 4.0)),
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, separators=(",", ":")) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
