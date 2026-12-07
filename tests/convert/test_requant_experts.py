"""tools.convert.requant_experts: a qwen4exp artifact's expert banks re-encoded, everything else copied.

The encoder is llama.cpp's ggml-base, so the end-to-end checks need NINFER_GGML_BASE_DLL (as the real-GGUF
tests do); the format choice is checked without it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.codecs.ggml_blocks import decode_blocks, pack_expert_records, unpack_expert_records
from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.requant_experts import Ggml, record_format, requant_experts

GGML_BASE = os.environ.get("NINFER_GGML_BASE_DLL")
needs_ggml = pytest.mark.skipif(not GGML_BASE, reason="set NINFER_GGML_BASE_DLL to llama.cpp's ggml-base library")

EXPERTS, HIDDEN, INTER = 4, 256, 256


def test_record_format_names_only_registered_pairs():
    assert record_format("ggml_q5_k", "ggml_q6_k").name == "ggml_rec_q5_k_q6_k"
    assert record_format("ggml_q6_k", "ggml_q6_k").name == "ggml_rec_q6_k_q6_k"
    with pytest.raises(ArtifactError, match="no expert record"):
        record_format("ggml_q6_k", "ggml_q5_k")


def _q8_bank(ggml: Ggml, rng: np.random.Generator) -> tuple[np.ndarray, list[np.ndarray]]:
    values = [rng.standard_normal((EXPERTS, rows, k)).astype(np.float32) * 0.02
              for rows, k in ((INTER, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER))]
    parts = [np.stack([ggml.quantize("ggml_q8_0", v[e], None) for e in range(EXPERTS)]) for v in values]
    records = pack_expert_records("ggml_rec_q8_0_q8_0", (EXPERTS, HIDDEN, INTER), *parts)
    return records, parts


def _write_base(path: Path, records: np.ndarray, mtp_records: np.ndarray, dense: bytes) -> None:
    specs = [
        TensorSpec("weight/000000", (EXPERTS, HIDDEN, INTER), "ggml_rec_q8_0_q8_0", "ggml_expert_record_v1"),
        TensorSpec("weight/000001", (EXPERTS, HIDDEN, INTER), "ggml_rec_q8_0_q8_0", "ggml_expert_record_v1"),
        ResourceSpec("resource/dense", len(dense)),
    ]
    config = {"model_type": "qwen4_exp_text", "num_hidden_layers": 1}
    writer = ArtifactWriter(
        path, specs,
        components={"text": {"config": config}, "mtp": {"config": {}, "target": "text"}},
        bindings={"text/layers/0/moe/experts": {"object": "weight/000000"},
                  "mtp/layers/0/moe/experts": {"object": "weight/000001"}},
        provenance={"source": "test"},
    )
    with writer:
        writer.write_object("weight/000000", records.tobytes())
        writer.write_object("weight/000001", mtp_records.tobytes())
        writer.write_object("resource/dense", dense)
        writer.finish()


@needs_ggml
@pytest.mark.parametrize("mtp", ["keep", "ggml_q6_k"])
def test_banks_requantize_and_the_rest_is_copied(tmp_path, mtp):
    ggml = Ggml(GGML_BASE)
    rng = np.random.default_rng(7)
    records, parts = _q8_bank(ggml, rng)
    mtp_records, _ = _q8_bank(ggml, rng)
    dense = bytes(rng.integers(0, 256, 1000, dtype=np.uint8))
    base, out = tmp_path / "base.ninfer", tmp_path / "out.ninfer"
    _write_base(base, records, mtp_records, dense)

    requant_experts(base, out, gate_up="ggml_q5_k", down="ggml_q6_k", mtp=mtp, ggml_base=GGML_BASE,
                    threads=2, progress=lambda *_: None)

    with Artifact(out) as result:
        bank = result.object("weight/000000")
        assert bank.format == "ggml_rec_q5_k_q6_k"
        gate, up, down = unpack_expert_records(result.read_object(bank.id), bank.format, bank.shape)
        # The records hold exactly what ggml encodes from the source's decoded values.
        for got, part, src, dst in ((gate, parts[0], "ggml_q8_0", "ggml_q5_k"),
                                    (up, parts[1], "ggml_q8_0", "ggml_q5_k"),
                                    (down, parts[2], "ggml_q8_0", "ggml_q6_k")):
            for e in range(EXPERTS):
                values = decode_blocks(src, part[e].reshape(-1)).reshape(part.shape[1], -1)
                assert np.array_equal(got[e], ggml.quantize(dst, values, None))
                again = decode_blocks(dst, got[e].reshape(-1)).reshape(values.shape)
                assert np.sqrt(np.mean((again - values) ** 2) / np.mean(values ** 2)) < 0.05
        drafter = result.object("weight/000001")
        if mtp == "keep":
            assert drafter.format == "ggml_rec_q8_0_q8_0"
            assert result.read_object(drafter.id) == mtp_records.tobytes()
        else:
            assert drafter.format == "ggml_rec_q6_k_q6_k"
        assert result.read_object("resource/dense") == dense
        directory = result.directory
        assert directory.bindings["text/layers/0/moe/experts"] == {"object": "weight/000000"}
        assert directory.components["text"]["config"]["model_type"] == "qwen4_exp_text"
        assert directory.provenance["source"] == "test"
        assert directory.provenance["requantized_experts"][0]["encoder"] == "ggml_quantize_chunk"


@needs_ggml
def test_sample_writes_nothing(tmp_path):
    ggml = Ggml(GGML_BASE)
    rng = np.random.default_rng(1)
    records, _ = _q8_bank(ggml, rng)
    base = tmp_path / "base.ninfer"
    _write_base(base, records, records, b"x")
    lines = []
    requant_experts(base, None, gate_up="ggml_q5_k", down="ggml_q6_k", mtp="keep", ggml_base=GGML_BASE,
                    threads=1, sample=2, progress=lines.append)
    assert len(lines) == 1 and "relative RMS error" in lines[0]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base.ninfer"]


def _imatrix(path: Path) -> Path:
    from tests.convert.gguf_writer import write_gguf

    sums = np.arange(1, 3 * 8 + 1, dtype="<f4").reshape(3, 8)  # 3 experts, 8 channels
    counts = np.array([2, 0, 4], dtype="<f4")  # expert 1 was never routed to
    return write_gguf(path, [], [
        ("blk.0.ffn_gate_exps.weight.in_sum2", 0, (8, 3), sums.tobytes()),
        ("blk.0.ffn_gate_exps.weight.counts", 0, (3,), counts.tobytes()),
        ("blk.0.ffn_down_exps.weight.in_sum2", 0, (4, 3), np.ones((3, 4), "<f4").tobytes()),
    ]), sums, counts


def test_importance_maps_names_and_per_expert_rows(tmp_path):
    from tools.convert.requant_experts import Importance

    path, sums, counts = _imatrix(tmp_path / "im.gguf")
    importance = Importance.read(path)
    assert np.allclose(importance.expert(0, "gate", 0, 8), sums[0] / 2)
    assert np.allclose(importance.expert(0, "gate", 2, 8), sums[2] / 4)
    assert importance.expert(0, "gate", 1, 8) is None  # never seen: unweighted
    assert importance.expert(0, "up", 0, 8) is None  # no up entry in this matrix
    assert importance.expert(1, "gate", 0, 8) is None  # no such block
    assert importance.expert(0, "down", 1, 4) is not None  # counts missing: treated as 1
    with pytest.raises(ArtifactError, match="channels"):
        importance.expert(0, "gate", 0, 16)


@needs_ggml
@pytest.mark.parametrize("measure_only", [False, True])
def test_imatrix_weights_the_encode_unless_measure_only(tmp_path, monkeypatch, measure_only):
    ggml = Ggml(GGML_BASE)
    records, _ = _q8_bank(ggml, np.random.default_rng(3))
    base = tmp_path / "base.ninfer"
    _write_base(base, records, records, b"x")
    path = tmp_path / "im.gguf"
    from tests.convert.gguf_writer import write_gguf

    sums = np.abs(np.random.default_rng(4).standard_normal((EXPERTS, HIDDEN))).astype("<f4") + 0.01
    write_gguf(path, [], [("blk.0.ffn_gate_exps.weight.in_sum2", 0, (HIDDEN, EXPERTS), sums.tobytes())])
    lines, encodes = [], []
    real_quantize = Ggml.quantize

    def spy(self, format, values, importance):
        encodes.append((format, importance))
        return real_quantize(self, format, values, importance)

    monkeypatch.setattr(Ggml, "quantize", spy)
    requant_experts(base, None, gate_up="ggml_q5_k", down="ggml_q6_k", mtp="keep", ggml_base=GGML_BASE,
                    imatrix=path, threads=1, sample=2, measure_only=measure_only, progress=lines.append)
    assert "imatrix: 1 weights" in lines[0]
    assert any("relative RMS error" in line and "importance-weighted" in line for line in lines)
    # Only the gate matrix has an imatrix entry: its encode receives the per-expert vector, unless
    # measure_only; the up and down encodes (no entry) are never weighted.
    gate = [imp for fmt, imp in encodes if fmt == "ggml_q5_k" and imp is not None]
    if measure_only:
        assert gate == []
    else:
        assert len(gate) == 2  # the two sampled experts
        assert all(np.allclose(imp, sums[e]) for e, imp in enumerate(gate))
    assert all(imp is None for fmt, imp in encodes if fmt == "ggml_q6_k")


def test_sample_must_be_positive(tmp_path):
    for bad in (0, -1):
        with pytest.raises(ValueError, match="--sample"):
            requant_experts(tmp_path / "x", None, gate_up="ggml_q5_k", down="ggml_q6_k", mtp="keep",
                            ggml_base="unused", sample=bad)
