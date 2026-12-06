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
