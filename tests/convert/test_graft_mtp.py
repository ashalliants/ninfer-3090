"""tools.convert.graft_mtp: an artifact's drafter replaced in place by an updated source's conversion.

The oracle is a fresh conversion of the updated source: after the graft, the artifact must be that conversion
byte for byte (payload and directory), and its backup must restore the original exactly.
"""

from __future__ import annotations

from math import prod
from pathlib import Path

import numpy as np
import pytest

from tools.artifact.framing import HEADER
from tools.artifact.reader import Artifact
from tools.convert import qwen4_exp
from tools.convert import graft_mtp
from tools.convert.graft_mtp import GraftError, graft, restore
from tools.convert.official_recipes import qwen4_exp_gguf
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.gguf import GgufModel

from . import qwen4_exp_fixture as fixture
from .gguf_writer import tensor_bytes, write_gguf

VOLUME = bytes(range(16))
quiet = lambda *_: None  # noqa: E731


def _updated_mtp(path: Path) -> Path:
    """The fixture's drafter GGUF with every tensor's values drawn again (same names, types and shapes)."""
    tensors = []
    for index, (name, kind, ne, _) in enumerate(fixture.mtp_tensors()):
        if kind == fixture.F32:
            words = np.random.default_rng(7000 + index).uniform(-1.0, 1.0, prod(ne)).astype(np.float32)
            data = ((words.view(np.uint32) >> 16) << 16).view(np.float32).astype("<f4").tobytes()
        else:
            data = tensor_bytes(kind, ne, seed=7000 + index)
        tensors.append((name, kind, ne, data))
    items = [("general.architecture", 8, "qwen4exp-mtp"), ("strata.mtp.expert_format", 8, "q2_0")]
    return write_gguf(path, items, tensors)


LAYERS = 4  # the fixture's text layers; an embedded NextN block follows them


def _nextn_tensors(seed: int) -> list[tuple[str, int, tuple[int, ...], bytes]]:
    """llama.cpp's NextN block (Qwen4's GGUFs: blk.<layers>.*) of the tiny model, the drafter embedded in the
    main GGUF: Q8_0 matrices and experts, BF16 mixers, F32 norms holding ``fl32(1 + gamma)`` of a BF16 gamma."""
    w, F32, BF16, Q8_0 = fixture.HC * fixture.H, fixture.F32, fixture.BF16, fixture.Q8_0
    H, F, E, LOW = fixture.H, fixture.F, fixture.E, fixture.LOW
    specs = [
        ("nextn.enorm.weight", F32, (H,)),
        ("nextn.hnorm.weight", F32, (w,)),
        ("nextn.hc_head_norm.weight", F32, (w,)),
        ("nextn.hc_head_down.weight", BF16, (w, LOW)),
        ("nextn.hc_head_up.weight", BF16, (LOW, w)),
        ("nextn.eh_proj.weight", Q8_0, (2 * H, H)),
        ("attn_q.weight", Q8_0, (H, 128)),
        ("attn_k.weight", Q8_0, (H, 32)),
        ("attn_v.weight", Q8_0, (H, 32)),
        ("attn_output.weight", Q8_0, (64, H)),
        ("attn_q_norm.weight", F32, (32,)),
        ("attn_k_norm.weight", F32, (32,)),
        ("indexer.q_proj.weight", BF16, (H, 32)),
        ("indexer.k_proj.weight", BF16, (H, 16)),
        ("indexer.q_norm.weight", F32, (16,)),
        ("indexer.k_norm.weight", F32, (16,)),
        ("ffn_gate_inp.weight", BF16, (H, E)),
        ("ffn_gate_inp_shexp.weight", BF16, (H,)),
        ("ffn_gate_shexp.weight", Q8_0, (H, F)),
        ("ffn_up_shexp.weight", Q8_0, (H, F)),
        ("ffn_down_shexp.weight", Q8_0, (F, H)),
        ("ffn_gate_exps.weight", Q8_0, (H, F, E)),
        ("ffn_up_exps.weight", Q8_0, (H, F, E)),
        ("ffn_down_exps.weight", Q8_0, (F, H, E)),
    ]
    for part in ("attn", "ffn"):
        specs += [
            (f"hc_{part}_norm.weight", F32, (w,)),
            (f"hc_{part}_down.weight", BF16, (w, LOW)),
            (f"hc_{part}_up.weight", BF16, (LOW, w)),
            (f"hc_{part}_inject.weight", BF16, (w, fixture.HC)),
        ]
    out = []
    for index, (name, kind, ne) in enumerate(specs):
        rng = np.random.default_rng(seed + index)
        if kind == F32:
            words = rng.uniform(-0.5, 0.5, prod(ne)).astype(np.float32)
            gamma = ((words.view(np.uint32) >> 16) << 16).view(np.float32)
            data = (np.float32(1.0) + gamma).astype("<f4").tobytes()
        elif kind == Q8_0:  # random int8 quants under finite FP16 scales
            blocks = np.frombuffer(bytearray(tensor_bytes(kind, ne, seed=seed + index)), np.uint8).reshape(-1, 34)
            blocks[:, :2] = rng.uniform(-1, 1, len(blocks)).astype("<f2").view(np.uint8).reshape(-1, 2)
            data = blocks.tobytes()
        else:
            data = tensor_bytes(kind, ne, seed=seed + index)
        out.append((f"blk.{LAYERS}.{name}", kind, ne, data))
    return out


def _write_embedded(path: Path, seed: int) -> Path:
    """The tiny model with its drafter as a NextN block in the same GGUF (no separate MTP GGUF)."""
    a = "qwen4exp."
    changes = {a + "block_count": (4, LAYERS + 1), a + "nextn_predict_layers": (4, 1),
               a + "attention.compress_ratios": (9, (5, [0, 0, 0, 4, 0]))}  # one per block, the NextN one's too
    return write_gguf(path, fixture.metadata(**changes), fixture.tensors() + _nextn_tensors(seed))


def _convert(gguf_path: Path, mtp_path: Path | None, out: Path) -> Path:
    with GgufModel(gguf_path) as gguf:
        mtp = GgufModel(mtp_path) if mtp_path else None
        try:
            model = qwen4_exp.build_model(gguf, mtp=mtp)
            qwen4_exp.bind_ngram_volume(model, VOLUME)
            recipe = Recipe(model)
            qwen4_exp_gguf(model, recipe, {"base": gguf})
            convert(model, recipe, out, device="cpu")
        finally:
            if mtp is not None:
                mtp.close()
    return out


def _payload(path: Path) -> bytes:
    with Artifact(path) as artifact:
        return artifact.read_range(0, artifact.payload_bytes)


def _directory(path: Path) -> bytes:
    with Artifact(path) as artifact, path.open("rb") as stream:
        return stream.read(artifact.payload_offset)[HEADER.size:]  # past the magic, length and artifact id


@pytest.fixture
def sources(tmp_path):
    text = fixture.write(tmp_path / "text.gguf")
    old = fixture.write_mtp(tmp_path / "old-mtp.gguf")
    new = _updated_mtp(tmp_path / "new-mtp.gguf")
    return text, old, new


def test_graft_writes_the_fresh_conversion_and_the_backup_restores_it(tmp_path, sources):
    text, old, new = sources
    artifact = _convert(text, old, tmp_path / "a.ninfer")
    original = _payload(artifact)
    with Artifact(artifact) as a:
        artifact_id = a.artifact_id
    fresh = _convert(text, new, tmp_path / "fresh.ninfer")
    assert _payload(fresh) != original

    done = graft(artifact, text, mtp_gguf=new, base_model=text, base_mtp_gguf=old, backup=tmp_path / "backup",
                 progress=quiet)
    assert done == "grafted"
    # Exactly what a fresh conversion of the updated source writes: payload and directory.
    assert _payload(artifact) == _payload(fresh)
    assert _directory(artifact) == _directory(fresh)
    with Artifact(artifact) as a:
        assert a.artifact_id == artifact_id  # the id stays, so files keyed by it still apply
    assert graft(artifact, text, mtp_gguf=new, backup=None, dry_run=True, progress=quiet) == "unchanged"

    restore(tmp_path / "backup", progress=quiet)
    assert _payload(artifact) == original


def test_graft_refuses_an_artifact_that_is_not_the_base_conversion(tmp_path, sources):
    text, old, new = sources
    artifact = _convert(text, old, tmp_path / "a.ninfer")
    original = _payload(artifact)
    with pytest.raises(GraftError, match="is not .* conversion"):
        graft(artifact, text, mtp_gguf=new, base_model=text, base_mtp_gguf=new, backup=tmp_path / "b",
              progress=quiet)
    assert _payload(artifact) == original
    assert not any((tmp_path / "b").iterdir())  # no backup, and the staged conversions are gone


def test_graft_refuses_a_source_whose_text_model_differs(tmp_path, sources):
    text, old, new = sources
    artifact = _convert(text, old, tmp_path / "a.ninfer")
    other = fixture.write(tmp_path / "other.gguf",
                          metadata_changes={"qwen4exp.rope.freq_base": (6, 1000000.0)})
    with pytest.raises(GraftError, match="text config differs"):
        graft(artifact, other, mtp_gguf=new, backup=tmp_path / "b", progress=quiet)


def test_dry_run_and_restore_leave_unrelated_bytes(tmp_path, sources):
    text, old, new = sources
    artifact = _convert(text, old, tmp_path / "a.ninfer")
    original = _payload(artifact)
    assert graft(artifact, text, mtp_gguf=new, backup=None, dry_run=True, progress=quiet) == "dry run"
    assert _payload(artifact) == original
    graft(artifact, text, mtp_gguf=new, backup=tmp_path / "b", progress=quiet)
    with pytest.raises(FileExistsError):  # a backup is never overwritten
        graft(artifact, text, mtp_gguf=old, backup=tmp_path / "b", progress=quiet)
    restore(tmp_path / "b", progress=quiet)
    restore(tmp_path / "b", progress=quiet)  # already restored: nothing to do
    assert _payload(artifact) == original


def test_graft_of_a_drafter_embedded_in_the_main_gguf(tmp_path):
    """Qwen4's GGUFs: the drafter is the NextN block after the text layers, and no MTP GGUF is given."""
    old = _write_embedded(tmp_path / "old.gguf", seed=5000)
    new = _write_embedded(tmp_path / "new.gguf", seed=9000)
    artifact = _convert(old, None, tmp_path / "a.ninfer")
    original = _payload(artifact)
    with Artifact(artifact) as a:
        artifact_id = a.artifact_id
    fresh = _convert(new, None, tmp_path / "fresh.ninfer")
    assert _payload(fresh) != original

    # A base that is not the artifact's conversion is refused before anything is written.
    with pytest.raises(GraftError, match="is not .* conversion"):
        graft(artifact, new, base_model=new, backup=tmp_path / "refused", progress=quiet)
    assert _payload(artifact) == original

    assert graft(artifact, new, base_model=old, backup=tmp_path / "backup", progress=quiet) == "grafted"
    assert _payload(artifact) == _payload(fresh)
    assert _directory(artifact) == _directory(fresh)
    with Artifact(artifact) as a:
        assert a.artifact_id == artifact_id  # the id stays, so files keyed by it still apply
    assert graft(artifact, new, backup=None, dry_run=True, progress=quiet) == "unchanged"

    restore(tmp_path / "backup", progress=quiet)
    assert _payload(artifact) == original


def test_a_second_writer_is_locked_out_and_a_late_opener_is_reported(tmp_path, sources, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    text, old, new = sources
    artifact = _convert(text, old, tmp_path / "a.ninfer")
    original = _payload(artifact)
    with artifact.open("rb") as other:  # another graft or restore holding the lock
        fcntl.flock(other.fileno(), fcntl.LOCK_EX)
        with pytest.raises(GraftError, match="locked by another graft or restore"):
            graft(artifact, text, mtp_gguf=new, backup=tmp_path / "b", progress=quiet)
    assert _payload(artifact) == original
    # The refused write left no backup behind, so the same --backup works on retry.
    assert not (tmp_path / "b" / graft_mtp.BACKUP_PAYLOAD).exists()
    assert not (tmp_path / "b" / graft_mtp.BACKUP_MANIFEST).exists()

    # A process that opens the artifact after the first open-file scan is caught by the second one.
    scans = iter([[], [424242]])
    monkeypatch.setattr(graft_mtp, "_open_elsewhere", lambda _paths: next(scans))
    with pytest.raises(GraftError, match=r"processes \[424242\] opened the artifact while it was being written"):
        graft(artifact, text, mtp_gguf=new, backup=tmp_path / "c", progress=quiet)
    assert _payload(artifact) == _payload(_convert(text, new, tmp_path / "fresh.ninfer"))  # written and verified
