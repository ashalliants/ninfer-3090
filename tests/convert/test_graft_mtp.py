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


def _convert(gguf_path: Path, mtp_path: Path, out: Path) -> Path:
    with GgufModel(gguf_path) as gguf, GgufModel(mtp_path) as mtp:
        model = qwen4_exp.build_model(gguf, mtp=mtp)
        qwen4_exp.bind_ngram_volume(model, VOLUME)
        recipe = Recipe(model)
        qwen4_exp_gguf(model, recipe, {"base": gguf})
        convert(model, recipe, out, device="cpu")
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
