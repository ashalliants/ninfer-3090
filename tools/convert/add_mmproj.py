"""Add a vision tower (an mmproj GGUF) to an already converted qwen4exp artifact.

Writes a new artifact; the input is not modified. Every base object, binding and use is copied
as it is, so the text and MTP components decode exactly as before (the n-gram volume binding is
in the text config, so the base's ``.ngram`` volume still applies). The ``vision`` component is
built by the converter's own :func:`tools.convert.qwen4_exp.add_vision` and ``qwen4_exp_gguf``
recipe, the same objects a ``--mmproj`` conversion writes; its objects take a ``vision/`` prefix
so their ids do not collide with the base's.

This saves re-reading the text weights: a 35B GGUF is 60 GB to stream again, the mmproj under 1 GB.

    python -m tools.convert.add_mmproj BASE.ninfer MMPROJ.gguf OUTPUT.ninfer
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, ResourceObject, ResourceSpec, TensorObject, TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter

from . import qwen4_exp
from .model import Model
from .official_recipes import qwen4_exp_gguf
from .recipe import Recipe
from .sources.gguf import GgufModel

PREFIX = "vision/"


def _base_spec(obj):
    if isinstance(obj, TensorObject):
        return TensorSpec(obj.id, obj.shape, obj.format, obj.layout)
    if isinstance(obj, ResourceObject):
        return ResourceSpec(obj.id, obj.bytes, obj.encoding)
    raise TypeError(type(obj).__name__)


def _renamed(binding: dict, renamed: dict[str, str]) -> dict:
    if "object" in binding:
        return {**binding, "object": renamed[binding["object"]]}
    return {**binding, "parts": [{**part, "object": renamed[part["object"]]} for part in binding["parts"]]}


def add_mmproj(base_path: Path, mmproj_path: Path | str, output: Path, *, progress=print) -> None:
    with Artifact(base_path) as base, GgufModel(mmproj_path) as mmproj:
        directory = base.directory
        if "text" not in directory.components:
            raise ArtifactError(f"{base_path} has no text component")
        if directory.components["text"].get("config", {}).get("model_type") != "qwen4_exp_text":
            raise ArtifactError(f"{base_path} is not a qwen4exp artifact")
        if "vision" in directory.components:
            raise ArtifactError(f"{base_path} already has a vision component")

        model = Model(components={"text": directory.components["text"]})
        qwen4_exp.add_vision(model, mmproj)
        recipe = Recipe(model)
        qwen4_exp_gguf(model, recipe, {})
        prepared = recipe.prepare(device="cpu", rows_per_chunk=512)
        if prepared.auxiliaries:
            raise ArtifactError("the vision recipe produced auxiliary objects; this tool does not carry them")

        taken = {obj.id for obj in directory.objects}
        renamed = {job.spec.id: PREFIX + job.spec.id for job in prepared.weights}
        clashes = (set(renamed.values()) | set(model.resources)) & taken
        if clashes:
            raise ArtifactError(f"object ids already in the base: {sorted(clashes)[:4]}")
        if set(prepared.bindings) & set(directory.bindings):
            raise ArtifactError("the base already binds vision parameters")

        specs = [_base_spec(obj) for obj in directory.objects]
        specs += [ResourceSpec(key, len(data)) for key, data in model.resources.items()]
        specs += [dataclasses.replace(job.spec, id=renamed[job.spec.id]) for job in prepared.weights]
        provenance = dict(directory.provenance)
        provenance["added_components"] = list(provenance.get("added_components", [])) + [
            {"component": "vision", "mmproj": Path(str(mmproj_path)).name}
        ]
        writer = ArtifactWriter(
            output,
            specs,
            components={**directory.components, "vision": model.components["vision"]},
            bindings={**directory.bindings, **{k: _renamed(v, renamed) for k, v in prepared.bindings.items()}},
            uses=[*directory.uses, *prepared.uses],
            metadata=directory.metadata,
            provenance=provenance,
        )
        with writer:
            for index, obj in enumerate(directory.objects):
                if index % 100 == 0:
                    progress(f"[base {index}/{len(directory.objects)}] {obj.id}")
                writer.write_object(obj.id, base.iter_object(obj.id))
            for key, data in model.resources.items():
                writer.write_object(key, data)
            for index, job in enumerate(prepared.weights):
                job.prepared.produce(TensorOutput(writer, renamed[job.spec.id]))
            progress(f"[vision] {len(prepared.weights)} objects")
            writer.finish()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base", type=Path, help="a converted qwen4exp artifact without a vision tower")
    parser.add_argument("mmproj", help="the vision tower's mmproj GGUF (a path or an https URL)")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    add_mmproj(args.base, args.mmproj, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
