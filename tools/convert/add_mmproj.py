"""Add a vision tower to an already converted qwen4exp or Muse Glimmer 1.5 artifact.

Writes a new artifact; the input is not modified. Every base object, binding and use is copied
as it is, so the text and MTP components decode exactly as before (the n-gram volume binding is
in the text config, so the base's ``.ngram`` volume still applies). The ``vision`` component is
built by the converter's own ``add_vision`` and recipe, the same objects a full conversion with the
tower writes; its objects take a ``vision/`` prefix so their ids do not collide with the base's.

The tower comes from an mmproj GGUF for qwen4exp, and for Muse Glimmer from the full-precision
checkpoint's directory (``Muse-Glimmer-1.5-30B``: ``config.json``, ``processor_config.json`` and the
safetensors holding ``model.vision_*``).

This saves re-reading the text weights: a 35B GGUF is 60 GB to stream again, the mmproj under 1 GB.

    python -m tools.convert.add_mmproj BASE.ninfer MMPROJ.gguf OUTPUT.ninfer
    python -m tools.convert.add_mmproj GLIMMER.ninfer Muse-Glimmer-1.5-30B/ OUTPUT.ninfer
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, ResourceObject, ResourceSpec, TensorObject, TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter

from . import glimmer, qwen4_exp
from .model import Model
from .official_recipes import glimmer_vision_bf16, qwen4_exp_gguf
from .recipe import Recipe
from .sources.gguf import GgufModel
from .sources.safetensors import SafetensorsSource

PREFIX = "vision/"
# Text model_type -> the tower's reader, its builder and its recipe.
TOWERS = {
    "qwen4_exp_text": (GgufModel, qwen4_exp.add_vision, qwen4_exp_gguf),
    glimmer.MODEL_TYPE: (SafetensorsSource, glimmer.add_vision, glimmer_vision_bf16),
}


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
    with Artifact(base_path) as base:
        directory = base.directory
        if "text" not in directory.components:
            raise ArtifactError(f"{base_path} has no text component")
        kind = directory.components["text"].get("config", {}).get("model_type")
        if kind not in TOWERS:
            raise ArtifactError(f"{base_path} is not a qwen4exp or Muse Glimmer artifact")
        if "vision" in directory.components:
            raise ArtifactError(f"{base_path} already has a vision component")

        open_tower, add_vision, configure = TOWERS[kind]
        with open_tower(mmproj_path) as tower:
            model = Model(components={"text": directory.components["text"]})
            add_vision(model, tower)
            recipe = Recipe(model)
            configure(model, recipe, {})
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
    parser.add_argument("base", type=Path, help="a converted artifact without a vision tower")
    parser.add_argument("mmproj", help="the tower: an mmproj GGUF (a path or an https URL), or for Muse Glimmer the "
                        "full-precision checkpoint's directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    add_mmproj(args.base, args.mmproj, args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
