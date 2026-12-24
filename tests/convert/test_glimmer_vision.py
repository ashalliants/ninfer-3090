"""Muse Glimmer's vision tower: what the converter writes for the shared Qwen encoder to read."""

from __future__ import annotations

import json

import pytest
from safetensors.torch import save_file
import torch

from tools.convert import glimmer
from tools.convert.model import Model
from tools.convert.official_recipes import glimmer_vision_bf16
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

DEPTH, H, HEADS, FF, WIDTH, TEXT, PATCH, SIDE = 2, 16, 2, 24, 12, 20, 2, 4
TEXT_CONFIG = {"model_type": glimmer.MODEL_TYPE, "hidden_size": TEXT, "rms_norm_eps": 1e-6}


def _checkpoint(root, **vision_changes):
    root.mkdir()
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"], "out_hidden_size": 4 * H,
        "projector_hidden_act": "gelu", "projector_hidden_size": WIDTH,
        "vision_config": {
            "model_type": "muse_glimmer_vision", "hidden_act": "gelu", "use_ij_pos_encoding": True,
            "num_hidden_layers": DEPTH, "hidden_size": H, "intermediate_size": FF, "num_attention_heads": HEADS,
            "patch_size": PATCH, "patch_temporal": 2, "merge_size": 2, "max_position_embeddings": SIDE * SIDE,
            "pos_emb_height": SIDE, "pos_emb_width": SIDE, "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, **vision_changes,
        },
    }
    (root / "config.json").write_text(json.dumps(config))
    geometry = {"patch_size": PATCH, "temporal_patch_size": 2, "merge_size": 2}
    (root / "processor_config.json").write_text(json.dumps({
        "image_processor": {**geometry, "max_image_tokens": 64}, "video_processor": geometry}))
    shapes = {
        "vision_tower.patch_embedder.patch_embedding.weight": (H, 3 * 2 * PATCH * PATCH),
        "vision_tower.patch_embedder.position_embedding_table.weight": (SIDE * SIDE, H),
        "vision_adapter.fc1.weight": (WIDTH, 4 * H), "vision_adapter.fc2.weight": (WIDTH, WIDTH),
        "vision_projection.weight": (TEXT, WIDTH),
    }
    for norm in ("ln_pre", "ln_post"):
        shapes |= {f"vision_tower.{norm}.{kind}": (H,) for kind in ("weight", "bias")}
    for i in range(DEPTH):
        layer = f"vision_tower.layers.{i}."
        for field, (n, k) in {"attn.q_proj": (H, H), "attn.k_proj": (H, H), "attn.v_proj": (H, H),
                              "attn.proj": (H, H), "mlp.fc1": (FF, H), "mlp.fc2": (H, FF)}.items():
            shapes |= {layer + field + ".weight": (n, k), layer + field + ".bias": (n,)}
        for norm in ("norm1", "norm2"):
            shapes |= {f"{layer}{norm}.{kind}": (H,) for kind in ("weight", "bias")}
    generator = torch.Generator().manual_seed(7)
    tensors = {"model." + name: torch.randn(shape, generator=generator).to(torch.bfloat16)
               for name, shape in shapes.items()}
    save_file(tensors, root / "model.safetensors")
    return {name: value.float() for name, value in tensors.items()}


def _values(model, name):
    parameter = model.parameters[name]
    return parameter.source.values().reshape(parameter.shape).float()


def test_reordered_matrices_compute_the_checkpoints_products(tmp_path):
    tensors = _checkpoint(tmp_path / "source")
    model = Model(components={"text": {"config": TEXT_CONFIG}})
    with SafetensorsSource(tmp_path / "source") as store:
        glimmer.add_vision(model, store)
        generator = torch.Generator().manual_seed(8)
        # A patch reaches the encoder as (channel, frame, y, x); the checkpoint flattens (frame, channel, y, x).
        patch = torch.randn(3, 2, PATCH, PATCH, generator=generator)
        ours = _values(model, "vision/patch_embedding") @ patch.reshape(-1)
        theirs = tensors["model.vision_tower.patch_embedder.patch_embedding.weight"] @ patch.transpose(0, 1).reshape(-1)
        torch.testing.assert_close(ours, theirs)
        # The merger gets a block's four patches one after another; the checkpoint interleaves them per channel.
        block = torch.randn(4, H, generator=generator)
        ours = _values(model, "vision/merger/fc1") @ block.reshape(-1)
        theirs = tensors["model.vision_adapter.fc1.weight"] @ block.T.reshape(-1)
        torch.testing.assert_close(ours, theirs)
        for ours, theirs in {
            "vision/merger/projection": "vision_projection.weight",
            "vision/pre_norm_bias": "vision_tower.ln_pre.bias",
            "vision/layers/1/attention/key": "vision_tower.layers.1.attn.k_proj.weight",
            "vision/layers/0/mlp/fc2": "vision_tower.layers.0.mlp.fc2.weight",
        }.items():
            assert torch.equal(_values(model, ours), tensors["model." + theirs]), ours
    config = model.components["vision"]["config"]
    assert config["layer_types"] == ["window_attention", "full_attention"]
    assert (config["projector_hidden_size"], config["max_image_tokens"]) == (WIDTH, 64)


def test_tower_is_added_to_a_converted_artifact(tmp_path):
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ArtifactError
    from tools.convert.add_mmproj import add_mmproj

    _checkpoint(tmp_path / "source")
    text = Model(components={"text": {"config": TEXT_CONFIG}})
    with SafetensorsSource(tmp_path / "source") as store:
        # Any text tensor stands for the model: the tool copies whatever the base holds.
        glimmer._Builder(text).text_vector("text/final_norm", store, "model.vision_projection.weight", (TEXT, WIDTH))
        convert(text, Recipe(text), tmp_path / "text.ninfer", device="cpu")
    add_mmproj(tmp_path / "text.ninfer", tmp_path / "source", tmp_path / "vision.ninfer", progress=lambda _: None)

    whole = Model(components={"text": {"config": TEXT_CONFIG}})
    with SafetensorsSource(tmp_path / "source") as store:
        glimmer.add_vision(whole, store)
        recipe = Recipe(whole)
        glimmer_vision_bf16(whole, recipe, {})
    with Artifact(tmp_path / "text.ninfer") as a, Artifact(tmp_path / "vision.ninfer") as b:
        assert b.directory.components["vision"]["target"] == "text"
        assert {n for n in b.directory.bindings if n.startswith("vision/")} == set(whole.parameters)
        for obj in a.directory.objects:
            assert b"".join(b.iter_object(obj.id)) == b"".join(a.iter_object(obj.id))
        assert {o.format for o in b.directory.objects if o.id.startswith("vision/")} == {"bf16"}
    with pytest.raises(ArtifactError, match="already has a vision component"):
        add_mmproj(tmp_path / "vision.ninfer", tmp_path / "source", tmp_path / "twice.ninfer", progress=lambda _: None)


@pytest.mark.parametrize("change, message", [
    ({"hidden_act": "gelu_pytorch_tanh"}, "hidden_act"),
    ({"pos_emb_width": 2 * SIDE}, "square"),
    ({"layer_types": ["window_attention"]}, "every block"),
])
def test_unsupported_towers_are_refused(tmp_path, change, message):
    _checkpoint(tmp_path / "source", **change)
    model = Model(components={"text": {"config": TEXT_CONFIG}})
    with SafetensorsSource(tmp_path / "source") as store, pytest.raises(ValueError, match=message):
        glimmer.add_vision(model, store)
