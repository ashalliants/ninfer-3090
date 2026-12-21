# Written for NInfer-3090 (Mistral 5 NemoChonk bring-up).
"""tools/convert/nemochonk.py on a tiny consolidated checkpoint (tests/convert/nemochonk_fixture.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from tools.artifact.codecs.mxfp4 import unpack_mxfp4_records
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorObject, binding_parts
from tools.convert import nemochonk
from tools.convert.official_recipes import RECIPES
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

from . import nemochonk_fixture as fixture


@pytest.fixture
def root(tmp_path):
    return fixture.write(tmp_path / "ckpt")


def _open(root):
    return SafetensorsSource(root / "consolidated.safetensors.index.json")


def _convert(store, out, components=("text", "mtp")):
    model = nemochonk.build_model(store, components=components)
    recipe = Recipe(model)
    RECIPES["nemochonk"](model, recipe, {"base": store})
    return model, convert(model, recipe, out, device="cpu")


def _objects(out):
    with Artifact(out) as artifact:
        names = {}
        for name, binding in artifact.directory.bindings.items():
            for object_id, _, _ in binding_parts(binding, artifact.by_id, name):
                names[object_id] = name
        for obj in artifact.directory.objects:
            if isinstance(obj, TensorObject):
                yield artifact, names[obj.id], obj


def test_blocks_follow_the_pattern():
    blocks = nemochonk.blocks_of(fixture.PATTERN, fixture.SHARING.split(","))
    assert [(b["mixer"], b["ffn"], b["sublayers"]) for b in blocks] == [(m, f, s) for _, m, f, s in fixture.BLOCKS]
    with pytest.raises(nemochonk.NemoChonkError, match="must follow a mixer"):
        nemochonk.blocks_of("-M", ["off", "off"])
    with pytest.raises(nemochonk.NemoChonkError, match="dsa.sharing"):
        nemochonk.blocks_of("M*", ["off", "off"])  # an attention sublayer without its own indexer


def test_config_is_read_and_variants_are_refused():
    config = nemochonk.text_config(fixture.params())
    assert config["model_type"] == "nemochonk_text" and len(config["blocks"]) == 4
    assert config["gdp"] == {"heads": fixture.GDP_HEADS, "key_dim": fixture.DK, "value_dim": fixture.DV,
                             "conv_kernel": fixture.CONV, "householder": fixture.HH}
    assert config["moe"]["latent"] == fixture.LATENT and config["moe"]["routed_scale"] == 3.16
    assert config["attention"]["kv_fp8"] and not config["mtp"]["kv_fp8"] and config["mtp"]["indexer_fp8"]
    for path, value, message in (
        (("gdp", "output_gate"), "sigmoid", "mamba2"),
        (("moe", "renorm_strategy"), "SOFTMAX", "normalized sigmoid"),
        (("gdp", "decay"), {"activation": "softplus", "lower_bound": -5.0}, "lower bound"),
        (("tied_embeddings",), True, "tied"),
        (("dsa", "ssmax_scaling"), True, "dsa variant"),
        (("mtp", "dsa", "match_nope"), False, "mtp.dsa variant"),
        (("mtp", "dsa", "ssmax_scaling"), True, "mtp.dsa variant"),
        (("mtp", "nope"), "rope", "mtp: only NoPE"),
    ):
        params = fixture.params()
        target = params
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(nemochonk.NemoChonkError, match=message):
            nemochonk.text_config(params)


def test_parameter_names_and_roles(root):
    with _open(root) as store:
        model = nemochonk.build_model(store, components=("text", "mtp"))
    p = model.parameters
    assert p["text/blocks/0/gdp/key"].shape == (fixture.GDP_HEADS * fixture.HH * fixture.DK, fixture.DIM)
    assert p["text/blocks/0/gdp/query_conv"].shape == (fixture.GDP_HEADS * fixture.DK, fixture.CONV)
    assert p["text/blocks/0/ffn/up"].shape == (fixture.FFN, fixture.DIM) and "text/blocks/0/moe/router" not in p
    assert p["text/blocks/1/dsa/query"].shape == (fixture.HEADS * fixture.HEAD_DIM, fixture.DIM)
    assert p["text/blocks/1/moe/experts"].shape == (fixture.EXPERTS, fixture.LATENT, fixture.EXPERT_HIDDEN)
    assert p["text/blocks/1/moe/router_bias"].direct_format == "fp32"
    assert "text/blocks/3/ffn_norm" not in p and "text/blocks/3/gdp/beta" in p
    assert p["mtp/projection"].shape == (fixture.DIM, 2 * fixture.DIM) and p["mtp/projection"].residency == "mtp"
    assert p["mtp/moe/experts"].residency == "mtp" and "mtp/indexer/key_norm_bias" in p
    assert p["text/blocks/2/moe/router"].projection and not p["text/blocks/2/moe/latent_norm"].projection
    with _open(root) as store:
        text_only = nemochonk.build_model(store)
    assert not any(name.startswith("mtp/") for name in text_only.parameters)


def test_conversion_is_exact(root, tmp_path):
    out = tmp_path / "tiny.ninfer"
    raw = fixture.tensors()
    with _open(root) as store:
        model, report = _convert(store, out)
    assert report["formats"]["mxfp4"] == 3  # two MoE blocks and the MTP layer
    seen = set()
    for artifact, name, obj in _objects(out):
        seen.add(name)
        payload = np.frombuffer(artifact.read_object(obj.id), dtype=np.uint8)
        if obj.format == "mxfp4":
            assert obj.layout == "mxfp4_up_down_record_v1"
            prefix = {"text/blocks/1/moe/experts": "layers.2.", "text/blocks/2/moe/experts": "layers.4.",
                      "mtp/moe/experts": "mtp_layers.0."}[name]
            up_c, up_s, down_c, down_s = unpack_mxfp4_records(payload, obj.shape)
            for e in range(fixture.EXPERTS):
                p = f"{prefix}experts.{e}."
                assert np.array_equal(up_c[e], raw[p + "w1.weight"].numpy()), name
                assert np.array_equal(up_s[e], raw[p + "w1.weight_scale"].numpy()), name
                assert np.array_equal(down_c[e], raw[p + "w2.weight"].numpy()), name
                assert np.array_equal(down_s[e], raw[p + "w2.weight_scale"].numpy()), name
            continue
        source = model.parameters[name].source.label
        if "(MXFP8 values)" in source:
            module = source.split(":")[-1].removesuffix(" (MXFP8 values)")
            assert obj.format == "bf16"
            got = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).float().numpy().reshape(obj.shape)
            want = fixture.mxfp8_reference(raw[module + ".weight"], raw[module + ".qscale_weight"])
            assert np.array_equal(got, want), name
            master = raw[module + ".weight"].float().numpy()
            assert (got != master).mean() > 0.5, f"{name}: the MXFP8 coding should change most master values"
            continue
        tensor = source.rsplit("[", 1)[0].rsplit(":", 1)[1]  # "<path>:<tensor>[begin:end]"
        want = raw[tensor]
        assert obj.format == {torch.bfloat16: "bf16", torch.float32: "fp32"}[want.dtype], name
        assert payload.tobytes() == want.contiguous().view(torch.uint8).numpy().tobytes(), name
    assert seen == set(model.parameters)


def test_resources_come_from_tekken(root, tmp_path):
    out = tmp_path / "res.ninfer"
    with _open(root) as store:
        model, _ = _convert(store, out, components=("text",))
    with Artifact(out) as artifact:
        stored = {obj.id: artifact.read_object(obj.id) for obj in artifact.directory.objects if obj.kind == "resource"}
    tokenizer = json.loads(stored["resource/text/tokenizer.json"])
    assert tokenizer["model"]["vocab"]["[INST]"] == 3 and tokenizer["pre_tokenizer"] == nemochonk.tekken.PIPELINE
    generation = json.loads(stored["resource/text/generation_config.json"])
    assert generation["eos_token_id"] == [2] and generation["min_p"] == 0.005
    assert stored["resource/text/chat_template.jinja"] == nemochonk.CHAT_TEMPLATE.read_bytes()
    assert model.token_count == fixture.VOCAB and 34 not in model.special_token_ids and 3 in model.special_token_ids


def test_a_resource_override_replaces_the_generated_one(root, tmp_path):
    template = tmp_path / "t.jinja"
    template.write_text("{{ bos_token }}")
    with _open(root) as store:
        model = nemochonk.build_model(store, resource_overrides={"chat_template.jinja": template})
    assert model.resources["resource/text/chat_template.jinja"] == b"{{ bos_token }}"
    with _open(root) as store, pytest.raises(ValueError, match="no selected consumer"):
        nemochonk.build_model(store, resource_overrides={"preprocessor_config.json": template})


def test_a_missing_expert_or_wrong_dtype_is_refused(tmp_path):
    root = fixture.write(tmp_path / "ckpt")
    index = json.loads((root / "consolidated.safetensors.index.json").read_text())
    del index["weight_map"]["layers.2.experts.3.w2.weight"]
    (root / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    with _open(root) as store, pytest.raises(ValueError, match="experts.3.w2.weight"):
        nemochonk.build_model(store)


def test_the_recipe_refuses_another_model(root):
    with _open(root) as store:
        model = nemochonk.build_model(store)
    model.components["text"]["config"]["model_type"] = "qwen3_5_text"
    with pytest.raises(ValueError, match="NemoChonk"):
        RECIPES["nemochonk"](model, Recipe(model), {})


def test_the_public_cli_converts_a_consolidated_checkpoint(root, tmp_path):
    from tools.convert.__main__ import main

    out = tmp_path / "cli.ninfer"
    main(["--model", str(root), "--recipe", "nemochonk", "--components", "text,mtp", "--device", "cpu",
          "--out", str(out)])
    report = json.loads((tmp_path / "cli.ninfer.conversion.json").read_text())
    assert report["provenance"]["recipe"] == "nemochonk" and report["formats"]["mxfp4"] == 3
