"""Nanbeige converter contract: BF16-direct recipe and the fixed attention geometry."""

from __future__ import annotations

import pytest
import torch

from tools.artifact.formats import DirectFormat, get_format
from tools.convert.methods import cast_direct
from tools.convert.model import Model, Parameter
from tools.convert.nanbeige import text_config
from tools.convert.official_recipes import RECIPES
from tools.convert.recipe import Recipe, default_layout
from tools.convert.sources.logical import LogicalSource, array_source


def _model():
    # Parameter kinds mirror tools/convert/nanbeige.py build_model: projections carry
    # inputs (including text/output_head), embedding and norms do not.
    shapes = {
        "text/token_embedding": ((16, 8), ()),
        "text/output_head": ((16, 8), ("text/final_hidden",)),
        "text/final_norm": ((8,), ()),
        "text/layers/0/input_norm": ((8,), ()),
        "text/layers/0/attention/query": ((16, 8), ("mixer_input",)),
        "text/layers/0/attention/key": ((8, 8), ("mixer_input",)),
        "text/layers/0/attention/value": ((8, 8), ("mixer_input",)),
        "text/layers/0/attention/output": ((8, 16), ("attention_output_input",)),
        "text/layers/0/post_attention_norm": ((8,), ()),
        "text/layers/0/mlp/gate": ((12, 8), ("ffn_input",)),
        "text/layers/0/mlp/up": ((12, 8), ("ffn_input",)),
        "text/layers/0/mlp/down": ((8, 12), ("mlp/product",)),
    }
    model = Model({"text": {"config": {}}})
    for name, (shape, inputs) in shapes.items():
        model.add(
            Parameter(name, shape, array_source(torch.zeros(shape), name), inputs=inputs)
        )
    return model


@pytest.mark.parametrize("recipe_name", ["nanbeige", "nanbeige_bf16"])
def test_nanbeige_recipe_stores_only_bf16_direct(recipe_name):
    # TextProgram binds every weight through weight_tensor(), which accepts only a
    # resident contiguous direct tensor; a grouped format (e.g. q8_g32_fp16) throws at
    # first use. The stored recipe must therefore assign BF16 direct throughout --
    # Q8, where used, is a load-time requantization, not the stored representation.
    model = _model()
    recipe = Recipe(model)
    RECIPES[recipe_name](model, recipe, sources=None)
    for name, selections in recipe.selections.items():
        for selection in selections:
            assert selection.format == "bf16", name
            assert isinstance(get_format(selection.format), DirectFormat), name
            assert default_layout(selection.format) == "contiguous_le_v1", name
            assert selection.layout in (None, "contiguous_le_v1"), name
            assert selection.method is cast_direct, name
    # Regression: output_head is a projection (it has inputs), so the old recipe
    # Q8-assigned it and the logits projection threw in weight_tensor().
    assert model.parameters["text/output_head"].projection
    assert [s.format for s in recipe.selections["text/output_head"]] == ["bf16"]


def _source_config(**overrides):
    config = {
        "architectures": ["NanbeigeForCausalLM"],
        "hidden_size": 3072,
        "vocab_size": 166144,
        "num_hidden_layers": 22,
        "max_position_embeddings": 4096,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 10752,
    }
    config.update(overrides)
    return config


def test_nanbeige_text_config_accepts_supported_geometry():
    result = text_config(_source_config(), mtp=False)
    assert (result["head_dim"], result["num_attention_heads"], result["num_key_value_heads"]) == (
        128,
        48,
        8,
    )
    assert result["num_layer_visits"] == 22


@pytest.mark.parametrize(
    "overrides",
    [
        {"head_dim": 64},
        {"num_attention_heads": 32, "num_key_value_heads": 8},
        {"num_attention_heads": 48, "num_key_value_heads": 6},
    ],
)
def test_nanbeige_text_config_rejects_unsupported_geometry(overrides):
    # The attention op requires exactly head_dim=128, 48 query heads, 8 KV heads;
    # reject at conversion instead of failing late at load/execution.
    with pytest.raises(ValueError, match="supports only head_dim=128"):
        text_config(_source_config(**overrides), mtp=False)

def test_nanbeige_recipe_stores_projections_bf16_direct():
    # The forward binds weights through weight_tensor() (resident contiguous direct only)
    # and requantizes layer projections to Q8_0 at load, so the stored recipe must not
    # assign a grouped format such as q8_g32_fp16.
    model = Model({"text": {"config": {}}})
    for name, inputs in (
        ("text/token_embedding", ()),
        ("text/output_head", ("text/final_hidden",)),
        ("text/layers/0/attention/query", ("text/layers/0/mixer_input",)),
        ("text/layers/0/input_norm", ()),
    ):
        model.add(
            Parameter(
                name,
                (4, 4),
                LogicalSource((4, 4), name, lambda begin, end: None),
                inputs=inputs,
            )
        )
    recipe = Recipe(model)
    RECIPES["nanbeige"](model, recipe, {})
    for selections in recipe.selections.values():
        assert [selection.format for selection in selections] == ["bf16"]
