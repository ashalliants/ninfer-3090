"""The Qwen4 synthetic geometries (tests/convert/qwen4_exp_synthetic.py) against the converter's
metadata parsing, tensor mapping and shape checks, without writing any weights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools.convert.qwen4_exp import _check_shapes, _mtp_shapes, has_ple, ffn_kind, name_map, text_config
from tools.convert.sources.gguf import GGML_TYPES

from .qwen4_exp_synthetic import GEOMETRIES, metadata, mtp_specs, specs


class _Gguf:
    """The GgufModel surface the converter's checks read: tensor shapes (rows first) and types."""

    def __init__(self, items, tensors):
        self.metadata = {key: value[1] if kind == 9 else value for key, kind, value in items}
        self.tensors = {
            name: SimpleNamespace(shape=tuple(reversed(ne)), type=GGML_TYPES[kind]) for name, kind, ne in tensors
        }

    def tensor(self, name):
        return self.tensors[name]


@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
@pytest.mark.parametrize("layers", [4, 8])
def test_geometry_maps_and_checks(geometry, layers):
    g = GEOMETRIES[geometry]
    gguf = _Gguf(metadata(g, layers), specs(g, layers))
    config = text_config(gguf.metadata)
    assert config["hidden_size"] == g.hidden and config["num_hidden_layers"] == layers
    assert config["num_attention_heads"] == g.heads and config["num_key_value_heads"] == g.kv_heads
    assert config["hc_lowrank"] == g.hc_rank and config["vocab_size"] == g.vocab
    assert "mrope_section" not in config["rope_parameters"]
    assert config["layer_types"] == ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(layers)]
    if g.experts is None:
        assert ffn_kind(config) == "dense" and config["intermediate_size"] == g.intermediate
    else:
        assert ffn_kind(config) == "moe" and config["num_experts"] == g.experts[0]
        assert config["num_experts_per_tok"] == g.experts[1]
    assert has_ple(config) == (g.ple is not None)
    if g.ple is not None:
        assert config["ple_layer_ids"] == [g.ple[0]] and config["ple_embed_dim"] == g.ple[1]
    _check_shapes(gguf, config)
    mapped = name_map(gguf, config)
    assert len(mapped) >= len(gguf.tensors) - (1 if g.ple is not None else 0)
    assert _mtp_shapes(config) == {name: tuple(reversed(ne)) for name, _, ne in mtp_specs(g)}
