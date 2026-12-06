from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest
import torch

from tools.artifact import ngram_volume
from tools.convert import qwen4_exp
from tools.convert.__main__ import main
from tools.convert.official_recipes import qwen4_exp_gguf
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.gguf import GgufError, GgufModel

from . import qwen4_exp_fixture as fixture
from .gguf_writer import write_gguf
from .qwen4_exp_verify import verify

# Infernix a3edb450 parse_config's text keys (src/models/qwen4_exp/config.cpp:115-127).
INFERNIX_TEXT_KEYS = {
    "architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
    "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types",
    "num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
    "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
    "linear_value_head_dim", "linear_conv_kernel_dim", "output_gate_type", "num_experts",
    "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
    "norm_topk_prob", "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_kv_heads",
    "indexer_head_dim", "indexer_budget", "indexer_compress_ratio", "ple_layer_ids",
    "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram",
    "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "seed",
    "split_ngram_parts", "eos_token_id", "ngram_table",
}
# Its n-gram table keys (config.cpp:79-82).
INFERNIX_TABLE_KEYS = {
    "format", "rows", "row_bytes", "rows_per_block", "block_bytes", "header_bytes", "blocks",
    "file_bytes", "volume_id",
}


@pytest.fixture
def gguf_path(tmp_path):
    return fixture.write(tmp_path / "tiny.gguf")


def test_config_has_infernix_keys_from_metadata(gguf_path):
    with GgufModel(gguf_path) as gguf:
        config = qwen4_exp.text_config(gguf.metadata)
        model = qwen4_exp.build_model(gguf)
    assert set(model.config) == INFERNIX_TEXT_KEYS
    assert set(config) == INFERNIX_TEXT_KEYS - {"ngram_table"}
    assert config["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    assert config["rope_parameters"] == {
        "rope_theta": 1e7, "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1]
    }
    assert (config["linear_num_value_heads"], config["linear_value_head_dim"]) == (4, 16)
    assert (config["num_experts"], config["moe_intermediate_size"]) == (4, fixture.F)
    assert (config["hc_lowrank"], config["indexer_budget"], config["indexer_n_heads"]) == (
        fixture.LOW, 8, 2
    )
    # GGUF ple.layers=[1] is zero-based; Infernix's ple_layer_ids is one-based.
    assert config["ple_layer_ids"] == [2] and config["eos_token_id"] == 10
    assert config["ple_embed_dim"] == fixture.PLE_HEADS * fixture.PLE_DIM
    assert (
        config["ngram_vocab_size_base"],
        config["make_ngram_vocab_size_divisible_by"],
        config["seed"],
    ) == (98, 128, 1234)  # 98 is the smallest base whose next prime is 101 (after 97)
    assert qwen4_exp.ngram_table_rows(config) == fixture.PLE_ROWS
    table = model.config["ngram_table"]
    assert set(table) == INFERNIX_TABLE_KEYS and table["volume_id"] is None
    assert (table["format"], table["rows"], table["row_bytes"], table["rows_per_block"]) == (
        "ggml_iq4_nl", fixture.PLE_ROWS, 18, 227
    )
    assert (table["blocks"], table["file_bytes"]) == (3, 4 * 4096)


def test_hash_derivation_reproduces_the_real_gguf_literals():
    # Literal values of the Qwen3.8-Flash-Next GGUF metadata (scan of shard 1).
    assert qwen4_exp.layer_multipliers(248_320, 3, 1234, 0) == [
        23703573157769, 20109073645365, 8052911324071
    ]
    sizes, offsets, rows = qwen4_exp.head_tables(20_000_000, 16, 128, 0)
    assert sizes[:3] == [20000003, 20000023, 20000033] and sizes[-1] == 20000171
    assert offsets[1] == 20000003 and offsets[-1] == 300001275
    assert rows == 320_001_536


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"general.architecture": (8, "qwen35")}, "general.architecture"),
        ({"qwen4exp.attention.compress_ratios": (9, (5, [0, 0, 4, 0]))}, "compress_ratios"),
        ({"qwen4exp.ple.head_offsets": (9, (11, [0, 101, 205, 311]))}, "consecutive primes"),
        ({"qwen4exp.ple.head_offsets": (9, (11, [1, 102, 205, 312]))}, "consecutive primes"),
        ({"qwen4exp.ple.head_vocab_sizes": (9, (11, [101, 103, 109, 113]))}, "consecutive primes"),
        ({"qwen4exp.ple.layer_multipliers": (9, (11, [11, 13, 17]))}, "splitmix64"),
        ({"qwen4exp.ple.layers": (9, (5, [3]))}, "linear-attention"),
        ({"qwen4exp.ple.layers": (9, (5, [0, 1]))}, "at most one PLE layer"),
        ({"qwen4exp.rope.dimension_count": (4, 10)}, "rope sections"),
        ({"qwen4exp.expert_used_count": (4, 5)}, "expert_used_count"),
        ({"qwen4exp.attention.indexer.top_k": (4, 6)}, "indexer"),
        (
            {
                "qwen4exp.ple.ngram_size": (4, 1),
                "qwen4exp.ple.head_offsets": (9, (11, [])),
                "qwen4exp.ple.head_vocab_sizes": (9, (11, [])),
                "qwen4exp.ple.layer_multipliers": (9, (11, [11])),
            },
            "ple.ngram_size: expected at least 2",
        ),
        ({"qwen4exp.attention.layer_norm_rms_epsilon": (12, float("inf"))}, "finite"),
        ({"qwen4exp.attention.layer_norm_rms_epsilon": (12, float("nan"))}, "finite"),
        ({"qwen4exp.rope.freq_base": (12, float("inf"))}, "finite"),
        ({"qwen4exp.rope.freq_base": (12, -1.0)}, "positive"),
    ],
)
def test_inconsistent_metadata_is_rejected(tmp_path, changes, message):
    path = fixture.write(tmp_path / "bad.gguf", metadata_changes=changes)
    with GgufModel(path) as gguf, pytest.raises(GgufError, match=message):
        qwen4_exp.text_config(gguf.metadata)


def test_name_map_covers_every_tensor_once(gguf_path):
    with GgufModel(gguf_path) as gguf:
        model = qwen4_exp.build_model(gguf)
        mappings = qwen4_exp.name_map(gguf, model.config)
        assert {item.gguf for item in mappings} == set(gguf.tensors)
    banks = [name for name in model.parameters if name.endswith("/moe/experts")]
    assert banks == [qwen4_exp.expert_bank(layer) for layer in range(4)]
    # Three expert tensors become one bank per layer; the PLE table is the n-gram volume.
    assert len(model.parameters) == len(gguf.tensors) - 3 * 4 + 4 - 1
    # Each mixer's down and inject rows form one parent (the final mixer has no inject), as do
    # the GDN a and b projections and the PLE key and value projections.
    groups = [tuple(name.split("/", 3)[3] for name in g) for g in model.packing_groups]
    assert groups == [
        ("attn_hc/down", "attn_hc/inject"), ("mlp_hc/down", "mlp_hc/inject"),
        ("gdn/a_projection", "gdn/b_projection"),
        ("attn_hc/down", "attn_hc/inject"), ("mlp_hc/down", "mlp_hc/inject"),
        ("gdn/a_projection", "gdn/b_projection"), ("ple/key", "ple/value"),
        ("attn_hc/down", "attn_hc/inject"), ("mlp_hc/down", "mlp_hc/inject"),
        ("gdn/a_projection", "gdn/b_projection"),
        ("attn_hc/down", "attn_hc/inject"), ("mlp_hc/down", "mlp_hc/inject"),
    ]
    assert "text/ple/table" not in model.parameters
    assert model.parameters["text/layers/3/attention/query_norm"].direct_format == "bf16"
    conv = model.parameters["text/layers/0/gdn/convolution"]
    assert conv.direct_format == "bf16" and conv.shape == (4, 128)  # [K, C], the GGUF transposed
    assert model.parameters["text/layers/0/attn_hc/norm"].direct_format == "fp32"
    # The GGUF's F16 PLE convolution is widened exactly to FP32, the ple_conv_inject operand.
    assert model.parameters["text/layers/1/ple/convolution"].direct_format == "fp32"
    bank = model.parameters["text/layers/0/moe/experts"]
    assert bank.shape == (fixture.E, fixture.H, fixture.F)
    assert bank.inputs == ("text/layers/0/ffn_input",)
    assert qwen4_exp.expert_record_source(bank).format == "ggml_rec_iq2_s_q2_0"
    assert model.parameters["text/layers/0/moe/shared_score"].shape == (1, fixture.H)
    assert model.parameters["text/layers/0/gdn/output"].inputs == ("text/layers/0/gdn/gated_output",)
    assert model.token_count == 14 and model.special_token_ids == (10, 11, 12)


@pytest.mark.parametrize(
    ("drop", "extra", "message"),
    [
        (("blk.1.ple_key.weight",), (), "layer 1 is missing"),
        (("output_hc_up.weight",), (), "output_hc_up.weight' is missing"),
        (("per_layer_token_embd.weight",), (), "per_layer_token_embd.weight' is missing"),
        ((), (("blk.0.attn_q.weight", 8, (64, 128)),), "unexpected GGUF tensor"),
        ((), (("blk.2.ple_key.weight", 30, (64, 128)),), "unexpected GGUF tensor"),
        ((), (("rope_freqs.weight", 0, (4,)),), "unknown GGUF tensor"),
        (("blk.0.ssm_out.weight",), (("blk.0.ssm_out.weight", 8, (32, 64)),), "ssm_out.weight: shape"),
        (("blk.1.ple_key.weight",), (("blk.1.ple_key.weight", 30, (64, 128)),), "ple_key.weight: shape"),
        (
            ("blk.3.indexer.k_proj.weight",),
            (("blk.3.indexer.k_proj.weight", 30, (64, 32)),),
            "k_proj.weight: shape",
        ),
        (
            ("per_layer_token_embd.weight",),
            (("per_layer_token_embd.weight", 20, (32, 500)),),
            "per_layer_token_embd.weight: shape",
        ),
        (("blk.1.hc_ffn_norm.weight",), (("blk.1.hc_ffn_norm.weight", 0, (fixture.H,)),), "hc_ffn_norm.weight: shape"),
        (("blk.2.ffn_up_exps.weight",), (("blk.2.ffn_up_exps.weight", 8, (fixture.H, fixture.F + 8, fixture.E)),), "ffn_up_exps.weight: shape"),
        (("blk.3.attn_k.weight",), (("blk.3.attn_k.weight", 8, (fixture.H, 64)),), "attn_k.weight: shape"),
        (("blk.3.indexer.q_proj.weight",), (("blk.3.indexer.q_proj.weight", 30, (fixture.H, 48)),), "indexer.q_proj.weight: shape"),
        (("blk.3.indexer.q_norm.weight",), (("blk.3.indexer.q_norm.weight", 0, (32,)),), "indexer.q_norm.weight: shape"),
        (("blk.3.indexer.k_norm.weight",), (("blk.3.indexer.k_norm.weight", 0, (8,)),), "indexer.k_norm.weight: shape"),
    ],
)
def test_name_map_rejects_missing_misplaced_and_unknown_tensors(tmp_path, drop, extra, message):
    path = fixture.write(tmp_path / "bad.gguf", drop=drop, extra=extra)
    with GgufModel(path) as gguf, pytest.raises(GgufError, match=message):
        qwen4_exp.build_model(gguf)


@pytest.mark.parametrize("kind", [fixture.F16, fixture.BF16])
def test_narrowed_tensors_must_be_f32(tmp_path, kind):
    name = "blk.3.attn_q_norm.weight"
    with GgufModel(fixture.write(tmp_path / "ok.gguf")) as gguf:
        ne = gguf.tensor(name).ne
    path = fixture.write(tmp_path / "bad.gguf", drop=(name,), extra=((name, kind, ne),))
    with GgufModel(path) as gguf, pytest.raises(GgufError, match="a narrowed tensor must be F32"):
        qwen4_exp.build_model(gguf)


def test_narrowing_is_exact_or_refused():
    gamma = torch.tensor([0.5, -0.25, 0.0078125, -0.4375], dtype=torch.bfloat16).float()
    stored = (torch.tensor(1.0) + gamma).float()
    assert torch.equal(qwen4_exp.narrow_exactly("n", stored, "gamma").float(), gamma)
    assert torch.equal(qwen4_exp.narrow_exactly("n", gamma, "words").float(), gamma)
    # fl32(1.1) - 1 needs 21 significant bits: no BF16 gamma reproduces it.
    with pytest.raises(GgufError, match="no exact BF16 gamma"):
        qwen4_exp.narrow_exactly("n", torch.tensor([1.1]), "gamma")
    with pytest.raises(GgufError, match="no exact BF16 words"):
        qwen4_exp.narrow_exactly("n", torch.tensor([0.1]), "words")


@pytest.mark.parametrize(
    ("suffix", "kind", "ne", "message"),
    [
        ("ffn_up_exps.weight", fixture.IQ2_XXS, (fixture.H, fixture.F, fixture.E),
         "gate experts are ggml_iq2_s but up experts ggml_iq2_xxs"),
        ("ffn_down_exps.weight", fixture.Q8_0, (fixture.F, fixture.H, fixture.E),
         "no expert record format holds ggml_iq2_s gate/up with ggml_q8_0 down"),
    ],
)
def test_expert_types_must_form_a_record_format(tmp_path, suffix, kind, ne, message):
    name = "blk.0." + suffix
    path = fixture.write(tmp_path / "t.gguf", drop=(name,), extra=((name, kind, ne),))
    with GgufModel(path) as gguf, pytest.raises(GgufError, match=message):
        qwen4_exp.build_model(gguf)


def _record_gguf(tmp_path):
    return fixture.write(tmp_path / "records.gguf")


def _convert(gguf, out, subset=None, volume=True):
    model = qwen4_exp.build_model(gguf, subset=subset)
    qwen4_exp.bind_ngram_volume(model, os.urandom(16))
    recipe = Recipe(model)
    qwen4_exp_gguf(model, recipe, {"base": gguf})
    report = convert(model, recipe, out, device="cpu")
    if volume:
        qwen4_exp.write_ngram_volume(gguf, model, str(out) + ".ngram")
    return report


def test_conversion_stores_gguf_bytes_exactly(tmp_path):
    path = _record_gguf(tmp_path)
    out = tmp_path / "tiny.ninfer"
    with GgufModel(path) as gguf:
        report = _convert(gguf, out)
        summary = verify(out, gguf, volume=str(out) + ".ngram")
    # Narrowed: ssm_norm and ssm_conv1d of three GDN layers, four q/k norms of the QSA layer.
    assert summary["records"] == 4 and summary["widened"] == 1 and summary["narrowed"] == 10
    hc = [m for m in report["methods"] if "text/layers/0/attn_hc/down" in m["parameters"]]
    assert [tuple(m["parameters"]) for m in hc] == [
        ("text/layers/0/attn_hc/down", "text/layers/0/attn_hc/inject")
    ]
    assert tuple(hc[0]["shape"]) == (fixture.LOW + fixture.HC, fixture.HC * fixture.H)
    assert summary["volume_rows"] == fixture.PLE_ROWS
    assert summary["objects"] == len(report["methods"])
    banks = {
        item["parameters"][0]: (item["format"], item["layout"], tuple(item["shape"]))
        for item in report["methods"]
        if item["parameters"][0].endswith("/moe/experts")
    }
    shape = (fixture.E, fixture.H, fixture.F)
    assert banks == {
        "text/layers/0/moe/experts": ("ggml_rec_iq2_s_q2_0", "ggml_expert_record_v1", shape),
        "text/layers/1/moe/experts": ("ggml_rec_iq2_xxs_q2_0", "ggml_expert_record_v1", shape),
        "text/layers/2/moe/experts": ("ggml_rec_iq1_m_q2_0", "ggml_expert_record_v1", shape),
        "text/layers/3/moe/experts": ("ggml_rec_iq2_s_q2_0", "ggml_expert_record_v1", shape),
    }
    formats = {item["format"] for item in report["methods"]}
    assert {"ggml_q8_0", "ggml_iq4_xs", "ggml_q6_k", "ggml_q2_0", "bf16", "fp32"} <= formats


# The GSQ-RCO IQ3_XXS and IQ3_S packs choose a (gate/up, down) pair per layer, downs Q2_0 or IQ4_NL
# mixed across layers (iq3-pack inventory): three four-layer GGUFs give every one of their pairs,
# each converted to its record format with the GGUF's bytes unchanged.
_IQ3_PACK_LAYERS = (
    ((fixture.IQ3_XXS, fixture.IQ4_NL), (fixture.IQ3_S, fixture.Q2_0),
     (fixture.IQ2_XS, fixture.IQ4_NL), (fixture.IQ4_XS, fixture.IQ4_NL)),
    ((fixture.IQ2_XS, fixture.Q2_0), (fixture.IQ2_XXS, fixture.IQ4_NL),
     (fixture.IQ2_S, fixture.IQ4_NL), (fixture.IQ3_XXS, fixture.Q2_0)),
    ((fixture.IQ3_S, fixture.IQ4_NL), (fixture.IQ2_S, fixture.Q2_0),
     (fixture.IQ3_S, fixture.IQ4_NL), (fixture.IQ2_XXS, fixture.Q2_0)),
)
_TYPE_NAMES = {
    fixture.IQ2_XXS: "iq2_xxs", fixture.IQ2_XS: "iq2_xs", fixture.IQ2_S: "iq2_s",
    fixture.IQ3_XXS: "iq3_xxs", fixture.IQ3_S: "iq3_s", fixture.IQ4_XS: "iq4_xs",
    fixture.IQ4_NL: "iq4_nl", fixture.Q2_0: "q2_0",
    fixture.Q4_K: "q4_k", fixture.Q5_K: "q5_k", fixture.Q6_K: "q6_k",
}


@pytest.mark.parametrize("experts", _IQ3_PACK_LAYERS)
def test_iq3_pack_records_with_mixed_downs(tmp_path, experts):
    path = fixture.write(tmp_path / "iq3.gguf", experts=experts)
    out = tmp_path / "iq3.ninfer"
    with GgufModel(path) as gguf:
        report = _convert(gguf, out)
        summary = verify(out, gguf, volume=str(out) + ".ngram")
    assert summary["records"] == 4
    banks = {
        item["parameters"][0]: (item["format"], item["layout"], tuple(item["shape"]))
        for item in report["methods"]
        if item["parameters"][0].endswith("/moe/experts")
    }
    shape = (fixture.E, fixture.H, fixture.F)
    assert banks == {
        f"text/layers/{layer}/moe/experts": (
            f"ggml_rec_{_TYPE_NAMES[gate_up]}_{_TYPE_NAMES[down]}", "ggml_expert_record_v1", shape
        )
        for layer, (gate_up, down) in enumerate(experts)
    }


# Unsloth's Qwen4-35B-A3B mixes beyond UD-Q4_K_XL pick a (gate/up, down) pair per layer, read from the published
# GGUF headers: UD-IQ2_S and UD-IQ2_M (IQ2_S+IQ3_XXS, IQ2_S+IQ3_S, IQ3_XXS+IQ3_S), UD-Q2_K_XL (IQ3_XXS+IQ3_S,
# IQ3_XXS+IQ4_XS), UD-IQ3_XXS and UD-IQ3_S (IQ3_XXS+IQ3_S, IQ3_S+IQ4_XS, IQ4_XS+Q4_K), UD-Q3_K_XL (IQ3_S+Q4_K,
# IQ4_XS+Q4_K), UD-IQ4_XS and UD-IQ4_NL (IQ4_XS+Q4_K), UD-Q4_K_S, UD-Q4_K_M and UD-Q5_K_S (IQ4_XS+Q5_K), UD-Q5_K_XL and
# UD-Q6_K (Q6_K+Q6_K); the NextN drafter block of the IQ2 to Q3 mixes is Q4_K throughout, and of the Q5 and Q6_K_XL
# mixes Q6_K throughout. Their downs are 256-value blocks, so the tiny model's intermediate size is one block (256).
_UNSLOTH_LAYERS = (
    ((fixture.IQ2_S, fixture.IQ3_XXS), (fixture.IQ2_S, fixture.IQ3_S),
     (fixture.IQ3_XXS, fixture.IQ3_S), (fixture.IQ3_XXS, fixture.IQ4_XS)),
    ((fixture.IQ3_S, fixture.IQ4_XS), (fixture.IQ3_S, fixture.Q4_K),
     (fixture.IQ4_XS, fixture.Q4_K), (fixture.Q4_K, fixture.Q4_K)),
    ((fixture.IQ4_XS, fixture.Q5_K), (fixture.Q6_K, fixture.Q6_K),
     (fixture.Q4_K, fixture.Q5_K), (fixture.Q5_K, fixture.Q6_K)),
)


@pytest.mark.parametrize("experts", _UNSLOTH_LAYERS)
def test_unsloth_mix_records_with_block_downs(tmp_path, monkeypatch, experts):
    monkeypatch.setattr(fixture, "F", 256)
    test_iq3_pack_records_with_mixed_downs(tmp_path, experts)


def test_unregistered_record_pair_is_refused(tmp_path):
    # IQ4_XS gate/up appears only with IQ4_NL down in the packs: no record holds it with Q2_0.
    experts = ((fixture.IQ4_XS, fixture.Q2_0),) + fixture.EXPERT_TYPES[1:]
    path = fixture.write(tmp_path / "t.gguf", experts=experts)
    message = "layer 0: no expert record format holds ggml_iq4_xs gate/up with ggml_q2_0 down"
    with GgufModel(path) as gguf, pytest.raises(GgufError, match=message):
        qwen4_exp.build_model(gguf)


def test_iq3_pack_dense_formats_are_copied(tmp_path):
    # The GSQ-RCO IQ3 packs' dense K-quants, Q5_K output head and IQ3_S token embedding: each is
    # imported as its own GGML block format, byte for byte (verify).
    retyped = {
        "token_embd.weight": (fixture.IQ3_S, (fixture.H, 16), "text/token_embedding", "ggml_iq3_s"),
        "output.weight": (fixture.Q5_K, (fixture.H, 16), "text/output_head", "ggml_q5_k"),
        "blk.0.attn_qkv.weight": (fixture.Q4_K, (fixture.H, 128), "text/layers/0/gdn/qkv", "ggml_q4_k"),
        "blk.1.ffn_gate_shexp.weight": (
            fixture.Q5_K, (fixture.H, fixture.F), "text/layers/1/moe/shared/gate", "ggml_q5_k"
        ),
        "blk.3.attn_q.weight": (
            fixture.Q4_K, (fixture.H, 128), "text/layers/3/attention/query_gate", "ggml_q4_k"
        ),
    }
    extra = tuple((name, kind, ne) for name, (kind, ne, _, _) in retyped.items())
    path = fixture.write(tmp_path / "dense.gguf", drop=tuple(retyped), extra=extra)
    out = tmp_path / "dense.ninfer"
    with GgufModel(path) as gguf:
        report = _convert(gguf, out)
        verify(out, gguf, volume=str(out) + ".ngram")
    formats = {item["parameters"][0]: item["format"] for item in report["methods"]}
    for _, _, parameter, name in retyped.values():
        assert formats[parameter] == name


# Unsloth's Dynamic GGUFs store tensors the model reads as BF16 as F32 (router, shared score, GDN a/b
# projections, hyper-connection inject) or Q8_0 (hyper-connection mixers, PLE projections), and keep
# a Q6_K token embedding and Q8_0 dense projections. The BF16 ones are stored as BF16, the F32 ones
# exactly, the Q8_0 ones rounded once; the rest are copied as their own block formats.
_BF16_RETYPED = {
    "output_hc_down.weight": (fixture.Q8_0, (fixture.HC * fixture.H, fixture.LOW)),
    "blk.0.hc_attn_down.weight": (fixture.Q8_0, (fixture.HC * fixture.H, fixture.LOW)),
    "blk.0.hc_attn_inject.weight": (fixture.F32, (fixture.HC * fixture.H, fixture.HC)),
    "blk.1.ple_key.weight": (fixture.Q8_0, (fixture.PLE_DIM * fixture.PLE_HEADS, fixture.HC * fixture.H)),
    "blk.1.ple_value.weight": (fixture.Q8_0, (fixture.PLE_DIM * fixture.PLE_HEADS, fixture.H)),
    "blk.0.ssm_alpha.weight": (fixture.F32, (fixture.H, 4)),
    "blk.0.ssm_beta.weight": (fixture.F32, (fixture.H, 4)),
    "blk.2.ffn_gate_inp.weight": (fixture.F32, (fixture.H, fixture.E)),
    "blk.2.ffn_gate_inp_shexp.weight": (fixture.F32, (fixture.H,)),
}


def test_unsloth_style_tensors_are_stored_as_bf16(tmp_path):
    retyped = {
        **_BF16_RETYPED,
        "token_embd.weight": (fixture.Q6_K, (fixture.H, 16)),
        "blk.0.attn_qkv.weight": (fixture.Q6_K, (fixture.H, 128)),
    }
    extra = tuple((name, kind, ne) for name, (kind, ne) in retyped.items())
    path = fixture.write(tmp_path / "unsloth.gguf", drop=tuple(retyped), extra=extra)
    out = tmp_path / "unsloth.ninfer"
    with GgufModel(path) as gguf:
        report = _convert(gguf, out)
        summary = verify(out, gguf, volume=str(out) + ".ngram")
    # hc_attn_down + inject are one packed object, so layer 0's two mixers count as one Q8_0 object
    # each: the packed pair, output_hc_down, the PLE key/value pair, and the F32-only objects.
    assert summary["bf16_from_q8_0"] == 3 and summary["bf16_from_f32"] == 3
    formats = {item["parameters"][0]: item["format"] for item in report["methods"]}
    for parameter in (
        "text/final_mixer/down", "text/layers/0/attn_hc/down", "text/layers/1/ple/key",
        "text/layers/0/gdn/a_projection", "text/layers/2/moe/router", "text/layers/2/moe/shared_score",
    ):
        assert formats[parameter] == "bf16", parameter
    assert formats["text/token_embedding"] == "ggml_q6_k"
    assert formats["text/layers/0/gdn/qkv"] == "ggml_q6_k"


def test_f32_tensors_read_as_bf16_must_be_bf16_words(tmp_path):
    name = "blk.2.ffn_gate_inp.weight"
    tensors = [
        (n, kind, ne, np.full(fixture.H * fixture.E, 0.1, "<f4").tobytes() if n == name else data)
        for n, kind, ne, data in fixture.tensors(drop=(name,), extra=((name, fixture.F32, (fixture.H, fixture.E)),))
    ]
    path = write_gguf(tmp_path / "inexact.gguf", fixture.metadata(), tensors)
    with GgufModel(path) as gguf, pytest.raises(GgufError, match=r"blk\.2\.ffn_gate_inp\.weight: .* are not BF16 words"):
        qwen4_exp.build_model(gguf)


def test_bf16_rounding_is_to_nearest_even():
    wide = torch.tensor([1.0, 1.0 + 2.0**-8, 1.0 + 3 * 2.0**-8, 0.1])
    narrow, rounded = qwen4_exp.bf16_for_model("n", wide, exact_only=False)
    # 1 + 2^-8 is a tie between 1 and 1 + 2^-7 (to even: 1); 1 + 3 * 2^-8 ties up to 1 + 2^-6.
    assert narrow.float().tolist()[:3] == [1.0, 1.0, 1.0 + 2.0**-6]
    assert rounded == 3
    with pytest.raises(GgufError, match="are not BF16 words"):
        qwen4_exp.bf16_for_model("n", wide, exact_only=True)


def test_mtp_drafter_is_stored_exactly(tmp_path):
    from tools.artifact.reader import Artifact

    path = _record_gguf(tmp_path)
    mtp_path = fixture.write_mtp(tmp_path / "mtp.gguf")
    out = tmp_path / "mtp.ninfer"
    with GgufModel(path) as gguf, GgufModel(mtp_path) as mtp:
        model = qwen4_exp.build_model(gguf, mtp=mtp)
        qwen4_exp.bind_ngram_volume(model, os.urandom(16))
        recipe = Recipe(model)
        qwen4_exp_gguf(model, recipe, {"base": gguf})
        report = convert(model, recipe, out, device="cpu")
        summary = verify(out, gguf, mtp=mtp)
    # One record bank, every other MTP parameter in its own object except the two packed mixers.
    assert summary["mtp_records"] == 1
    mtp_parameters = [name for name in model.parameters if name.startswith("mtp/")]
    assert summary["mtp_identical"] == len(mtp_parameters) - 1 - len(qwen4_exp.MTP_PACKED)
    banks = [m for m in report["methods"] if list(m["parameters"]) == [qwen4_exp.MTP_EXPERTS]]
    assert [(m["format"], m["layout"], tuple(m["shape"])) for m in banks] == [
        ("ggml_rec_q2_0_q2_0", "ggml_expert_record_v1", (fixture.E, fixture.H, fixture.F))
    ]
    with Artifact(out) as artifact:
        assert artifact.directory.components["mtp"] == {
            "config": {"architectures": ["Qwen4ExpMTP"]}, "target": "text"
        }
        # The drafter reuses the text head, so the head has an explicit use for each hidden state.
        uses = {(u["parameter"], u["input"]) for u in artifact.directory.uses}
        assert ("text/output_head", "text/final_hidden") in uses
        assert ("text/output_head", "mtp/final_hidden") in uses


def test_mtp_gguf_is_checked(tmp_path):
    path = _record_gguf(tmp_path)
    with GgufModel(path) as gguf:
        with GgufModel(fixture.write_mtp(tmp_path / "a.gguf", architecture="qwen35")) as mtp:
            with pytest.raises(GgufError, match="general.architecture"):
                qwen4_exp.build_model(gguf, mtp=mtp)
        dropped = "mtp.layers.0.self_attn.k_norm.weight"
        with GgufModel(fixture.write_mtp(tmp_path / "b.gguf", drop=(dropped,))) as mtp:
            with pytest.raises(GgufError, match="missing"):
                qwen4_exp.build_model(gguf, mtp=mtp)


def test_vision_tower_is_stored_exactly(tmp_path):
    from tools.artifact.reader import Artifact

    path = _record_gguf(tmp_path)
    mmproj_path = fixture.write_mmproj(tmp_path / "mmproj.gguf")
    out = tmp_path / "vision.ninfer"
    with GgufModel(path) as gguf, GgufModel(mmproj_path) as mmproj:
        model = qwen4_exp.build_model(gguf, vision=mmproj)
        # The patch convolution's two frames, stacked back per output and colour channel.
        frames = [
            torch.from_numpy(
                np.frombuffer(mmproj.read_range(mmproj.tensor(name), 0, mmproj.tensor(name).bytes), "<f4").copy()
            ).reshape(fixture.VH, 3, 16, 16)
            for name in ("v.patch_embd.weight", "v.patch_embd.weight.1")
        ]
        patch = model.parameters["vision/patch_embedding"].source.values().reshape(fixture.VH, -1)
        assert torch.equal(patch.float(), torch.stack(frames, dim=2).reshape(fixture.VH, -1))
        qwen4_exp.bind_ngram_volume(model, os.urandom(16))
        recipe = Recipe(model)
        qwen4_exp_gguf(model, recipe, {"base": gguf})
        report = convert(model, recipe, out, device="cpu")
        summary = verify(out, gguf, vision=mmproj)
    # Every vision parameter in its own BF16 object, except each layer's packed Q/K/V and biases.
    vision = [name for name in model.parameters if name.startswith("vision/")]
    assert len(vision) == 9 + 16 * fixture.VDEPTH
    assert summary["vision_identical"] == len(vision) - 4 * fixture.VDEPTH
    qkv = [m for m in report["methods"] if "vision/layers/1/attention/key" in m["parameters"]]
    assert [tuple(m["parameters"]) for m in qkv] == [tuple(
        f"vision/layers/1/attention/{role}" for role in ("query", "key", "value"))]
    assert {m["format"] for m in report["methods"] if m["parameters"][0].startswith("vision/")} == {"bf16"}
    with Artifact(out) as artifact:
        component = artifact.directory.components["vision"]
    assert component["config"] == {
        "model_type": "qwen3_5_vision", "depth": fixture.VDEPTH, "hidden_size": fixture.VH,
        "intermediate_size": fixture.VI, "num_heads": 2, "patch_size": 16, "temporal_patch_size": 2,
        "spatial_merge_size": 2, "num_position_embeddings": fixture.VPOS,
    }
    assert component["target"] == "text"
    assert set(component["resources"]) == {"preprocessor_config.json", "video_preprocessor_config.json"}
    # The check reads every vision byte: one changed bit of the patch convolution's second half
    # (frame 1 of the last output channel) fails it.
    (object_id,) = [m["object"] for m in report["methods"] if m["parameters"] == ("vision/patch_embedding",)]
    with Artifact(out) as artifact:
        obj = artifact.by_id[object_id]
        at = artifact.payload_offset + obj.offset + obj.bytes - 3
    data = bytearray(out.read_bytes())
    data[at] ^= 0x01
    out.write_bytes(data)
    with GgufModel(path) as gguf, GgufModel(mmproj_path) as mmproj, pytest.raises(AssertionError):
        verify(out, gguf, vision=mmproj)



def test_mmproj_added_to_a_converted_artifact(tmp_path):
    """tools.convert.add_mmproj: the vision tower grafted onto a text-only artifact passes the same
    exactness check as a --mmproj conversion, and every base object is copied unchanged."""
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ArtifactError
    from tools.convert.add_mmproj import add_mmproj

    path = _record_gguf(tmp_path)
    mmproj_path = fixture.write_mmproj(tmp_path / "mmproj.gguf")
    base, out = tmp_path / "text.ninfer", tmp_path / "grafted.ninfer"
    with GgufModel(path) as gguf:
        model = qwen4_exp.build_model(gguf)
        qwen4_exp.bind_ngram_volume(model, os.urandom(16))
        recipe = Recipe(model)
        qwen4_exp_gguf(model, recipe, {"base": gguf})
        convert(model, recipe, base, device="cpu")
    add_mmproj(base, mmproj_path, out, progress=lambda _: None)
    with GgufModel(path) as gguf, GgufModel(mmproj_path) as mmproj:
        summary = verify(out, gguf, vision=mmproj)
    vision = 9 + 16 * fixture.VDEPTH
    assert summary["vision_identical"] == vision - 4 * fixture.VDEPTH
    with Artifact(base) as a, Artifact(out) as b:
        assert b.directory.components["text"] == a.directory.components["text"]
        assert b.directory.components["vision"]["target"] == "text"
        for name, binding in a.directory.bindings.items():
            assert b.directory.bindings[name] == binding
        for obj in a.directory.objects:
            assert b"".join(b.iter_object(obj.id)) == b"".join(a.iter_object(obj.id))
        grafted = [
            part["object"]
            for name, binding in b.directory.bindings.items() if name.startswith("vision/")
            for part in (binding.get("parts") or [binding])
        ]
        assert grafted and all(object_id.startswith("vision/") for object_id in grafted)
    with pytest.raises(ArtifactError, match="already has a vision component"):
        add_mmproj(out, mmproj_path, tmp_path / "twice.ninfer", progress=lambda _: None)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"metadata_changes": {"clip.projector_type": (8, "qwen25vl_merger")}}, "projector_type"),
        ({"metadata_changes": {"clip.vision.is_deepstack_layers": (9, (7, [True, False]))}},
         "is_deepstack_layers"),
        ({"metadata_changes": {"clip.vision.projection_dim": (4, 64)}}, "projection_dim"),
        ({"metadata_changes": {"clip.vision.image_std": (9, (6, [0.25, 0.25, 0.25]))}}, "image_std"),
        ({"metadata_changes": {"clip.vision.patch_size": (4, 14)}}, "patch_size"),
        ({"drop": ("v.blk.1.ln2.bias",)}, "missing"),
        ({"drop": ("v.patch_embd.weight.1",)}, "temporal_patch_size"),
        ({"unexact": ("v.blk.0.attn_qkv.bias",)}, "no exact BF16"),
    ],
)
def test_mmproj_is_checked(tmp_path, kwargs, message):
    path = _record_gguf(tmp_path)
    with GgufModel(path) as gguf, GgufModel(fixture.write_mmproj(tmp_path / "m.gguf", **kwargs)) as mmproj:
        with pytest.raises(GgufError, match=message):
            qwen4_exp.build_model(gguf, vision=mmproj)


def test_unit_offset_multiplier_is_the_fp32_sum():
    gamma = torch.tensor([0.5, -0.25, 3.0, 6.47e-6], dtype=torch.float32)
    gamma = (gamma.view(torch.int32) & ~0xFFFF).view(torch.float32)
    stored = qwen4_exp.unit_offset_exactly("norm", gamma)
    assert torch.equal(stored, (torch.ones(4) + gamma).to(torch.float32))
    with pytest.raises(GgufError, match="BF16 words"):
        qwen4_exp.unit_offset_exactly("norm", torch.tensor([1.0 + 2**-20]))


def test_conversion_requires_a_bound_volume(gguf_path, tmp_path):
    with GgufModel(gguf_path) as gguf:
        model = qwen4_exp.build_model(gguf)
        with pytest.raises(ValueError, match="bind the n-gram volume"):
            qwen4_exp_gguf(model, Recipe(model), {"base": gguf})


@pytest.mark.parametrize("target", ("record", "volume_row", "volume_tail"))
def test_verification_detects_a_changed_byte(tmp_path, target):
    from tools.artifact.reader import Artifact

    path = _record_gguf(tmp_path)
    out = tmp_path / "tiny.ninfer"
    with GgufModel(path) as gguf:
        report = _convert(gguf, out)
    if target == "record":
        (object_id,) = [
            m["object"] for m in report["methods"]
            if m["parameters"] == ("text/layers/2/moe/experts",)
        ]
        with Artifact(out) as artifact:
            obj = artifact.by_id[object_id]
            # A byte of expert 3's down rows: the end of the last record.
            changed, at = out, artifact.payload_offset + obj.offset + obj.bytes - 5
    else:
        changed = tmp_path / "tiny.ninfer.ngram"
        # Row 1 of block 0, or the zero tail of block 0.
        at = 4096 + (18 + 3 if target == "volume_row" else 4095)
    data = bytearray(changed.read_bytes())
    data[at] ^= 0x40
    changed.write_bytes(data)
    with GgufModel(path) as gguf, pytest.raises((AssertionError, ValueError)):
        verify(out, gguf, volume=str(out) + ".ngram")


def test_ggml_projections_permit_a8_and_bf16_projections_stay_a16(tmp_path):
    from tools.artifact.reader import Artifact

    path = _record_gguf(tmp_path)
    with GgufModel(path) as gguf:
        _convert(gguf, tmp_path / "tiny.ninfer", volume=False)
    with Artifact(tmp_path / "tiny.ninfer") as artifact:
        policies = {(u["parameter"], u["input"]): u["activation_policy"] for u in artifact.directory.uses}
    assert policies[("text/layers/0/gdn/qkv", "text/layers/0/mixer_input")] == "AllowA8"
    assert policies[("text/layers/0/moe/experts", "text/layers/0/ffn_input")] == "AllowA8"
    assert policies[("text/layers/0/moe/router", "text/layers/0/ffn_input")] == "A16Only"
    assert policies[("text/output_head", "text/final_hidden")] == "AllowA8"


def test_subset_keeps_chosen_tensors_and_first_ple_rows(tmp_path):
    subset = qwen4_exp.Subset(
        tensors=frozenset({"token_embd.weight", "blk.3.attn_q.weight"}),
        direct_layers=frozenset({1}),
        expert_layers=frozenset({2}),
        ple_rows=227,  # exactly one volume block
    )
    path = _record_gguf(tmp_path)
    out = tmp_path / "subset.ninfer"
    with GgufModel(path) as gguf:
        model = qwen4_exp.build_model(gguf, subset=subset)
        assert model.config["ngram_table"]["rows"] == 227
        assert model.config["ngram_table"]["blocks"] == 1
        assert "text/layers/3/attention/query_gate" in model.parameters
        assert "text/layers/1/ple/key" in model.parameters
        assert "text/layers/0/gdn/qkv" not in model.parameters
        assert "text/layers/1/gdn/qkv" not in model.parameters  # block format, not selected
        assert [n for n in model.parameters if "/experts" in n] == ["text/layers/2/moe/experts"]
        _convert(gguf, out, subset)
        summary = verify(out, gguf, subset, volume=str(out) + ".ngram")
    assert summary["records"] == 1 and summary["volume_rows"] == 227


def test_volume_reuse_accepts_the_same_table_and_refuses_another(tmp_path):
    path = _record_gguf(tmp_path)
    first = tmp_path / "a.ninfer"
    with GgufModel(path) as gguf:
        _convert(gguf, first)
        model = qwen4_exp.build_model(gguf)
        volume = tmp_path / "a.ninfer.ngram"
        stored = ngram_volume.read_header(volume).volume_id
        assert qwen4_exp.read_ngram_volume_id(gguf, model, volume) == stored

        # Same geometry, one sampled row changed: a volume of another table.
        other = tmp_path / "other.ngram"
        shutil.copy(volume, other)
        data = bytearray(other.read_bytes())
        g = ngram_volume.read_header(other).geometry
        data[g.row_offset(ngram_volume.reuse_samples(g.rows)[7])] ^= 1
        other.write_bytes(data)
        with pytest.raises(ValueError, match="differs from this table"):
            qwen4_exp.read_ngram_volume_id(gguf, model, other)

        # A subset's volume has another geometry.
        subset = qwen4_exp.Subset(frozenset(), frozenset(), frozenset(), 100)
        _convert(gguf, tmp_path / "s.ninfer", subset)
        with pytest.raises(ValueError, match="not an n-gram volume of this table"):
            qwen4_exp.read_ngram_volume_id(gguf, model, tmp_path / "s.ninfer.ngram")


def test_cli_writes_then_reuses_a_volume(tmp_path):
    from tools.artifact.reader import Artifact

    path = _record_gguf(tmp_path)
    subset = ["--subset", "dev"]
    dev = qwen4_exp.Subset(frozenset({"blk.0.attn_qkv.weight"}), frozenset(), frozenset({0}), 10)
    out, again = tmp_path / "cli.ninfer", tmp_path / "again.ninfer"
    base = ["--model", str(path), "--recipe", "qwen4_exp_gguf", "--device", "cpu"]
    original = qwen4_exp.SUBSETS["dev"]
    qwen4_exp.SUBSETS["dev"] = dev
    try:
        main([*base, *subset, "--out", str(out)])
        volume = tmp_path / "cli.ninfer.ngram"
        report = json.loads((tmp_path / "cli.ninfer.conversion.json").read_text())
        assert report["provenance"]["subset"] == "dev"
        assert report["provenance"]["sources"]["base"]["paths"] == [str(path)]
        with GgufModel(path) as gguf:
            verify(out, gguf, dev, volume=volume)
        main([*base, *subset, "--ngram-reuse", str(volume), "--out", str(again)])
        assert not (tmp_path / "again.ninfer.ngram").exists()
        ids = []
        for artifact_path in (out, again):
            with Artifact(artifact_path) as artifact:
                ids.append(artifact.directory.components["text"]["config"]["ngram_table"]["volume_id"])
        assert ids[0] == ids[1] == ngram_volume.read_header(volume).volume_id.hex()
        with pytest.raises(FileExistsError, match="already exists"):
            main([*base, *subset, "--ngram-out", str(volume), "--out", str(tmp_path / "x.ninfer")])
        with pytest.raises(ValueError, match="exclusive"):
            main([*base, *subset, "--ngram-out", str(tmp_path / "v"), "--ngram-reuse", str(volume),
                  "--out", str(tmp_path / "y.ninfer")])
    finally:
        qwen4_exp.SUBSETS["dev"] = original
    with pytest.raises(ValueError, match="only the text component"):
        main([*base, "--components", "text,vision", "--out", str(tmp_path / "z.ninfer")])


def test_cli_rolls_back_the_artifact_when_the_volume_fails(tmp_path, monkeypatch):
    path = _record_gguf(tmp_path)
    dev = qwen4_exp.Subset(frozenset({"blk.0.attn_qkv.weight"}), frozenset(), frozenset({0}), 10)
    monkeypatch.setitem(qwen4_exp.SUBSETS, "dev", dev)
    out = tmp_path / "cli.ninfer"
    args = ["--model", str(path), "--recipe", "qwen4_exp_gguf", "--device", "cpu",
            "--subset", "dev", "--out", str(out)]
    rows = qwen4_exp.ngram_rows

    def failing_rows(gguf, count):
        yield from rows(gguf, count // 2)
        raise OSError("source read failed")

    monkeypatch.setattr(qwen4_exp, "ngram_rows", failing_rows)
    with pytest.raises(OSError, match="source read failed"):
        main(args)
    # Neither an artifact naming a missing volume, its report, nor a partial volume remains.
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(qwen4_exp, "ngram_rows", rows)
    main(args)  # the retry at the same --out is not blocked
    assert out.exists() and (tmp_path / "cli.ninfer.ngram").exists()


def test_synthesized_tokenizer_and_override_check(gguf_path, tmp_path):
    with GgufModel(gguf_path) as gguf:
        config = qwen4_exp.text_config(gguf.metadata)
        resources = qwen4_exp.tokenizer_resources(gguf.metadata, config)
        tokenizer = json.loads(resources["tokenizer.json"])
        assert tokenizer["model"]["vocab"] == {chr(ord("a") + i): i for i in range(10)}
        assert tokenizer["model"]["merges"] == ["a b", "ab c"]
        assert [(t["id"], t["special"]) for t in tokenizer["added_tokens"]] == [
            (10, True), (11, True), (12, True), (13, False)
        ]
        assert tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] == (
            qwen4_exp.QWEN35_SPLIT_PATTERN
        )
        settings = json.loads(resources["tokenizer_config.json"])
        assert (settings["eos_token"], settings["pad_token"]) == ("<|im_end|>", "<|endoftext|>")
        assert json.loads(resources["generation_config.json"])["eos_token_id"] == [12, 10]

        # A Hugging Face tokenizer may clear "special" on a <|...|> token llama.cpp made CONTROL.
        candidate = json.loads(resources["tokenizer.json"])
        candidate["added_tokens"][1]["special"] = False
        assert qwen4_exp.check_tokenizer(candidate, tokenizer) == [11]
        path = tmp_path / "tokenizer.json"
        path.write_text(json.dumps(candidate), encoding="utf-8")
        model = qwen4_exp.build_model(gguf, resource_overrides={"tokenizer.json": path})
        assert model.special_token_ids == (10, 12)
        for change, message in (
            (lambda t: t["added_tokens"][3].update(special=True), "special flag conflicts"),
            (lambda t: t["model"]["merges"].pop(), "model.merges"),
            (lambda t: t["added_tokens"][0].update(content="<|eot|>"), "added tokens differ"),
        ):
            bad = json.loads(resources["tokenizer.json"])
            change(bad)
            with pytest.raises(ValueError, match=message):
                qwen4_exp.check_tokenizer(bad, tokenizer)


def test_unsupported_tokenizer_is_rejected(tmp_path):
    path = fixture.write(tmp_path / "t.gguf", metadata_changes={"tokenizer.ggml.pre": (8, "llama3")})
    with GgufModel(path) as gguf, pytest.raises(GgufError, match="qwen35"):
        qwen4_exp.build_model(gguf)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"qwen4exp.ple.eos_token_id": (4, 14)}, "does not name a used token"),  # unused [PAD]
        ({"qwen4exp.ple.eos_token_id": (4, 99)}, "exceeds the vocabulary"),  # text_config
        ({"tokenizer.ggml.bos_token_id": (4, 15)}, "does not name a used token"),
    ],
)
def test_generated_stop_ids_must_name_used_tokens(tmp_path, changes, message):
    path = fixture.write(tmp_path / "t.gguf", metadata_changes=changes)
    with GgufModel(path) as gguf, pytest.raises(GgufError, match=message):
        qwen4_exp.build_model(gguf)


@pytest.mark.parametrize(
    "changes",
    [
        {"general.sampling.temp": (6, float("nan"))},
        {"general.sampling.top_p": (12, float("inf"))},
        {"general.sampling.temp": (12, 1e39)},  # finite, but not representable in FP32
    ],
)
def test_non_finite_sampling_values_are_rejected(tmp_path, changes):
    path = fixture.write(tmp_path / "s.gguf", metadata_changes=changes)
    with GgufModel(path) as gguf, pytest.raises(GgufError, match="finite|overflows FP32"):
        qwen4_exp.build_model(gguf)


# ---------------------------------------------------------------- dense and PLE-free instances
# The dense Qwen4 instances replace each block's routed experts with one SwiGLU (GGUF
# feed_forward_length, tensors ffn_{gate,up,down}); an instance may have no PLE layer (no ple.*
# metadata, no table, no n-gram volume).

DENSE_KEYS = (INFERNIX_TEXT_KEYS - {
    "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
    "norm_topk_prob",
}) | {"intermediate_size"}
PLE_KEYS = {
    "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram", "ngram_vocab_size_base",
    "make_ngram_vocab_size_divisible_by", "seed", "split_ngram_parts", "eos_token_id", "ngram_table",
}


@pytest.mark.parametrize("dense,ple", [(True, False), (True, True), (False, False)])
def test_dense_and_ple_free_configs(tmp_path, dense, ple):
    path = fixture.write(tmp_path / "v.gguf", dense=dense, ple=ple)
    with GgufModel(path) as gguf:
        model = qwen4_exp.build_model(gguf)
    keys = DENSE_KEYS if dense else INFERNIX_TEXT_KEYS
    assert set(model.config) == (keys if ple else keys - PLE_KEYS)
    assert qwen4_exp.ffn_kind(model.config) == ("dense" if dense else "moe")
    assert model.config["ple_layer_ids"] == ([2] if ple else [])
    if dense:
        assert model.config["intermediate_size"] == fixture.DENSE_F
        assert not any("/moe/" in name for name in model.parameters)
        assert {f"text/layers/0/ffn/{part}" for part in ("gate", "up", "down")} <= set(model.parameters)
        assert model.parameters["text/layers/0/ffn/down"].inputs == ("text/layers/0/ffn/product",)
    assert any(name.startswith("text/layers/1/ple/") for name in model.parameters) == ple


def test_dense_ple_free_conversion_stores_gguf_bytes_exactly(tmp_path):
    from tools.artifact.reader import Artifact

    path = fixture.write(tmp_path / "dense.gguf", dense=True, ple=False)
    mtp_path = fixture.write_mtp(tmp_path / "mtp.gguf", dense=True)
    out = tmp_path / "dense.ninfer"
    with GgufModel(path) as gguf, GgufModel(mtp_path) as mtp:
        model = qwen4_exp.build_model(gguf, mtp=mtp)
        recipe = Recipe(model)
        qwen4_exp_gguf(model, recipe, {"base": gguf})
        report = convert(model, recipe, out, device="cpu")
        summary = verify(out, gguf, mtp=mtp)
    assert "records" not in summary and "volume_rows" not in summary
    assert summary["objects"] == len(report["methods"])
    formats = {
        tuple(m["parameters"]): m["format"] for m in report["methods"] if "/ffn/" in m["parameters"][0]
    }
    assert formats[("text/layers/0/ffn/gate",)] == "ggml_iq3_s"
    assert formats[("text/layers/0/ffn/down",)] == "ggml_iq4_xs"
    assert formats[("mtp/layers/0/ffn/down",)] == "bf16"
    with Artifact(out) as artifact:
        policies = {(u["parameter"], u["input"]): u["activation_policy"] for u in artifact.directory.uses}
    assert policies[("text/layers/0/ffn/gate", "text/layers/0/ffn_input")] == "AllowA8"
    assert policies[("text/layers/0/ffn/down", "text/layers/0/ffn/product")] == "AllowA8"
    assert policies[("mtp/layers/0/ffn/down", "mtp/layers/0/ffn/product")] == "A16Only"
    assert not os.path.exists(str(out) + ".ngram")


@pytest.mark.parametrize(
    "changes,message",
    [
        # Both feed-forward kinds, or neither.
        ({"qwen4exp.feed_forward_length": (4, 512)}, "exactly one of expert_count"),
        ({"qwen4exp.expert_count": (None, None)}, "exactly one of expert_count"),
        # PLE metadata without a PLE layer.
        ({"qwen4exp.ple.layers": (None, None)}, "PLE metadata without a PLE layer"),
    ],
)
def test_feed_forward_kind_and_ple_metadata_are_checked(tmp_path, changes, message):
    path = fixture.write(tmp_path / "bad.gguf", metadata_changes=changes)
    with GgufModel(path) as gguf, pytest.raises(GgufError, match=message):
        qwen4_exp.text_config(gguf.metadata)


def test_dense_gguf_rejects_expert_tensors(tmp_path):
    extra = [("blk.0.ffn_gate_inp.weight", fixture.BF16, (fixture.H, fixture.E))]
    path = fixture.write(tmp_path / "bad.gguf", dense=True, extra=extra)
    with GgufModel(path) as gguf, pytest.raises(GgufError, match="unexpected GGUF tensor"):
        qwen4_exp.build_model(gguf)


def test_ple_free_model_takes_no_ngram_volume(tmp_path):
    path = fixture.write(tmp_path / "nople.gguf", ple=False)
    with pytest.raises(ValueError, match="no PLE layer"):
        main(["--model", str(path), "--recipe", "qwen4_exp_gguf", "--out", str(tmp_path / "x.ninfer"),
              "--ngram-out", str(tmp_path / "x.ngram"), "--device", "cpu"])


@pytest.mark.parametrize(
    "name, kind",
    [("blk.0.ffn_gate.weight", fixture.IQ2_XS), ("blk.0.ffn_down.weight", fixture.IQ3_XXS),
     ("token_embd.weight", fixture.IQ2_XS), ("output.weight", fixture.IQ3_S)],
)
def test_formats_without_an_engine_route_are_refused(tmp_path, name, kind):
    """A dense projection, head or embedding in a format the engine cannot run fails at conversion."""
    specs = {spec[0]: spec for spec in fixture.tensors(dense=True, ple=False)}
    _, _, ne, _ = specs[name]
    extra = [(name, kind, ne)]
    gguf = fixture.write(tmp_path / "bad.gguf", dense=True, ple=False, drop=(name,), extra=extra)
    with pytest.raises(GgufError, match=f"{name}: .* has no engine route"):
        qwen4_exp.build_model(GgufModel(gguf))


def test_merged_shared_input_tensors_split_back_exactly(tmp_path):
    """llama.cpp's merged [a; b] weights (Qwen4's GGUFs) convert to the same parameters as the separate tensors."""
    from tests.convert.gguf_writer import write_gguf

    merges = {
        "hc_attn_down_inject.weight": ("hc_attn_down.weight", "hc_attn_inject.weight"),
        "hc_ffn_down_inject.weight": ("hc_ffn_down.weight", "hc_ffn_inject.weight"),
        "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
        "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight"),
    }
    separate = fixture.tensors()
    by_name = {name: (kind, ne, data) for name, kind, ne, data in separate}
    merged, taken = [], set()
    for name, kind, ne, data in separate:
        suffix = name.removeprefix("blk.0.")
        pair = next((m for m, ab in merges.items() if suffix in ab), None) if name.startswith("blk.0.") else None
        if pair is None:
            merged.append((name, kind, ne, data))
            continue
        if pair in taken:
            continue
        taken.add(pair)
        a, b = (by_name["blk.0." + part] for part in merges[pair])
        assert a[0] == b[0] and a[1][0] == b[1][0]
        merged.append(("blk.0." + pair, a[0], (a[1][0], a[1][1] + b[1][1]), a[2] + b[2]))
    assert len(taken) == len(merges)
    plain = fixture.write(tmp_path / "plain.gguf")
    joined = write_gguf(tmp_path / "merged.gguf", fixture.metadata(), merged)
    with GgufModel(plain) as g1, GgufModel(joined) as g2:
        m1, m2 = qwen4_exp.build_model(g1), qwen4_exp.build_model(g2)
        assert set(m1.parameters) == set(m2.parameters)
        for name in ("gdn/qkv", "gdn/z", "gdn/a_projection", "gdn/b_projection", "attn_hc/down", "attn_hc/inject",
                     "mlp_hc/down", "mlp_hc/inject"):
            p1, p2 = m1.parameters[f"text/layers/0/{name}"], m2.parameters[f"text/layers/0/{name}"]
            assert p1.shape == p2.shape and p1.direct_format == p2.direct_format
            assert torch.equal(p1.source.values(), p2.source.values()), name


# synthetic0x's Heretic Q8_0 GGUF stores blk.1.ple_conv1d.weight as BF16 (#720). The engine binds the
# FP32-direct tensors as FP32 and refuses a BF16 object, so the converter widens them, exactly.
_FP32_DIRECT_AS_BF16 = {
    "blk.1.ple_conv1d.weight": (fixture.BF16, (4, fixture.HC * fixture.H)),
    "blk.1.ple_norm_conv.weight": (fixture.BF16, (fixture.HC * fixture.H,)),
}


def test_bf16_fp32_direct_tensors_are_widened(tmp_path):
    extra = tuple((name, kind, ne) for name, (kind, ne) in _FP32_DIRECT_AS_BF16.items())
    path = fixture.write(tmp_path / "bf16conv.gguf", drop=tuple(_FP32_DIRECT_AS_BF16), extra=extra)
    out = tmp_path / "bf16conv.ninfer"
    with GgufModel(path) as gguf:
        report = _convert(gguf, out)
        summary = verify(out, gguf, volume=str(out) + ".ngram")
    assert summary["widened_bf16"] == 2
    formats = {item["parameters"][0]: item["format"] for item in report["methods"]}
    assert formats["text/layers/1/ple/convolution"] == "fp32"
    assert formats["text/layers/1/ple/conv_norm"] == "fp32"
