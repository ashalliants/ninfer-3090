"""MiniCPM5 configuration and optional local checkpoint binding checks."""

import os
from pathlib import Path
import unittest

from tools.convert.minicpm5 import build_model, text_config
from tools.convert.sources.safetensors import SafetensorsSource


class MiniCPM5Test(unittest.TestCase):
    def test_config(self):
        source = dict(
            architectures=["MiniCPM5MoEForCausalLM"], model_type="minicpm5_moe",
            hidden_size=2048, vocab_size=130560, num_hidden_layers=28, max_position_embeddings=524288,
            num_attention_heads=32, num_key_value_heads=2, head_dim=128, intermediate_size=8192,
            moe_intermediate_size=512, n_routed_experts=160, num_experts_per_tok=16, n_shared_experts=1,
            first_k_dense_replace=1, routed_scaling_factor=3.66, rms_norm_eps=1e-6, rope_theta=5000000,
            use_gated_attention=True,
        )
        cfg = text_config(source)
        self.assertEqual(cfg["layer_types"], ["full_attention"] * 28)
        self.assertEqual(cfg["rope_parameters"]["mrope_section"], [64, 0, 0])
        for change in (dict(first_k_dense_replace=28), dict(num_experts_per_tok=161),
                       dict(use_gated_attention=False), dict(n_shared_experts=2),
                       dict(mlp_layer_types=["sparse"] * 28), dict(rope_scaling={"type": "linear"})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                text_config(source | change)

    @unittest.skipUnless(os.environ.get("NINFER_MINICPM5_SOURCE"), "local checkpoint required")
    def test_checkpoint(self):
        with SafetensorsSource(Path(os.environ["NINFER_MINICPM5_SOURCE"])) as source:
            model = build_model(source)
            params = model.parameters
            self.assertEqual(params["text/layers/0/attention/query"].shape, (4096, 2048))
            self.assertEqual(params["text/layers/1/moe/router_bias"].direct_format, "fp32")
            self.assertEqual(params["text/layers/27/moe/experts/159/down"].shape, (2048, 512))
            self.assertNotIn("text/layers/0/moe/router", params)
            self.assertNotIn("text/layers/1/moe/shared_score", params)
