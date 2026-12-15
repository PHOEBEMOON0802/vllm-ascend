# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for the Ascend port of vllm-project/vllm#71185."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from vllm_ascend.models.qwen3_dmtp import DMTPQwen3ForCausalLM, MTPT1Residual, _layer_config
from vllm_ascend.worker.v2.spec_decode.dmtp.native_mtp import NativeMTP
from vllm_ascend.worker.v2.spec_decode.dmtp.speculator import AscendDMTPSpeculator


class TestDMTP(unittest.TestCase):
    def test_packed_native_rows(self):
        # Partial verification, a one-token chunk and a complete decode in non-slot order.
        model = torch.nn.Linear(2, 2)
        model.config = SimpleNamespace(hidden_size=2)
        native = NativeMTP(model, {"native"}, 4, 12)
        ids = torch.tensor([11, 12, 13, 14, 21, 31, 32, 0], dtype=torch.int32)
        positions = torch.tensor([7, 8, 9, 10, 0, 12, 13, 0])
        hidden = torch.arange(16).reshape(8, 2).float()
        native.prepare(
            ids,
            positions,
            hidden,
            torch.tensor([0, 4, 5, 7, 8]),
            torch.tensor([2, 0, 1]),
            3,
            7,
            torch.tensor([2, 0, 2]),
            torch.tensor([2, 0, 0]),
            torch.tensor([[0], [33], [15]]),
            torch.tensor([22, 0, 0]),
        )
        self.assertEqual(native.input_ids[:7].tolist(), [12, 15, 14, 21, 22, 32, 33])
        self.assertEqual(native.last_indices[:3].tolist(), [1, 4, 6])
        torch.testing.assert_close(native.positions[:7], positions[:7] + 1)
        torch.testing.assert_close(native.hidden[:7], hidden[:7])

    def test_layer_window_does_not_leak(self):
        config = SimpleNamespace(
            layer_types=["full_attention"] * 3,
            dflash_config={"draft_layer_context_windows": [512, 1024, 4096]},
            max_position_embeddings=4096,
            num_hidden_layers=3,
        )
        for idx, window in enumerate((512, 1024)):
            layer = _layer_config(config, idx)
            self.assertFalse(layer.is_causal)
            self.assertEqual(layer.dflash_config["swa_window_size"], window)
        self.assertIs(_layer_config(config, 2), config)
        self.assertNotIn("use_swa", config.dflash_config)

    def test_residual_only_at_t1(self):
        hidden = torch.arange(16).float().reshape(2, 8) / 16
        ids = torch.arange(16)
        for activation in ("silu", "none"):
            with self.subTest(activation=activation):
                proj = MTPT1Residual(8, 4, 1e-6, torch.float32, activation)
                model = SimpleNamespace(
                    embed_input_ids=lambda ids: torch.zeros(len(ids), 8), mtp_prefix_conditioner=proj
                )
                draft = SimpleNamespace(model=model, config=SimpleNamespace(hidden_size=8, dflash_config={}))
                out = DMTPQwen3ForCausalLM.embed_dmtp_inputs(draft, ids, hidden)
                z = F.linear(F.rms_norm(hidden, (8,), eps=1e-6), proj.down.weight)
                expected = torch.zeros_like(out)
                expected[1::8] = F.linear(F.silu(z) if activation == "silu" else z, proj.up.weight)
                torch.testing.assert_close(out, expected)

    def test_padded_selector_walk(self):
        # Two requests in a three-block bucket. A wrong start slot or predecessor
        # produces a different path even if every unary top-1 stays the same.
        hidden = torch.arange(24).reshape(24, 1).float()

        def candidates(rows):
            self.assertEqual(rows.flatten().tolist(), list(range(2, 8)) + list(range(10, 16)))
            return torch.cat([rows, rows + 100], dim=1).long(), torch.zeros(12, 2)

        def score(ids, logits, suffix, predecessor):
            self.assertEqual(predecessor.tolist(), [71, 81])
            return torch.tensor([[0.0, 1.0], [1.0, 0.0]]).expand(2, 6, 2, 2)

        spec = SimpleNamespace(
            _t1=torch.tensor([71, 81, 0]),
            _run_model=lambda *args: hidden,
            hidden_size=1,
            top_k=2,
            draft_tokens=torch.full((3, 7), -1),
            to_head_dtype=lambda x: x,
            model=SimpleNamespace(compute_candidates=candidates, model=SimpleNamespace(candidate_selector=score)),
        )
        AscendDMTPSpeculator._generate_draft(spec, 2, 24, None, None, None)
        self.assertEqual(
            spec.draft_tokens.tolist(),
            [
                [71, 102, 3, 104, 5, 106, 7],
                [81, 110, 11, 112, 13, 114, 15],
                [-1] * 7,
            ],
        )
