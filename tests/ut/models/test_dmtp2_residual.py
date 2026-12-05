# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from vllm_ascend.models import qwen3_dmtp2
from vllm_ascend.models.dmtp2_residual import T1HiddenResidual, anchor_window_attention, target_mtp_weights
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm_ascend.models.qwen3_dmtp2 import DMTP2Qwen3ForCausalLM, T1ResidualDecoderLayer


def test_exported_t1_conditioner_bfloat16():
    torch.manual_seed(7)
    module = T1HiddenResidual(2048, 256, 1e-6, torch.bfloat16)
    e, h = torch.randn(2, 4, 2048, dtype=torch.bfloat16)
    normed = F.rms_norm(h.float(), (2048,), eps=1e-6).to(h.dtype)
    expected = e + F.linear(F.silu(F.linear(normed, module.down.weight)), module.up.weight)
    torch.testing.assert_close(module(e, h), expected, atol=0, rtol=0)


@pytest.mark.parametrize("window,anchors", [(3, [0, 3, 5]), (2048, [15, 2048, 2059])])
def test_anchor_attention_against_dense_mask(window, anchors):
    torch.manual_seed(11)
    slots, kv_heads, groups, dim, page_size = 8, 2, 4, 8, 16
    seq_len = max(anchors) + slots
    n_pages = (seq_len + page_size - 1) // page_size
    batch = len(anchors)
    page_ids = 1 + torch.randperm(n_pages * batch).reshape(batch, n_pages)
    k_pages, v_pages = torch.randn(2, n_pages * batch + 1, page_size, kv_heads, dim)
    q = torch.randn(batch, slots, kv_heads * groups, dim)
    k, v = torch.randn(2, batch, slots, kv_heads, dim)
    actual = anchor_window_attention(q, k, v, torch.tensor(anchors), k_pages, v_pages, page_ids, window)
    for i, anchor in enumerate(anchors):
        context = slice(max(0, anchor - window), anchor)
        keys = torch.cat([k_pages[page_ids[i]].flatten(0, 1)[context], k[i]]).repeat_interleave(groups, dim=1)
        values = torch.cat([v_pages[page_ids[i]].flatten(0, 1)[context], v[i]]).repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->qhk", q[i], keys) / dim**0.5
        expected = torch.einsum("qhk,khd->qhd", scores.softmax(dim=-1), values)
        torch.testing.assert_close(actual[i], expected)


@pytest.mark.parametrize("sharded", [True, False])
def test_only_load_native_target_mtp(tmp_path, sharded):
    a, b = torch.randn(4, 8), torch.randn(4)
    if sharded:
        save_file({"mtp.fc.weight": a}, tmp_path / "part1.safetensors")
        save_file({"mtp.norm.weight": b, "model.norm.weight": b.clone()}, tmp_path / "part2.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "mtp.fc.weight": "part1.safetensors",
                        "mtp.norm.weight": "part2.safetensors",
                        "model.layers.0.weight": "target-only-shard-not-downloaded.safetensors",
                    }
                }
            )
        )
    else:
        save_file(
            {"mtp.fc.weight": a, "mtp.norm.weight": b, "lm_head.weight": a.clone()}, tmp_path / "model.safetensors"
        )
    weights = dict(target_mtp_weights(str(tmp_path), None, None))
    assert set(weights) == {"fc.weight", "norm.weight"}
    torch.testing.assert_close(weights["fc.weight"], a)
    torch.testing.assert_close(weights["norm.weight"], b)


def test_missing_native_mtp_is_an_error(tmp_path):
    save_file({"model.fc.weight": torch.ones(1)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="native mtp"):
        dict(target_mtp_weights(str(tmp_path), None, None))


def test_standalone_loader_routes_draft_and_target_weights(tmp_path, monkeypatch):
    class NativeMTP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4, bias=False)
            self.embed_tokens = nn.Embedding(13, 4)

        def load_weights(self, weights):
            state = dict(weights)
            self.load_state_dict(state, strict=False)
            return set(state)

    runtime = DMTP2Qwen3ForCausalLM.__new__(DMTP2Qwen3ForCausalLM)
    nn.Module.__init__(runtime)
    runtime.residual_export = True
    runtime.model = nn.Module()
    runtime.model.mtp_prefix_conditioner = T1HiddenResidual(4, 2, 1e-6, torch.float32)
    runtime.model.hidden_norm = nn.RMSNorm(4)
    runtime.mtp = NativeMTP()
    runtime.mtp_source = (str(tmp_path), None, None)
    monkeypatch.setattr(
        DFlash2Qwen3ForCausalLM, "load_weights", lambda self, weights: self.model.load_state_dict(dict(weights))
    )
    draft = {name: torch.randn_like(tensor) for name, tensor in runtime.model.state_dict().items()}
    native_fc = torch.randn(4, 8)
    save_file({"mtp.fc.weight": native_fc}, tmp_path / "model.safetensors")
    runtime.load_weights(iter(draft.items()))
    for name, tensor in runtime.model.named_parameters():
        torch.testing.assert_close(tensor, draft[name])
    torch.testing.assert_close(runtime.mtp.fc.weight, native_fc)

    with pytest.raises(ValueError, match="missing weights"):
        runtime.load_weights((name, weight) for name, weight in draft.items() if not name.endswith("up.weight"))
    with pytest.raises(ValueError, match="must use the target"):
        runtime.load_weights([*draft.items(), ("mtp_layers.0.input_proj.weight", native_fc)])
    save_file({"mtp.embed_tokens.weight": runtime.mtp.embed_tokens.weight.detach()}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Incomplete native MTP"):
        runtime.load_weights(draft.items())


@pytest.mark.parametrize("head_first", [False, True])
def test_window_layer_reads_current_page_table_and_ignores_padded_tail(monkeypatch, head_first):
    tables = torch.tensor([[2, 1]])
    monkeypatch.setattr(
        qwen3_dmtp2,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"draft": SimpleNamespace(block_tables=tables)}),
    )
    kp, vp = torch.randn(2, 3, 4, 2, 2)
    layer = SimpleNamespace(
        layer_name="draft",
        impl=SimpleNamespace(use_bnsd_kv_cache=head_first),
        kv_cache=(kp.transpose(1, 2), vp.transpose(1, 2)) if head_first else (kp, vp),
    )
    attention = SimpleNamespace(
        attn=layer,
        q_size=8,
        kv_size=4,
        head_dim=2,
        qkv_proj=lambda x: (x, None),
        o_proj=lambda x: (x, None),
        q_norm=nn.Identity(),
        k_norm=nn.Identity(),
        rotary_emb=lambda p, q, k: (q, k),
    )
    decoder = SimpleNamespace(self_attn=attention, slots=3, window=3)
    hidden = torch.randn(4, 16)
    positions = torch.tensor([5, 6, 7, 0])
    q, k, v = hidden[:3].split((8, 4, 4), dim=-1)
    for _ in range(2):
        got = T1ResidualDecoderLayer.attend(decoder, positions, hidden)
        expected = anchor_window_attention(
            q.reshape(1, 3, 4, 2), k.reshape(1, 3, 2, 2), v.reshape(1, 3, 2, 2), positions[:1], kp, vp, tables, 3
        )
        torch.testing.assert_close(got[:3], expected.reshape(3, 8))
        assert got[3].count_nonzero() == 0
        tables = tables.flip(1)
