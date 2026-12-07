# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import safe_open, save_file
from torch.nn import functional as F

from vllm_ascend.models.qwen4_exp.dmtp_ops import (
    HyperConnection,
    LowRankT1Residual,
    set_dmtp_query_tokens,
    tail_hidden_states,
)
from vllm_ascend.models.qwen4_exp.dmtp_weights import target_mtp_weights


def test_query_layout_across_requests():
    ids = torch.full((2, 8), -1)
    ids[:, 0] = torch.tensor([13, 17])
    set_dmtp_query_tokens(ids, torch.tensor([21, 22]), torch.arange(101, 107))
    assert ids.tolist() == [[13, 21, 101, 102, 103, 104, 105, 106], [17, 22, 101, 102, 103, 104, 105, 106]]
    output = torch.arange(24).reshape(-1, 1)
    assert tail_hidden_states(output, 2).squeeze(-1).tolist() == [list(range(1, 7)), list(range(9, 15))]


def check_hc(hc, x):
    mixed, normed = hc.mix(x)
    branches = x.reshape(-1, hc.branches, hc.size)
    normalized = F.rms_norm(branches, (hc.size,), eps=hc.eps).reshape_as(x) * (1 + hc.hc_norm.weight)
    down = normalized @ hc.input_mix_weight_down.weight.T
    weights = torch.sigmoid(F.silu(down / hc.branches) @ hc.input_mix_weight_up.weight.T)
    expected = (normalized * weights).reshape_as(branches).mean(dim=1)
    torch.testing.assert_close(mixed, expected)
    if hc.block_inject_weight is not None:
        gate = (normalized @ hc.block_inject_weight.weight.T / hc.branches).sigmoid() * 2
        expected_output = branches + gate[:, :, None] * expected[:, None, :]
        torch.testing.assert_close(hc.combine(x, normed, mixed), expected_output.flatten(1))


def check_t1(module, x):
    embedding = x.flip(-1)
    expected = F.rms_norm(x, (x.shape[-1],), eps=module.norm.eps) * module.norm.weight
    expected = embedding + (expected @ module.down_proj.weight.T) @ module.proj.weight.T
    torch.testing.assert_close(module(embedding, x), expected)


def test_hc_and_t1_math():
    x = torch.linspace(-2, 3, 96).reshape(3, 32)
    hc = HyperConnection(8, 4, 3, 1e-6)
    with torch.no_grad():
        hc.hc_norm.weight.copy_(x[0])
    check_hc(hc, x)
    check_t1(LowRankT1Residual(8, 3, 1e-6), x[:, :8])


def test_native_mtp_shards(tmp_path):
    a, b = torch.arange(3), torch.arange(4)
    save_file({"mtp.a": a, "other": b}, tmp_path / "a.safetensors")
    save_file({"mtp.b": b}, tmp_path / "b.safetensors")
    index = {"weight_map": {"mtp.a": "a.safetensors", "mtp.b": "b.safetensors", "other": "a.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    loaded = dict(target_mtp_weights(str(tmp_path), None, None))
    assert loaded.keys() == {"a", "b"}
    torch.testing.assert_close(loaded["a"], a)
    torch.testing.assert_close(loaded["b"], b)


def test_missing_native_mtp(tmp_path):
    save_file({"weight": torch.zeros(1)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="native mtp"):
        list(target_mtp_weights(str(tmp_path), None, None))


@pytest.mark.skipif(not os.getenv("QWEN4_DMTP_CHECKPOINT"), reason="requires the public BF16 draft")
def test_public_draft_hc_and_t1():
    root = Path(os.environ["QWEN4_DMTP_CHECKPOINT"])
    cfg = json.loads((root / "config.json").read_text())
    dc = cfg["dflash_config"]
    size, branches, rank = cfg["hidden_size"], dc["hc_count"], dc["hc_lowrank"]
    x = torch.linspace(-2, 3, 2 * size * branches).view(2, -1)
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
        keys = weights.keys()

        def load_module(module, prefix):
            module.load_state_dict(
                {k.removeprefix(prefix): weights.get_tensor(k) for k in keys if k.startswith(prefix)},
                strict=True,
            )

        for i in range(cfg["num_hidden_layers"]):
            for block in ("attn_hc", "mlp_hc"):
                hc = HyperConnection(size, branches, rank, cfg["rms_norm_eps"])
                load_module(hc, f"layers.{i}.{block}.")
                check_hc(hc, x)
        mixer = HyperConnection(size, branches, rank, cfg["rms_norm_eps"], inject=False)
        load_module(mixer, "hc_mixer.")
        check_hc(mixer, x)
        t1 = LowRankT1Residual(size, dc["mtp_t1_residual_rank"], dc["mtp_t1_residual_eps"])
        load_module(t1, "mtp_prefix_conditioner.")
        check_t1(t1, x[:, :size])
