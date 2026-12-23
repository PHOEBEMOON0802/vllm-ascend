# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.models import qwen3_dmtp2
from vllm_ascend.models.dmtp2_residual import (
    T1HiddenResidual,
    anchor_window_attention,
    target_mtp_weights,
    uses_linear_t1,
    uses_post_norm_t1,
)
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm_ascend.models.qwen3_dmtp2 import DMTP2Qwen3ForCausalLM, T1ResidualDecoderLayer


@pytest.mark.parametrize("mode", ["standard", "fine", "replicated", "large_vocab", "legacy", "soft_cap"])
def test_t1_local_argmax_dispatch(mode):
    modes = qwen3_dmtp2.VocabParallelMode
    head = SimpleNamespace(
        parallel_mode=modes.FINE_GRAINED if mode == "fine" else modes.STANDARD,
        tp_size=1 if mode == "replicated" else 4,
        num_embeddings_padded=(1 << 24) + 1 if mode == "large_vocab" else 248320,
    )
    processor = SimpleNamespace(scale=1.0, soft_cap=5 if mode == "soft_cap" else None)
    calls = []

    def local(lm_head, h):
        assert lm_head is head
        calls.append("local")
        return h.argmax(-1)

    def full(h):
        calls.append("full")
        return h

    if mode != "legacy":
        processor.get_top_tokens = local
    model = SimpleNamespace(lm_head=head, logits_processor=processor, compute_t1_logits=full)
    hidden = torch.tensor([[3.0, 2.0, 3.0], [-1.0, 1.0, 4.0]])
    tokens = DMTP2Qwen3ForCausalLM.get_top_tokens(model, hidden)
    assert tokens.tolist() == [0, 2]
    assert calls == ["local" if mode == "standard" else "full"]


def test_draft_qkv_fusion_guards_and_live_positions(monkeypatch):
    monkeypatch.setattr(qwen3_dmtp2, "HAS_TRITON", True)
    dim = 128

    class Rotary:
        is_neox_style = True
        rotary_dim = dim
        cos_sin_cache = torch.randn(96, dim, dtype=torch.bfloat16)

        def __call__(self, positions, q, k):
            scale = self.cos_sin_cache[positions, :1]
            return q * scale, k * scale

    def norm():
        layer = nn.RMSNorm(dim, eps=1e-6, dtype=torch.bfloat16)
        layer.variance_epsilon = layer.eps
        return layer

    attn = SimpleNamespace(q_size=4096, kv_size=1024, head_dim=dim, q_norm=norm(), k_norm=norm(), rotary_emb=Rotary())
    qkv = torch.randn(8, 6144, dtype=torch.bfloat16)
    positions = torch.arange(8)
    calls = []

    def fused(**kw):
        assert kw["q_weight"] is attn.q_norm.weight and kw["k_weight"] is attn.k_norm.weight
        assert kw["cos_sin_cache"] is attn.rotary_emb.cos_sin_cache
        assert (kw["q_hidden_size"], kw["kv_hidden_size"], kw["head_dim"], kw["eps"]) == (4096, 1024, 128, 1e-6)
        calls.append(kw["positions"].clone())
        return qwen3_dmtp2._draft_qkv(attn, kw["input"], kw["positions"], fuse=False)

    monkeypatch.setattr(qwen3_dmtp2.DeviceOperator, "split_qkv_rmsnorm_rope", fused)
    for offset in (0, 51):
        positions.copy_(torch.arange(8) + offset)
        result = qwen3_dmtp2._draft_qkv(attn, qkv, positions, fuse=True)
        expected = qwen3_dmtp2._draft_qkv(attn, qkv, positions, fuse=False)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(calls[-1], positions)

    can_fuse = qwen3_dmtp2._can_fuse_draft_qk
    assert not can_fuse(attn, qkv.float(), positions)
    assert not can_fuse(attn, qkv, positions[::2])
    assert not can_fuse(attn, qkv, positions[None])
    attn.k_norm.variance_epsilon = 1e-5
    assert not can_fuse(attn, qkv, positions)
    attn.k_norm.variance_epsilon = 1e-6
    attn.rotary_emb.is_neox_style = False
    assert not can_fuse(attn, qkv, positions)
    attn.rotary_emb.is_neox_style = True
    monkeypatch.setattr(qwen3_dmtp2, "HAS_TRITON", False)
    torch.testing.assert_close(qwen3_dmtp2._draft_qkv(attn, qkv, positions, fuse=True), expected)
    assert len(calls) == 2


@pytest.mark.parametrize("linear", [False, True])
def test_exported_t1_conditioner_bfloat16(linear):
    torch.manual_seed(7)
    module = T1HiddenResidual(2048, 256, 1e-6, torch.bfloat16, linear=linear)
    e, h = torch.randn(2, 4, 2048, dtype=torch.bfloat16)
    normed = F.rms_norm(h.float(), (2048,), eps=1e-6).to(h.dtype)
    down = F.linear(normed, module.down.weight)
    expected = e + F.linear(down if linear else F.silu(down), module.up.weight)
    torch.testing.assert_close(module(e, h), expected, atol=0, rtol=0)
    assert set(module.state_dict()) == {"down.weight", "up.weight"}


def test_t1_export_conventions():
    dc = {"mtp_hidden_only": True, "mtp_t1_residual": True}
    config = SimpleNamespace(architectures=["DFlash2T1ResidualDraftModel"], dflash_config=dc)
    assert not uses_linear_t1(config)
    assert not uses_post_norm_t1(config, linear=False)
    dc["mtp_input_mode"] = "vllm"
    assert uses_post_norm_t1(config, linear=False)
    del dc["mtp_input_mode"]
    dc.update(
        mtp_t1_residual_type="low_rank_linear",
        mtp_prefix_activation="none",
        mtp_t1_input_slot=1,
        known_prefix_tokens=2,
        mtp_prefix_injection="add_to_t1_input_embedding",
        context_kv_boundary="strictly_before_anchor",
    )
    with pytest.raises(ValueError, match="legacy"):
        uses_linear_t1(config)
    config.architectures = ["DFlash2T1LowRankResidualDraftModel"]
    assert uses_linear_t1(config)
    assert uses_post_norm_t1(config, linear=True)
    dc["mtp_input_mode"] = "legacy"
    assert not uses_post_norm_t1(config, linear=True)
    dc["mtp_input_mode"] = "auto"
    with pytest.raises(ValueError, match="mtp_input_mode"):
        uses_post_norm_t1(config, linear=True)
    with pytest.raises(ValueError, match="bidirectional"):
        uses_linear_t1(SimpleNamespace(architectures=config.architectures, dflash_config=dict(dc, mtp_t1_input_slot=0)))
    dc["mtp_prefix_activation"] = "silu"
    with pytest.raises(ValueError, match="low_rank_linear"):
        uses_linear_t1(config)


@pytest.mark.parametrize("layout", ["interleaved", "padded", "head_first"])
def test_window_gather_with_poisoned_null_page(layout):
    torch.manual_seed(7)
    page_size, heads, dim = 4, 2, 8
    if layout == "head_first":
        kp, vp = torch.randn(5, 2, heads, page_size, dim).unbind(1)
        kp, vp = kp.transpose(1, 2), vp.transpose(1, 2)
    else:
        # A nonzero storage offset, interleaved K/V, and optional page padding.
        storage = torch.randn(6, 3 if layout == "padded" else 2, page_size, heads, dim)
        kp, vp = storage[1:, 0], storage[1:, 1]
    kp[0].fill_(torch.nan)
    vp[0].fill_(torch.nan)
    table = torch.tensor([[3, 0, 4], [2, 1, 3]])
    anchors = torch.tensor([10, 2])
    window, slots = 9, 3
    q = torch.randn(2, slots, 2 * heads, dim)
    k, v = torch.randn(2, 2, slots, heads, dim)
    actual = anchor_window_attention(q, k, v, anchors, kp, vp, table, window)
    for i, anchor in enumerate(anchors.tolist()):
        positions = torch.arange(max(0, anchor - window), anchor)
        pages = table[i, positions // page_size]
        lanes = positions[pages > 0] % page_size
        pages = pages[pages > 0]
        keys = torch.cat((kp[pages, lanes], k[i])).repeat_interleave(2, dim=1)
        values = torch.cat((vp[pages, lanes], v[i])).repeat_interleave(2, dim=1)
        scores = torch.einsum("qhd,khd->qhk", q[i], keys) / dim**0.5
        expected = torch.einsum("qhk,khd->qhd", scores.softmax(dim=-1), values)
        torch.testing.assert_close(actual[i], expected)
    assert kp[0].isnan().all() and vp[0].isnan().all()


@pytest.mark.parametrize("checkpoint_len, serving_len", [(16384, 135168), (262144, 135168)])
@pytest.mark.parametrize("mode,window", [("anchor", 2056), ("dflash", 2048)])
def test_default_rope_covers_serving_positions(monkeypatch, checkpoint_len, serving_len, mode, window):
    monkeypatch.setattr(qwen3_dmtp2, "get_ascend_config", lambda: SimpleNamespace(draft_attention_mode=mode))

    def init_parent(self, vllm_config, *, config, layer_idx):
        nn.Module.__init__(self)
        assert config.rope_parameters == {"rope_type": "default", "rope_theta": 10000000}
        assert config.dflash_config["swa_window_size"] == window
        if mode == "dflash":
            assert config.is_causal is False and config.dflash_config["causal"] is False
        cache = torch.empty(config.max_position_embeddings, 1)
        self.self_attn = SimpleNamespace(rotary_emb=SimpleNamespace(cos_sin_cache=cache))

    monkeypatch.setattr(qwen3_dmtp2.DFlash2Qwen3DecoderLayer, "__init__", init_parent)
    config = SimpleNamespace(
        max_position_embeddings=checkpoint_len,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000},
        dflash_config={"draft_layer_context_windows": [2048], "block_size": 8},
    )
    runtime = SimpleNamespace(model_config=SimpleNamespace(max_model_len=serving_len))
    layer = T1ResidualDecoderLayer(runtime, config=config, layer_idx=0)
    assert layer.self_attn.rotary_emb.cos_sin_cache.shape[0] == max(checkpoint_len, serving_len)
    assert config.max_position_embeddings == checkpoint_len
    assert "swa_window_size" not in config.dflash_config
    if mode == "dflash":
        layer.self_attn = lambda *, positions, hidden_states: hidden_states + positions[:, None]
        positions = torch.arange(8)
        hidden = torch.ones(8, 2)
        torch.testing.assert_close(layer.attend(positions, hidden), hidden + positions[:, None])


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
    decoder = SimpleNamespace(self_attn=attention, slots=3, window=3, use_dflash_attention=False)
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


@pytest.mark.parametrize("head_first", [False, True])
@pytest.mark.parametrize("pitch", [1, 2, 3])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize(
    "runtime_mode,capturing",
    [(CUDAGraphMode.NONE, False), (CUDAGraphMode.NONE, True), (CUDAGraphMode.FULL, True)],
)
def test_paged_anchor_attention_matches_dense(monkeypatch, head_first, pitch, batch, runtime_mode, capturing):
    """Emulate paged BNSD reads and scatter, including a rejected proposal."""
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: capturing), raising=False)
    torch.manual_seed(29)
    slots, heads, dim, page_size = 8, 2, 8, 128
    window = 2048
    tables = torch.randperm(batch * 20).reshape(batch, 20).int() + 1
    tables[0, 3] = 0
    shape = (heads, page_size, dim) if head_first else (page_size, heads, dim)
    if pitch == 1:
        kp, vp = torch.randn(2, tables.numel() + 1, *shape)
    else:
        storage = torch.randn(tables.numel() + 1, pitch, *shape)
        kp, vp = storage[:, 0], storage[:, 1]
    kp[0].fill_(torch.nan)
    vp[0].fill_(torch.nan)

    def token_major(cache):
        return cache.transpose(1, 2) if head_first else cache.reshape(-1, page_size, heads, dim)

    def scatter(k, v, k_cache, v_cache, mapping, *, use_bnsd):
        assert use_bnsd == head_first
        assert k_cache.is_contiguous() and v_cache.is_contiguous()
        pages, lanes = mapping // page_size, mapping % page_size
        token_major(k_cache)[pages, lanes] = k
        token_major(v_cache)[pages, lanes] = v

    def fia(*, query, key, value, block_table, actual_seq_lengths_kv, atten_mask, **kwargs):
        assert kwargs["input_layout"] == "BNSD" and kwargs["sparse_mode"] == 0
        assert kwargs["block_size"] == page_size
        assert block_table.dtype == torch.int32
        assert atten_mask.shape == (batch, 1, slots, block_table.shape[1] * page_size)
        assert not (block_table == 0).any()
        outputs = []

        def read(cache, row, count):
            rows = token_major(cache)[block_table[row].long()].flatten(0, 1)[:count]
            return rows.transpose(0, 1).repeat_interleave(2, dim=0)

        for i, length in enumerate(actual_seq_lengths_kv):
            outputs.append(
                F.scaled_dot_product_attention(
                    query[i],
                    read(key, i, length),
                    read(value, i, length),
                    attn_mask=~atten_mask[i, :, :, :length],
                    scale=kwargs["scale"],
                )
            )
        return torch.stack(outputs), None

    monkeypatch.setattr(qwen3_dmtp2.DeviceOperator, "reshape_and_cache", scatter)
    monkeypatch.setattr(qwen3_dmtp2.torch_npu, "npu_fused_infer_attention_score", fia)
    # Include a short sequence, a live block crossing a page, a non-aligned
    # left edge, and an aligned window. Reuse the cache after partial rejection.
    for step in (0, 2):
        anchors = torch.tensor([2173, 125, 0, 2304][:batch]) + step
        positions = anchors[:, None] + torch.arange(slots)
        mapping = (tables.gather(1, positions // page_size).long() * page_size + positions % page_size).flatten()
        meta = SimpleNamespace(block_tables=tables, slot_mapping=mapping, seq_lens_list=(anchors + slots).tolist())
        q = torch.randn(batch, slots, heads * 2, dim)
        k, v = torch.randn(2, batch, slots, heads, dim)
        expected = anchor_window_attention(q, k, v, anchors, token_major(kp), token_major(vp), tables, window)
        before_k, before_v = kp.clone(), vp.clone()
        if capturing:
            meta.seq_lens_list = [slots] * batch  # stale capture-time lengths must be ignored
        actual = qwen3_dmtp2._paged_anchor_attention(
            q, k, v, anchors, kp, vp, meta, window, 4096, head_first, {}, runtime_mode=runtime_mode
        )
        torch.testing.assert_close(actual, expected)
        for before, cache, live in ((before_k, kp, k), (before_v, vp, v)):
            token_major(before)[mapping // page_size, mapping % page_size] = live.flatten(0, 1)
            torch.testing.assert_close(cache, before, equal_nan=True)


def test_graph_window_reuses_only_matching_read_and_write_layouts(monkeypatch):
    # Six per-layer wrappers share the query layout in a single proposal.
    # Distinct caches still receive each layer's own projection.
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), raising=False)
    writes = []
    monkeypatch.setattr(
        qwen3_dmtp2.DeviceOperator, "reshape_and_cache", lambda k, v, kc, vc, m, **kw: writes.append(kc)
    )
    monkeypatch.setattr(qwen3_dmtp2.torch_npu, "npu_fused_infer_attention_score", lambda **kw: (kw["query"], None))
    tables = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    slots = torch.arange(253, 261)
    q = torch.randn(1, 8, 2, 8)
    caches = torch.randn(9, 2, 4, 128, 2, 8)
    plans = {}

    def run(index, pages, mapping, window=128):
        meta = SimpleNamespace(block_tables=pages, slot_mapping=mapping)
        k, v = caches[index]
        qwen3_dmtp2._paged_anchor_attention(
            q, q, q, torch.tensor([125]), k, v, meta, window, 4096, False, plans, runtime_mode=CUDAGraphMode.FULL
        )

    for i in range(6):
        run(i, tables, slots)
    assert len(plans) == 1
    assert [k.data_ptr() for k in writes] == [caches[i, 0].data_ptr() for i in range(6)]
    run(6, tables.clone(), slots)
    run(7, tables, slots.clone())
    run(8, tables, slots, window=256)
    assert len(plans) == 4


def test_paged_anchor_declines_clipped_query_before_cache_write(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    q, k, v = torch.randn(3, 1, 8, 2, 8)
    kp, vp = torch.randn(2, 3, 128, 2, 8)
    meta = SimpleNamespace(seq_lens_list=[256], slot_mapping=torch.full((8,), -1), block_tables=torch.tensor([[1, 2]]))
    output = qwen3_dmtp2._paged_anchor_attention(
        q, k, v, torch.tensor([253]), kp, vp, meta, 128, 256, False, {}, runtime_mode=CUDAGraphMode.NONE
    )
    assert output is None


def test_conv_norm_opt_in(monkeypatch):
    options = SimpleNamespace()
    monkeypatch.setattr(qwen3_dmtp2, "get_ascend_config", lambda: options)
    monkeypatch.setattr(qwen3_dmtp2, "HAS_TRITON", True)
    profile = SimpleNamespace(device_adaptor_family=qwen3_dmtp2.DeviceAdaptorFamily.STANDARD)
    monkeypatch.setattr(qwen3_dmtp2, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(qwen3_dmtp2, "enable_custom_op", lambda: True)
    config = SimpleNamespace(hidden_size=2048, dflash_config=dict(block_size=8, conv_kernel_size=2, conv_group_size=16))
    assert not qwen3_dmtp2._use_fused_conv_norm(config)
    options.draft_fuse_conv_add_rms_norm = True
    assert qwen3_dmtp2._use_fused_conv_norm(config)
    for key in config.dflash_config:
        with monkeypatch.context() as patch:
            patch.setitem(config.dflash_config, key, 4)
            assert not qwen3_dmtp2._use_fused_conv_norm(config)
    monkeypatch.setattr(qwen3_dmtp2, "enable_custom_op", lambda: False)
    assert not qwen3_dmtp2._use_fused_conv_norm(config)


@pytest.mark.parametrize("provide_embeds", [False, True])
def test_conv_norm_across_six_layers(monkeypatch, provide_embeds):
    # Exercise the real parent loop as baseline, with CPU stand-ins for the
    # projections. Feed distinct weights to detect a misplaced or repeated norm.
    class Norm(nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, x, residual=None):
            summed = x if residual is None else x + residual
            output = F.rms_norm(summed, (x.shape[-1],), eps=1e-6) * self.scale
            return output if residual is None else (output, summed)

    class Conv(nn.Module):
        def prepare(self, x):
            return x * 0.75, x * 0.125

        def finish(self, x, delta):
            return x + delta

    model = qwen3_dmtp2.DMTP2Qwen3Model.__new__(qwen3_dmtp2.DMTP2Qwen3Model)
    nn.Module.__init__(model)
    model.do_not_compile = True
    model.layers = nn.ModuleList()
    model.norm = Norm(1.25)
    model.embed_input_ids = lambda ids: ids.float().view(-1, 4) / 10
    expected_norms = []
    for i in range(6):
        layer = T1ResidualDecoderLayer.__new__(T1ResidualDecoderLayer)
        nn.Module.__init__(layer)
        layer.input_layernorm = Norm(0.5 + i / 10)
        layer.post_attention_layernorm = Norm(0.6 + i / 10)
        layer.attention_conv = Conv()
        layer.mlp_conv = Conv()
        layer.attend = lambda positions, x: x.roll(1, -1) + positions[:, None]
        layer.mlp = nn.SiLU()
        model.layers.append(layer)
        expected_norms.extend([layer.input_layernorm, layer.post_attention_layernorm])
    ids = torch.arange(32)
    positions = torch.arange(8)
    embeds = model.embed_input_ids(ids) + 0.5 if provide_embeds else None
    model.fuse_conv_norm = False
    expected = model(ids, positions, embeds)
    calls = []
    finish = qwen3_dmtp2._finish_add_norm

    def record(conv, hidden, delta, residual, norm):
        calls.append(norm)
        return finish(conv, hidden, delta, residual, norm)

    monkeypatch.setattr(qwen3_dmtp2, "_finish_add_norm", record)
    model.fuse_conv_norm = True
    torch.testing.assert_close(model(ids, positions, embeds), expected, atol=0, rtol=0)
    assert calls == expected_norms[1:] + [model.norm]
