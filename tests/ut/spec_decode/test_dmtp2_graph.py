# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import AscendDFlash2Speculator
from vllm_ascend.worker.v2.spec_decode.dmtp2.aclgraph import (
    DMTPDFlashGraphManager,
    DMTPFirstTokenGraphManager,
    DMTPResidualGraphManager,
    DMTPSingleGraphManager,
)
from vllm_ascend.worker.v2.spec_decode.dmtp2.speculator import AscendDMTP2Speculator


@pytest.mark.parametrize(
    "lengths,prefill,padding,graph_reqs,mode,matches",
    [
        ([8, 8], False, 0, 2, CUDAGraphMode.FULL, True),
        ([8, 8], True, 0, 2, CUDAGraphMode.FULL, False),
        ([7, 9], False, 0, 2, CUDAGraphMode.FULL, False),
        ([1, 1], False, 0, 2, CUDAGraphMode.FULL, False),
        ([8, 8], False, 8, 3, CUDAGraphMode.FULL, False),
        ([8, 8], False, 0, 3, CUDAGraphMode.FULL, False),
        ([8, 8], False, 0, 2, CUDAGraphMode.NONE, False),
    ],
)
def test_t1_replay_requires_exact_uniform_decode(lengths, prefill, padding, graph_reqs, mode, matches):
    desc = BatchExecutionDescriptor(cg_mode=mode, num_reqs=graph_reqs, num_tokens=graph_reqs * 8)
    manager = SimpleNamespace(decode_query_len=8, dispatch=Mock(return_value=desc))
    batch = SimpleNamespace(
        num_reqs=len(lengths),
        num_tokens=sum(lengths),
        num_tokens_after_padding=sum(lengths) + padding,
        has_prefill=prefill,
        num_scheduled_tokens=np.array(lengths),
    )
    result = DMTPFirstTokenGraphManager.match(manager, batch)
    assert result is (desc if matches else None)


@pytest.mark.parametrize("linear", [False, True])
def test_t1_rereads_verifier_states_and_last_valid_rows(monkeypatch, linear):
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.spec_decode.dmtp2.speculator.set_forward_context", lambda *args, **kwargs: nullcontext()
    )

    from vllm_ascend.worker.v2.spec_decode.dmtp2 import speculator as module

    ctx = SimpleNamespace()
    monkeypatch.setattr(module, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), raising=False)

    def mtp_forward(input_ids, positions, hidden_states):
        assert ctx.capturing and ctx.is_draft_model
        return hidden_states + (input_ids + positions)[:, None]

    width = 8
    spec = AscendDMTP2Speculator.__new__(AscendDMTP2Speculator)
    spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=width))
    spec.use_post_norm_t1 = linear
    spec.input_buffers = SimpleNamespace(input_ids=torch.arange(width), positions=torch.arange(width))
    spec.model = SimpleNamespace(mtp_forward=mtp_forward, compute_t1_logits=lambda h: h)
    spec.mtp_last_token_indices = torch.tensor([1, 7])
    spec.t1_hidden = torch.zeros(2, width)
    spec.t1_tokens = torch.zeros(2, dtype=torch.long)
    spec.hidden_states = torch.eye(width)
    for rotation, last_rows in [(0, [1, 7]), (3, [3, 5])]:
        rows = spec.mtp_last_token_indices
        rows.copy_(torch.tensor(last_rows))
        spec.hidden_states.copy_(torch.eye(width).roll(rotation, 1))
        spec.input_buffers.input_ids.add_(1)
        positions = spec.input_buffers.positions.clone()
        spec._capture_t1(2, width, {}, {}, None, CUDAGraphMode.FULL)
        torch.testing.assert_close(spec.input_buffers.positions, positions)
        expected_pos = (positions + int(linear)).clamp_max(width - 1)
        expected = spec.hidden_states[rows] + (spec.input_buffers.input_ids[rows] + expected_pos[rows])[:, None]
        torch.testing.assert_close(spec.t1_hidden, expected)
        assert spec.t1_tokens.tolist() == [(r + rotation) % width for r in last_rows]


def test_dflash_trunk_keeps_backend_metadata_and_t1_graph(monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dmtp2 import speculator as module

    monkeypatch.setattr(module, "get_ascend_config", lambda: SimpleNamespace(draft_attention_mode="dflash"))
    spec = AscendDMTP2Speculator.__new__(AscendDMTP2Speculator)
    spec.speculative_config = SimpleNamespace(enforce_eager=False)
    spec.attn_cg_support = SimpleNamespace(min_cg_support=module.AttentionCGSupport.UNIFORM_BATCH)
    spec.supports_decode_metadata_update = False
    spec.model = SimpleNamespace(_mtp_attn_layer_names=lambda: ["mtp"])
    spec.attn_backends = {"mtp": module.AscendAttentionBackend}
    trunk = SimpleNamespace(needs_capture=lambda: True)
    monkeypatch.setattr(module, "DMTPDFlashGraphManager", lambda owner: trunk)
    monkeypatch.setattr(module, "DMTPFirstTokenGraphManager", lambda owner, names: names)
    spec.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    assert spec.query_cudagraph_manager is trunk
    assert spec.t1_graph == {"mtp"}
    assert not spec.supports_decode_metadata_update

    monkeypatch.setattr(AscendDFlash2Speculator, "_prepare_graph_forward", lambda self, n, md: md.update(live=n))
    metadata = {}
    spec._prepare_graph_forward(2, metadata)
    assert metadata == {"live": 2}


def test_residual_capture_reads_live_per_layer_pages(monkeypatch):
    tables = [torch.tensor([[2], [4], [6]]), torch.tensor([[1], [3], [5]])]
    groups = [
        SimpleNamespace(kv_cache_group_id=i, layer_names=[name], map_to_kernel_block_table=lambda table: table)
        for i, name in enumerate(("a", "b"))
    ]
    metadata = {name: SimpleNamespace(block_tables=None) for name in ("a", "b")}
    spec = AscendDMTP2Speculator.__new__(AscendDMTP2Speculator)
    spec.attn_groups = [[group] for group in groups]
    spec.block_tables = SimpleNamespace(input_block_tables=tables)
    prepare = Mock()
    monkeypatch.setattr(AscendDFlash2Speculator, "_prepare_graph_forward", prepare)
    spec._prepare_graph_forward(2, metadata)
    prepare.assert_called_once_with(2, None)
    tables[0].copy_(torch.tensor([[9], [8], [7]]))
    tables[1].copy_(torch.tensor([[6], [5], [4]]))
    assert metadata["a"].block_tables.tolist() == [[9], [8]]
    assert metadata["b"].block_tables.tolist() == [[6], [5]]


@pytest.mark.parametrize("prefill,captured_reqs,expected", [(True, 2, False), (False, 3, False), (False, 2, True)])
@pytest.mark.parametrize("manager_class", [DMTPResidualGraphManager, DMTPDFlashGraphManager])
def test_residual_dispatch_preserves_eager_fallback(monkeypatch, prefill, captured_reqs, expected, manager_class):
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_reqs=captured_reqs, num_tokens=captured_reqs * 8)
    monkeypatch.setattr(DFlashCudaGraphManager, "dispatch", lambda *args, **kwargs: desc)
    manager = object.__new__(manager_class)
    manager.decode_query_len = 8
    manager.speculator = SimpleNamespace(
        input_batch=SimpleNamespace(has_prefill=prefill, seq_lens_cpu_upper_bound=torch.tensor([20, 33])),
        max_model_len=4096,
    )
    selected = manager.dispatch(2, 16, 8, 0)
    assert selected.cg_mode == (CUDAGraphMode.FULL if expected else CUDAGraphMode.NONE)
    assert (selected.num_reqs, selected.num_tokens) == (2, 16)
    manager.speculator.input_batch.seq_lens_cpu_upper_bound[1] = 4089
    assert manager.dispatch(2, 16, 8, 0).cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize("with_tasks", [False, True])
def test_propose_t1_stages_new_hidden_and_live_metadata(monkeypatch, with_tasks):
    from vllm_ascend.worker.v2.spec_decode.dmtp2 import speculator as module

    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_reqs=1, num_tokens=8)
    hidden = torch.zeros(8, 4)
    graph = SimpleNamespace(
        match=Mock(return_value=desc),
        graphs={desc: SimpleNamespace(tasks=[object()] if with_tasks else [])},
        replay_t1=Mock(),
    )
    spec = SimpleNamespace(
        t1_graph=graph,
        hidden_states=hidden,
        input_buffers=SimpleNamespace(input_ids=torch.zeros(8), positions=torch.arange(8)),
        max_model_len=4096,
        draft_is_prefilling=torch.zeros(1, dtype=torch.bool),
        mtp_last_token_indices=torch.zeros(1, dtype=torch.long),
        _mtp_step_scratch=torch.zeros(()),
        max_num_reqs=2,
        _group_causal=True,
        _map_kernel_block_tables=Mock(),
        _build_attn_metadata=Mock(return_value={"mtp": object()}),
    )
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=8,
        is_prefilling_np=[False],
        query_start_loc_np=[0, 8],
        seq_lens_cpu_upper_bound=torch.tensor([20]),
        dmtp_seq_lens_cpu=torch.tensor([17]),
    )
    monkeypatch.setattr(module, "prepare_prefill_inputs", Mock())
    for value in (1, 4):
        verifier = torch.full((8, 4), float(value))
        AscendDMTP2Speculator._propose_t1(spec, batch, {}, {}, verifier, None, None, None, None)
        torch.testing.assert_close(spec.hidden_states, verifier)
        assert spec.hidden_states.data_ptr() == hidden.data_ptr()
    assert spec._build_attn_metadata.call_count == (2 if with_tasks else 0)
    if with_tasks:
        assert spec._build_attn_metadata.call_args.kwargs["dmtp_seq_lens_cpu"] is batch.dmtp_seq_lens_cpu
    assert spec._map_kernel_block_tables.call_count == (0 if with_tasks else 2)
    graph.replay_t1.assert_called_with(desc, spec._build_attn_metadata.return_value if with_tasks else None)


@pytest.mark.parametrize("with_tasks", [False, True])
def test_t1_replay_uses_current_metadata_and_stream(monkeypatch, with_tasks):
    manager = object.__new__(DMTPFirstTokenGraphManager)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_reqs=1, num_tokens=8)
    calls = []
    metadata = {"mtp": object()}
    device_stream = object()
    task = object()

    def resolve(source):
        assert source.context is metadata
        calls.append("resolve")
        return [task]

    def wait(stream):
        assert stream is device_stream
        calls.append("wait")

    def update(stream, resolved):
        assert stream is manager.update_stream and resolved == [task]
        calls.append("update")

    manager.update_stream = SimpleNamespace(wait_stream=wait)
    manager.graphs = {desc: SimpleNamespace(tasks=[task] if with_tasks else [], resolve_tasks=resolve, update=update)}
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: device_stream), raising=False)
    monkeypatch.setattr(
        DFlashCudaGraphManager, "run_fullgraph", lambda self, desc: calls.append("replay"), raising=False
    )
    manager.replay_t1(desc, metadata if with_tasks else None)
    assert calls == (["resolve", "wait", "replay", "update"] if with_tasks else ["replay"])


def test_t1_capture_filters_layers_and_prepares_native_flash_plan(monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dmtp2 import aclgraph as module

    @dataclass
    class Group:
        layer_names: list[str]
        backend: type
        update_draft_decode_metadata: Mock

    fa = Group(["trunk", "mtp"], module.AscendFlashAttentionBackend, Mock())
    other = Group(["target"], object, Mock())
    manager = object.__new__(DMTPFirstTokenGraphManager)
    manager.layer_names = {"mtp"}
    spec = SimpleNamespace(
        attn_groups=[[other], [fa]],
        _capture_t1=Mock(),
        input_buffers=object(),
        block_tables=object(),
        kv_cache_config=object(),
        max_model_len=1024,
    )
    native = {"mtp": object()}

    def capture(self, callback, buffers, tables, groups, cfg, max_len, *, causal, prepare_forward, **kwargs):
        assert callback is spec._capture_t1 and causal
        assert groups[0] == [] and groups[1][0].layer_names == ["mtp"]
        assert (buffers, tables, cfg, max_len) == (spec.input_buffers, spec.block_tables, spec.kv_cache_config, 1024)
        prepare_forward(1, native)

    monkeypatch.setattr(module, "communicator_switch", nullcontext)
    monkeypatch.setattr(DFlashCudaGraphManager, "capture", capture)
    manager.capture_t1(spec)
    assert fa.layer_names == ["trunk", "mtp"]
    fa.update_draft_decode_metadata.assert_called_once_with(native)
    other.update_draft_decode_metadata.assert_not_called()


def test_single_graph_requires_exact_unclipped_captured_batch():
    manager = object.__new__(DMTPSingleGraphManager)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_reqs=1, num_tokens=8)
    manager.decode_query_len = 8
    manager.dispatch = Mock(return_value=desc)
    manager.graphs = {desc: object()}
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=8,
        num_tokens_after_padding=8,
        has_prefill=False,
        num_scheduled_tokens=np.array([8]),
        seq_lens_cpu_upper_bound=torch.tensor([1015]),
    )
    assert manager.match_decode(batch, 1024) is desc
    for key, value in [
        ("num_reqs", 0),
        ("num_tokens_after_padding", 16),
        ("has_prefill", True),
        ("num_scheduled_tokens", np.array([7])),
        ("seq_lens_cpu_upper_bound", torch.tensor([1016])),
    ]:
        changed = SimpleNamespace(**{**vars(batch), key: value})
        assert manager.match_decode(changed, 1024) is None
    manager.graphs.clear()
    assert manager.match_decode(batch, 1024) is None


def test_single_graph_capture_orders_t1_before_trunk(monkeypatch):
    events = []
    manager = object.__new__(DMTPSingleGraphManager)
    manager.query = SimpleNamespace(input_ids=torch.zeros(8, dtype=torch.long))
    manager.query_slots = torch.arange(8).view(1, 8)
    native = SimpleNamespace(input_ids=torch.full((8,), 17))
    t1 = torch.zeros(1, dtype=torch.long)
    scratch = torch.zeros(8)
    pages = torch.tensor([[4]])

    class Spec:
        input_buffers = native
        kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["layer"])])
        model = torch.nn.Identity()

        def _capture_t1(self, n, size, metadata, slots, dp, mode):
            assert self.input_buffers is native
            events.append("t1")
            t1.copy_(self.input_buffers.input_ids[:1] + scratch[0].long())

        def _prepare_graph_forward(self, n, metadata):
            events.append("kv")
            assert self.input_buffers is manager.query
            scratch.fill_(-1)
            metadata["layer"].block_tables = pages

        def _generate_draft(self, n, size, metadata, slots, dp, mode):
            events.append("trunk")
            assert metadata["layer"].slot_mapping.data_ptr() == manager.query_slots.data_ptr()
            assert slots["layer"].data_ptr() == manager.query_slots.data_ptr()
            self.input_buffers.input_ids[1] = t1[0] + metadata["layer"].block_tables[0, 0]

    callbacks = []
    monkeypatch.setattr(manager, "capture_t1", lambda spec, forward: callbacks.append(forward))
    spec = Spec()
    manager.capture_both(spec)
    assert len(callbacks) == 1
    for value in [1, 7]:
        pages.fill_(value)
        scratch.fill_(value)
        callbacks[0](1, 8, {}, {}, None, CUDAGraphMode.FULL)
        assert manager.query.input_ids[1].item() == 17 + 2 * value
        assert native.input_ids[1].item() == 17
    assert events == ["t1", "kv", "trunk"] * 2
    assert spec.model is Spec.model and spec.input_buffers is native


def test_single_graph_stages_separate_query_slots(monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dmtp2 import aclgraph as module

    manager = object.__new__(DMTPSingleGraphManager)
    manager.query = SimpleNamespace(input_ids=torch.zeros(8, dtype=torch.int32))
    native_slots = torch.arange(16).view(2, 8)
    manager.query_slots = torch.full_like(native_slots, -1)
    spec = Mock()
    spec.block_tables = SimpleNamespace(
        slot_mappings=native_slots,
        input_block_tables=[torch.zeros(1, 2)] * 2,
        block_sizes=[128, 128],
        cp_rank=0,
        cp_interleave=1,
    )
    spec.draft_kv_cache_group_ids = [0, 1]
    spec.attn_groups = [[SimpleNamespace()], [SimpleNamespace(kernel_block_stride=2, kernel_block_size=128)]]
    spec._context_slot_mappings = torch.zeros(2, 8)
    batch = SimpleNamespace(num_reqs=1)
    seen = []

    def prepare(query, slots, context, context_slots, *args, block_stride):
        assert query is manager.query
        seen.append(block_stride)
        rejected = args[7]
        slots.fill_(int(rejected[0]))
        context_slots.copy_(slots)

    monkeypatch.setattr(module, "prepare_dflash_inputs_triton", prepare)
    for value in (3, 0):
        rejected = torch.tensor([value])
        manager.stage_trunk(spec, batch, None, [], None, rejected, None, None, None, None)
        assert manager.query_slots.eq(value).all() and spec._context_slot_mappings.eq(value).all()
        spec._prepare_graph_replay.assert_called_with(batch, 1, None, [], rejected, False)
    assert seen == [None, 256, None, 256]
    torch.testing.assert_close(native_slots, torch.arange(16).view(2, 8))


@pytest.mark.parametrize("steps,hit", [(None, True), (7, True), (0, False), (3, False)])
def test_single_graph_dispatch_does_not_run_trunk_twice(monkeypatch, steps, hit):
    spec = AscendDMTP2Speculator.__new__(AscendDMTP2Speculator)
    spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096))
    spec.num_trunk_captures = spec.num_target_captures = 1
    spec.num_speculative_steps = 7
    spec.use_post_norm_t1 = True
    spec.single_graph = Mock()
    spec.draft_tokens = torch.arange(7).view(1, 7)
    spec._propose_t1 = Mock()
    parent = Mock()
    monkeypatch.setattr(AscendDFlash2Speculator, "propose", parent)
    batch = SimpleNamespace(num_reqs=1)
    post = torch.ones(8, 2)
    output = spec.propose(batch, {}, {}, post, [post], *([None] * 6), num_speculative_tokens=steps)
    spec._propose_t1.assert_called_once()
    if hit:
        spec.single_graph.stage_trunk.assert_called_once()
        assert spec._propose_t1.call_args.kwargs["single_desc"] is spec.single_graph.match_decode.return_value
        parent.assert_not_called()
        torch.testing.assert_close(output, spec.draft_tokens)
    else:
        spec.single_graph.stage_trunk.assert_not_called()
        assert spec._propose_t1.call_args.kwargs["single_desc"] is None
        parent.assert_called_once()
