# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.worker.v2.spec_decode.dmtp2.aclgraph import DMTPFirstTokenGraphManager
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


def test_t1_rereads_verifier_states_and_last_valid_rows():
    # Stand in for the frozen block and its head. Exercise the same T1
    # routine used inside capture, twice without replacing any graph input.
    def mtp_forward(input_ids, positions, hidden_states):
        return hidden_states + (input_ids + positions)[:, None]

    width = 8
    hidden = torch.eye(width)
    rows = torch.tensor([1, 7])
    spec = SimpleNamespace(
        input_buffers=SimpleNamespace(input_ids=torch.arange(width), positions=torch.arange(width)),
        model=SimpleNamespace(mtp_forward=mtp_forward, compute_t1_logits=lambda h: h),
        mtp_last_token_indices=rows,
        t1_hidden=torch.zeros(2, width),
        t1_tokens=torch.zeros(2, dtype=torch.long),
    )
    for rotation, last_rows in [(0, [1, 7]), (3, [3, 5])]:
        rows.copy_(torch.tensor(last_rows))
        hidden.copy_(torch.eye(width).roll(rotation, 1))
        spec.input_buffers.input_ids.add_(1)
        AscendDMTP2Speculator._run_t1(spec, 2, hidden)
        expected = hidden[rows] + (spec.input_buffers.input_ids[rows] + spec.input_buffers.positions[rows])[:, None]
        torch.testing.assert_close(spec.t1_hidden, expected)
        assert spec.t1_tokens.tolist() == [(r + rotation) % width for r in last_rows]


def test_residual_capture_reads_live_per_layer_pages():
    groups = {"a": torch.tensor([[2], [4], [6]]), "b": torch.tensor([[1], [3], [5]])}
    metadata = {name: SimpleNamespace(block_tables=torch.zeros_like(pages)) for name, pages in groups.items()}
    spec = SimpleNamespace(
        model=SimpleNamespace(residual_export=True),
        residual_graph_tables=groups,
        _precompute_context_kv=Mock(),
        _num_graph_context_tokens=lambda nr: nr * 8,
    )
    AscendDMTP2Speculator._prepare_graph_forward(spec, 2, metadata)
    spec._precompute_context_kv.assert_called_once_with(0, 16)
    groups["a"].copy_(torch.tensor([[9], [8], [7]]))
    groups["b"].copy_(torch.tensor([[6], [5], [4]]))
    assert metadata["a"].block_tables.tolist() == [[9], [8]]
    assert metadata["b"].block_tables.tolist() == [[6], [5]]


@pytest.mark.parametrize("needs_update", [False, True])
def test_propose_t1_stages_new_hidden_and_updates_only_captured_tasks(monkeypatch, needs_update):
    from vllm_ascend.worker.v2.spec_decode.dmtp2 import speculator as module

    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_reqs=1, num_tokens=8)
    hidden = torch.zeros(8, 4)
    graph = SimpleNamespace(
        match=Mock(return_value=desc),
        hidden=hidden,
        graphs={desc: SimpleNamespace(tasks=[object()] if needs_update else [])},
        replay_t1=Mock(),
    )
    spec = SimpleNamespace(
        t1_graph=graph,
        input_buffers=object(),
        mtp_last_token_indices=torch.zeros(1, dtype=torch.long),
        _mtp_step_scratch=torch.zeros(()),
        max_num_reqs=2,
        _group_causal=True,
        _build_attn_metadata=Mock(return_value={"mtp": object()}),
    )
    batch = SimpleNamespace(
        num_reqs=1, num_tokens_after_padding=8, query_start_loc_np=[0, 8], seq_lens_cpu_upper_bound=torch.tensor([20])
    )
    monkeypatch.setattr(module, "prepare_prefill_inputs", Mock())
    monkeypatch.setattr(module, "build_attn_metadata_wrapper", nullcontext)
    for value in (1, 4):
        verifier = torch.full((8, 4), float(value))
        AscendDMTP2Speculator._propose_t1(spec, batch, {}, {}, verifier, None, None, None, None)
        torch.testing.assert_close(graph.hidden, verifier)
        assert graph.hidden.data_ptr() == hidden.data_ptr()
    assert spec._build_attn_metadata.call_count == (2 if needs_update else 0)
    graph.replay_t1.assert_called_with(desc, spec._build_attn_metadata.return_value if needs_update else None)


@pytest.mark.parametrize("with_tasks", [False, True])
def test_t1_replay_uses_current_metadata_and_stream(monkeypatch, with_tasks):
    from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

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
