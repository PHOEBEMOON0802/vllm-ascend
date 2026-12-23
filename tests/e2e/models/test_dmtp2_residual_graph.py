# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Compare eager and captured DMTP drafts with a local verifier and residual export."""

import os
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.config.compilation import CUDAGraphMode

from tests.e2e.conftest import VllmRunner


@torch.inference_mode()
def test_dmtp_window_capture_with_runtime_mode_none():
    """Capture the eight-token dummy, then replay real interleaved KV pages without model weights."""
    from vllm_ascend.models.qwen3_dmtp2 import _paged_anchor_attention

    torch.manual_seed(17)
    slots, page_size, window = 8, 128, 2048
    opts = {"device": "npu", "dtype": torch.bfloat16}
    query = torch.randn(1, slots, 8, 128, **opts)
    key, value = torch.randn(2, 1, slots, 2, 128, **opts)
    cache = torch.randn(21, 2, page_size, 2, 128, **opts)
    anchors = torch.zeros(1, device="npu", dtype=torch.long)
    tables = torch.arange(1, 21, device="npu", dtype=torch.int32).unsqueeze(0)
    mapping = torch.arange(slots, device="npu", dtype=torch.long) + page_size

    def attend(storage, length):
        meta = SimpleNamespace(block_tables=tables, slot_mapping=mapping, seq_lens_list=[length])
        return _paged_anchor_attention(
            query,
            key,
            value,
            anchors,
            storage[:, 0],
            storage[:, 1],
            meta,
            window,
            2560,
            False,
            {},
            runtime_mode=CUDAGraphMode.NONE,
        )

    assert attend(cache, slots) is not None
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = attend(cache, slots)
    assert output is not None
    for anchor in (353, 355, 381, 2173):
        anchors.fill_(anchor)
        tables.copy_(tables.roll(1, dims=1))
        positions = torch.arange(slots, device="npu") + anchor
        mapping.copy_(tables[0].long()[positions // page_size] * page_size + positions % page_size)
        reference = cache.clone()
        expected = attend(reference, anchor + slots)
        graph.replay()
        torch.testing.assert_close(output.cpu(), expected.cpu(), rtol=0.02, atol=0.002)
        torch.testing.assert_close(cache.cpu(), reference.cpu(), rtol=0, atol=0)


@torch.inference_mode()
def test_dmtp_fused_qkv_rereads_positions():
    """Compare the captured eight-slot draft kernel with FP32 reference arithmetic."""
    from vllm.triton_utils import HAS_TRITON

    from vllm_ascend.device.device_config import is_310p
    from vllm_ascend.models.qwen3_dmtp2 import _can_fuse_draft_qk, _draft_qkv

    if not HAS_TRITON or is_310p():
        pytest.skip("Ascend Triton required")
    torch.manual_seed(19)
    opts = {"device": "npu", "dtype": torch.bfloat16}
    qkv = torch.randn(8, 6144, **opts)
    cache = torch.rand(4096, 128, **opts)
    pos = torch.arange(8, device="npu", dtype=torch.int64)
    attention = SimpleNamespace(
        head_dim=128,
        q_size=4096,
        kv_size=1024,
        q_norm=SimpleNamespace(weight=torch.rand(128, **opts), variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=torch.rand(128, **opts), variance_epsilon=1e-6),
        rotary_emb=SimpleNamespace(cos_sin_cache=cache, is_neox_style=True, rotary_dim=128),
    )
    assert _can_fuse_draft_qk(attention, qkv, pos)
    _draft_qkv(attention, qkv, pos, fuse=True)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        q, k, v = _draft_qkv(attention, qkv, pos, fuse=True)
    for offset in (13, 2173, 4088):
        pos.copy_(torch.arange(8, device="npu") + offset)
        qkv.normal_()
        graph.replay()
        q_ref, k_ref, v_ref = qkv.cpu().split([4096, 1024, 1024], dim=-1)
        torch.testing.assert_close(v.cpu(), v_ref, atol=0, rtol=0)
        cos, sin = cache.cpu()[pos.cpu()].float().unsqueeze(1).chunk(2, -1)
        for actual, raw, norm in ((q, q_ref, attention.q_norm), (k, k_ref, attention.k_norm)):
            x = raw.float().reshape(8, -1, 128)
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.variance_epsilon)
            left, right = (x * norm.weight.cpu().float()).chunk(2, -1)
            expected = torch.cat([left * cos - right * sin, right * cos + left * sin], dim=-1)
            torch.testing.assert_close(actual.cpu().float(), expected.flatten(1), atol=0.05, rtol=0.005)


@pytest.mark.skipif(
    not (os.getenv("DMTP_TARGET") and os.getenv("DMTP_DRAFT")),
    reason="Set DMTP_TARGET and DMTP_DRAFT to the verifier and the exported draft directory",
)
@pytest.mark.parametrize(
    "attention_mode,single,apc,fuse_qk,fuse_conv",
    [
        ("anchor", False, False, False, False),
        ("dflash", False, False, False, False),
        ("anchor", True, False, False, False),
        ("anchor", True, True, False, False),
        ("anchor", True, False, True, False),
        pytest.param("anchor", True, False, False, True, id="conv-norm"),
    ],
)
def test_residual_draft_graph_matches_eager(monkeypatch, capfd, attention_mode, single, apc, fuse_qk, fuse_conv):
    # Compare fused replay with fused eager. Different BF16 rounding across
    # kernels can legitimately change a draft, even if verification corrects it.
    if fuse_qk:
        from vllm.triton_utils import HAS_TRITON

        from vllm_ascend.device.device_config import is_310p

        if not HAS_TRITON or is_310p():
            pytest.skip("Ascend Triton required")
    if fuse_conv:
        from vllm.triton_utils import HAS_TRITON

        from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile

        if not HAS_TRITON or get_current_hardware_profile().device_adaptor_family is not DeviceAdaptorFamily.STANDARD:
            pytest.skip("A2/A3 with Triton required")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = ["List the first twenty prime numbers.", "Write a Python function that merges two sorted lists."]
    runs = []
    tp = int(os.getenv("DMTP_TP", "1"))
    modes = [(True, False, False), (False, False, False)]
    if single:
        modes.append((False, True, False))
        if not apc and tp > 1:
            modes.append((False, True, True))
    for eager, overlap, local_argmax in modes:
        with VllmRunner(
            os.environ["DMTP_TARGET"],
            tensor_parallel_size=tp,
            max_model_len=4096,
            max_num_seqs=2,
            block_size=128,
            seed=17,
            async_scheduling=False,
            disable_log_stats=False,
            enable_prefix_caching=apc,
            additional_config={
                "draft_attention_mode": attention_mode,
                "dmtp_single_graph": single,
                "multistream_overlap_draft_context": overlap,
                "draft_fuse_qknorm_rope": fuse_qk,
                "draft_fuse_conv_add_rms_norm": fuse_conv,
            },
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "decode_cudagraph_capture_request_sizes": [1, 2]},
            speculative_config={
                "method": "dflash",
                "model": os.environ["DMTP_DRAFT"],
                "num_speculative_tokens": 7,
                "enforce_eager": eager,
                "draft_sample_method": "greedy",
                "use_local_argmax_reduction": local_argmax,
            },
        ) as runner:
            if apc:
                _check_dmtp_prefix_boundary(runner.model)
                assert runner.model.reset_prefix_cache()
            # Exercise both captured batch sizes with identical target settings.
            ids = []
            # A non-page-aligned prompt longer than the 2048-token window
            # exercises a moving left edge as well as right-side padding.
            long_prompt = "test " * 2173 + prompts[0]
            for batch in (prompts[:1], prompts, [long_prompt]):
                ids.extend(tokens for tokens, _ in runner.generate_greedy(batch, max_tokens=64))
            metrics = {m.name: m for m in runner.model.get_metrics()}
            drafts = metrics["vllm:spec_decode_num_drafts"].value
            accepted = tuple(metrics["vllm:spec_decode_num_accepted_tokens_per_pos"].values)
            assert drafts > 0 and len(accepted) == 7
            runs.append((ids, drafts, accepted))
        captured = capfd.readouterr()
        logs = captured.out + captured.err
        if fuse_qk:
            assert "DMTP2 anchor using fused Q/K RMSNorm and RoPE." in logs, logs[-8000:]
        if fuse_conv:
            assert "DMTP2 using fused Conv Finish + Residual Add + RMSNorm." in logs, logs[-8000:]
            assert "DMTP2 falling back to separate Conv Finish" not in logs, logs[-8000:]
        if local_argmax:
            assert "DMTP2 T1 using vocabulary-parallel local argmax." in logs, logs[-8000:]
        combined = "ACL graph replay is active for DMTP2 T1 + anchor trunk (single graph)."
        assert (combined in logs) == (single and not eager), logs[-8000:]
        if single and not eager:
            assert f"DMTP2 single graph multistream_overlap_draft_context={overlap}" in logs, logs[-8000:]
        if not single or eager:
            for phase in ("DMTP2 T1", "the DMTP2 residual draft trunk"):
                assert (f"ACL graph replay is active for {phase}." in logs) == (not eager), logs[-8000:]
    for result in runs[1:]:
        assert result == runs[0]


def _check_dmtp_prefix_boundary(llm):
    # Use token IDs so tokenizer merges cannot move the boundary. Force a
    # different successor after the last full block, then repeat that request.
    prefix = [101, 102, 103, 104] * 512
    params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)

    def generate(successor):
        return llm.generate([{"prompt_token_ids": prefix + [successor, 105]}], params, use_tqdm=False)[0]

    generate(106)
    changed = generate(107)
    assert changed.num_cached_tokens < len(prefix)
    replay = generate(107)
    assert replay.num_cached_tokens > 0
    assert llm.reset_prefix_cache()
    cold = generate(107)
    assert cold.num_cached_tokens == 0
    assert changed.outputs[0].token_ids == replay.outputs[0].token_ids == cold.outputs[0].token_ids
