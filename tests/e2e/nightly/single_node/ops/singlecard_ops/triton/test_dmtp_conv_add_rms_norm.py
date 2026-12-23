# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op


@pytest.fixture(scope="module")
def fused():
    if not HAS_TRITON or get_current_hardware_profile().device_adaptor_family is not DeviceAdaptorFamily.STANDARD:
        pytest.skip("Requires A2/A3 and Ascend Triton")
    bootstrap_custom_op_env()
    if not enable_custom_op():
        pytest.skip("Requires Ascend AddRmsNormBias")
    from vllm_ascend.ops.triton.linearnorm.dmtp_conv_add_rms_norm import dmtp_conv_add_rms_norm

    return dmtp_conv_add_rms_norm


def _inputs(rows, packed, seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16, device="cpu").to("npu")

    delta = rand(rows, 2, 128) if packed else rand(rows, 2, 2, 128)[:, 1]
    x = rand(rows, 2048)
    residual = rand(rows, 2048)
    # The first row of every request must ignore the previous request.
    x[7::8].fill_(64)
    x[::8].zero_()
    residual[::8].zero_()
    return x, delta, rand(2, 2048), residual, rand(2048)


def _compare(outputs, inputs, eps):
    from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

    x, delta, base, residual, weight = inputs
    conv = dflash2_grouped_conv(x, delta, base, 8, 16)
    expected, _, summed = torch.ops._C_ascend.npu_add_rms_norm_bias(conv, residual, weight, None, eps)
    actual, skip = (t.cpu() for t in outputs)
    assert not skip[::8].count_nonzero()
    torch.testing.assert_close(skip, summed.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(actual, expected.cpu(), atol=0.02, rtol=0.01)


@pytest.mark.parametrize("rows", [1, 8, 9, 16, 32, 128])
@pytest.mark.parametrize("packed", [True, False])
@torch.inference_mode()
def test_dmtp_conv_add_rms_norm(fused, rows, packed):
    inputs = _inputs(rows, packed, 31)
    before = [t.cpu() for t in inputs]
    outputs = fused(*inputs, 1e-6)
    for tensor, original in zip(inputs, before):
        torch.testing.assert_close(tensor.cpu(), original, atol=0, rtol=0)
    _compare(outputs, inputs, 1e-6)


@torch.inference_mode()
def test_dmtp_conv_add_rms_norm_replay(fused):
    inputs = _inputs(16, False, 41)
    fused(*inputs, 1e-5)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fused(*inputs, 1e-5)
    for seed in (42, 43):
        for dst, src in zip(inputs, _inputs(16, False, seed)):
            dst.copy_(src)
        graph.replay()
        _compare(outputs, inputs, 1e-5)
