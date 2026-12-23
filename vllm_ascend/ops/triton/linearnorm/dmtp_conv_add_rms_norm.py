# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DMTP two-tap convolution epilogue for eight-slot, 2048-wide BF16 drafts."""

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _dmtp_conv_add_rms_norm_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    residual_out_ptr,
    eps,
    DELTA_ROW_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One vector program owns a whole row, including the RMS reduction.
    row = tl.program_id(0)
    channels = tl.arange(0, WIDTH)
    groups = tl.arange(0, WIDTH // GROUP_SIZE)
    offsets = row * WIDTH + channels
    delta = delta_ptr + row * DELTA_ROW_STRIDE + groups
    x = tl.load(x_ptr + offsets).to(tl.float32)
    base = tl.load(base_ptr + channels).to(tl.float32)
    current = tl.load(delta).to(tl.float32)
    coeff = tl.reshape(base, (WIDTH // GROUP_SIZE, GROUP_SIZE)) + current[:, None]
    conv = x * tl.reshape(coeff, (WIDTH,))
    # Tap 1 uses the previous input but the *current* row's coefficients.
    # Never access another request, even if its last row contains NaNs.
    if row % BLOCK_SIZE != 0:
        prev = tl.load(x_ptr + offsets - WIDTH).to(tl.float32)
        base_prev = tl.load(base_ptr + WIDTH + channels).to(tl.float32)
        lag = tl.load(delta + WIDTH // GROUP_SIZE).to(tl.float32)
        coeff_prev = tl.reshape(base_prev, (WIDTH // GROUP_SIZE, GROUP_SIZE)) + lag[:, None]
        conv += prev * tl.reshape(coeff_prev, (WIDTH,))

    # Preserve the BF16 store boundaries of Finish and A2/A3 AddRmsNormBias.
    residual = tl.load(residual_ptr + offsets).to(tl.float32)
    summed = (conv.to(tl.bfloat16).to(tl.float32) + residual).to(tl.bfloat16)
    tl.store(residual_out_ptr + offsets, summed)
    values = tl.reshape(summed.to(tl.float32), (1, WIDTH))
    variance = tl.sum(values * values, axis=1) / WIDTH
    normed = (values * tl.rsqrt(variance + eps)[:, None]).to(tl.bfloat16)
    weight = tl.load(weight_ptr + channels).to(tl.float32)
    result = tl.reshape(normed, (WIDTH,)).to(tl.float32) * weight
    tl.store(out_ptr + offsets, result.to(tl.bfloat16))


def supports_dmtp_conv_add_rms_norm(x, delta, base, residual, weight):
    """Check layout without reading device values. Prepare returns a strided finish slice."""
    return (
        x.ndim == 2
        and x.shape[1] == 2048
        and x.shape[0] <= 65536
        and x.is_contiguous()
        and residual.shape == x.shape
        and residual.is_contiguous()
        and base.shape == (2, 2048)
        and base.is_contiguous()
        and weight.shape == (2048,)
        and weight.is_contiguous()
        and delta.shape == (x.shape[0], 2, 128)
        and delta.stride() in ((512, 128, 1), (256, 128, 1))
        and all(t.dtype == torch.bfloat16 and t.device == x.device for t in (x, delta, base, residual, weight))
    )


def _empty_outputs(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


def _launch(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if not supports_dmtp_conv_add_rms_norm(x, delta, base, residual, weight):
        raise ValueError("Expected packed BF16 DMTP rows, two taps, group size 16 and width 2048")
    out, residual_out = _empty_outputs(x, delta, base, residual, weight, eps)
    if x.shape[0]:
        _dmtp_conv_add_rms_norm_kernel[(x.shape[0],)](
            x,
            delta,
            base,
            residual,
            weight,
            out,
            residual_out,
            eps,
            DELTA_ROW_STRIDE=delta.stride(0),
            WIDTH=2048,
            GROUP_SIZE=16,
            BLOCK_SIZE=8,
        )
    return out, residual_out


direct_register_custom_op(
    op_name="dmtp_conv_add_rms_norm",
    op_func=_launch,
    fake_impl=_empty_outputs,
    mutates_args=[],
    dispatch_key="PrivateUse1",
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def dmtp_conv_add_rms_norm(
    x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized hidden states and updated residual in separate fresh buffers."""
    return torch.ops.vllm.dmtp_conv_add_rms_norm(x, delta, base, residual, weight, eps)
