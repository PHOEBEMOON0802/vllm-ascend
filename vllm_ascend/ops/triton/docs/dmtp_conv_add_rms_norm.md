# DMTP grouped convolution finish, residual add and RMSNorm

## Description

Enable `draft_fuse_conv_add_rms_norm` in `--additional-config` to use
`vllm_ascend/ops/triton/linearnorm/dmtp_conv_add_rms_norm.py` in the DMTP residual draft.
The default is false. This switch is independent of draft Q/K fusion and T1 local argmax.

One Triton program computes one row. For row i and channel c, use group g = floor(c / 16).
Each coefficient is base[t, c] + delta[i, t, g]. Multiply tap 0 by x[i, c].
When i % 8 is nonzero, add tap 1 times x[i - 1, c]. Both coefficients belong to row i.
Round the convolution to BF16 before the residual addition. Round the sum to BF16 and return
it as the updated residual. Compute the row mean square in FP32 and normalize by the
square root of the mean square plus eps. Round to BF16 before scaling by weight.

## Parameters

All tensors are BF16 on the same NPU. Inputs are read-only.

| Parameter | Shape | Layout or meaning |
| --- | --- | --- |
| x | [N, 2048] | Contiguous attention or MLP output |
| delta | [N, 2, 128] | Finish coefficients, strides (512, 128, 1) or (256, 128, 1) |
| base | [2, 2048] | Contiguous finish kernel, side 1 |
| residual | [N, 2048] | Contiguous residual input |
| weight | [2048] | Contiguous RMSNorm scale |
| eps | scalar | Float from the destination norm |

The two fresh outputs are normalized hidden states and the updated residual, both [N, 2048].

## Constraints

Requires A2/A3, Triton, enabled Ascend custom ops, N <= 65536, eight slots, group size 16,
two taps and ordinary bias-free RMSNorm. Row zero starts a new request.
Unsupported configurations or layouts retain the existing operations. The logs contain
`DMTP2 using fused Conv Finish` on dispatch and `DMTP2 falling back to separate Conv Finish`
on fallback. Check both messages when comparing runs.

## Origin and Differences

The reference is vLLM DFlash2 grouped convolution followed by Ascend AddRmsNormBias.
Attention uses the post-attention norm. The MLP uses the next layer's input norm or
the final trunk norm. The first input norm stays separate. The kernel avoids materializing
the convolution result and inverse RMS in global memory. Reduction order may affect BF16
rounding. Compare draft acceptance as well as throughput.

## Test Cases

Run on the target device from the repository root. The operator tests cover both strides,
request boundaries, partial blocks, input preservation and graph replay with new values.
The model comparison requires DMTP_TARGET and DMTP_DRAFT pointing to a compatible verifier
and draft. Set DMTP_TP to the verifier tensor parallel size.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dmtp_conv_add_rms_norm.py
pytest -q tests/e2e/models/test_dmtp2_residual_graph.py -k conv-norm
```
