# SPDX-License-Identifier: Apache-2.0
"""Tensor operations used by the Qwen4 HC DMTP export."""

import torch
from torch import nn
from torch.nn import functional as F


class LowRankT1Residual(nn.Module):
    def __init__(self, hidden_size, rank, eps):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.down_proj = nn.Linear(hidden_size, rank, bias=False)
        self.proj = nn.Linear(rank, hidden_size, bias=False)

    def forward(self, embedding, hidden):
        return embedding + self.proj(self.down_proj(self.norm(hidden)))


class HyperConnection(nn.Module):
    """Mix normalized branches and inject a block output into the original residual."""

    def __init__(self, size, branches, rank, eps, *, inject=True):
        super().__init__()
        width = size * branches
        self.branches = branches
        self.size = size
        self.eps = eps
        self.hc_norm = nn.RMSNorm(width, eps=eps)
        self.input_mix_weight_down = nn.Linear(width, rank, bias=False)
        self.input_mix_weight_up = nn.Linear(rank, width, bias=False)
        self.block_inject_weight = nn.Linear(width, branches, bias=False) if inject else None

    def mix(self, states):
        x = states.unflatten(-1, (self.branches, self.size)).float()
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        normed = (x.flatten(-2) * (1 + self.hc_norm.weight.float())).to(states.dtype)
        gate = self.input_mix_weight_up(F.silu(self.input_mix_weight_down(normed) / self.branches)).sigmoid()
        mixed = (gate * normed).unflatten(-1, (self.branches, self.size)).mean(dim=-2)
        return mixed, normed

    def combine(self, states, normed, output):
        inject = 2 * (self.block_inject_weight(normed) / self.branches).sigmoid()
        return states + (output.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


def set_dmtp_query_tokens(block_ids, t1, mask_ids):
    """Populate the seven queries after the accepted anchor, per request."""
    block_ids[:, 1] = t1
    block_ids[:, 2:] = mask_ids


def tail_hidden_states(output, num_reqs):
    """Query rows 1 through 6 predict T2 through T7. Row 7 is unscored."""
    return output[: num_reqs * 8].reshape(num_reqs, 8, -1)[:, 1:7]
