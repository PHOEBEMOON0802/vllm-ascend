# SPDX-License-Identifier: Apache-2.0
"""Weights used by the standalone hidden-only T1 residual draft export."""

import json
from collections import defaultdict
from collections.abc import Iterator

import torch
from safetensors import safe_open
from torch import nn
from transformers.utils import cached_file


def _gather_window_rows(cache: torch.Tensor, pages: torch.Tensor, lane: torch.Tensor) -> torch.Tensor:
    """Gather token rows without making a contiguous copy of the full paged cache."""
    num_pages, page_size, heads, dim = cache.shape
    row_size = heads * dim
    page_stride = cache.stride(0)
    if cache.stride()[1:] == (row_size, dim, 1) and page_stride >= page_size * row_size and page_stride % row_size == 0:
        # K/V can share interleaved or padded physical pages. Start at this
        # component's storage offset and skip the gaps using the real page pitch.
        pitch = page_stride // row_size
        rows = cache.as_strided(
            ((num_pages - 1) * pitch + page_size, heads, dim),
            (row_size, dim, 1),
        )
        indices = (pages * pitch + lane).flatten()
        return rows.index_select(0, indices).view(*pages.shape, heads, dim)
    # Head-first caches transposed to token order need not have dense token rows.
    return cache[pages, lane]


def anchor_window_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    anchors: torch.Tensor,
    key_pages: torch.Tensor,
    value_pages: torch.Tensor,
    block_tables: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """GQA over [anchor-window, anchor) and the whole live draft block, for each request.

    Q/K/V are [requests, slots, heads, dim]; pages are [pages, page_size, kv_heads, dim].
    The block K/V comes directly from this layer, while prior positions use verifier-derived K/V.
    """
    _, slots, q_heads, dim = query.shape
    kv_heads = key.shape[2]
    page_size = key_pages.shape[1]
    span = min(window, block_tables.shape[1] * page_size)
    offsets = torch.arange(-span, 0, device=query.device)
    # Bound temporary gathered K/V storage per layer, independently of serving batch size.
    chunk_size = max(1, (32 * 1024**2) // (2 * max(span, 1) * kv_heads * dim * key.element_size()))
    outputs = []
    for start in range(0, query.shape[0], chunk_size):
        batch = slice(start, start + chunk_size)
        pos = anchors[batch, None] + offsets
        columns = pos.clamp_min(0) // page_size
        table = block_tables[batch]
        pages = table.gather(1, columns.clamp_max(table.shape[1] - 1).long()).long()
        valid = (pos >= 0) & (columns < table.shape[1]) & (pages > 0)
        pages = pages.masked_fill(~valid, 0)
        lane = pos.remainder(page_size).long()
        invalid = ~valid[..., None, None]
        # Page zero is a sentinel; masked K/V must be finite before SDPA.
        context_keys = _gather_window_rows(key_pages, pages, lane).masked_fill_(invalid, 0)
        context_values = _gather_window_rows(value_pages, pages, lane).masked_fill_(invalid, 0)
        keys = torch.cat((context_keys, key[batch]), dim=1).transpose(1, 2)
        values = torch.cat((context_values, value[batch]), dim=1).transpose(1, 2)
        # Fold the grouped query heads into the query length so KV is never repeated.
        grouped = query[batch].reshape(-1, slots, kv_heads, q_heads // kv_heads, dim)
        grouped = grouped.transpose(1, 2).flatten(2, 3)
        mask = nn.functional.pad(valid, (0, slots), value=True)[:, None, None, :]
        output = nn.functional.scaled_dot_product_attention(grouped, keys, values, attn_mask=mask)
        outputs.append(
            output.unflatten(2, (slots, q_heads // kv_heads)).transpose(1, 2).reshape(-1, slots, q_heads, dim)
        )
    return torch.cat(outputs)


def uses_linear_t1(config) -> bool:
    """Validate the residual architecture independently of the native MTP input."""
    dc = config.dflash_config
    if not (dc.get("mtp_hidden_only") and dc.get("mtp_t1_residual")):
        raise ValueError("Expected a hidden-only T1 residual draft")
    kind = dc.get("mtp_t1_residual_type")
    activation = dc.get("mtp_prefix_activation", "silu")
    if config.architectures == ["DFlash2T1LowRankResidualDraftModel"]:
        if kind != "low_rank_linear" or activation != "none":
            raise ValueError("Linear DMTP requires low_rank_linear and mtp_prefix_activation='none'")
        if (
            dc.get("known_prefix_tokens") != 2
            or dc.get("mtp_t1_input_slot") != 1
            or dc.get("mtp_prefix_injection") != "add_to_t1_input_embedding"
            or dc.get("context_kv_boundary") != "strictly_before_anchor"
            or dc.get("block_attention", "bidirectional") != "bidirectional"
        ):
            raise ValueError("Linear DMTP requires a bidirectional [anchor, T1, masks] draft block")
        return True
    if config.architectures != ["DFlash2T1ResidualDraftModel"] or kind is not None or activation != "silu":
        raise ValueError("Expected a legacy RMS/SiLU or a low_rank_linear DMTP draft")
    return False


def uses_post_norm_t1(config, *, linear: bool) -> bool:
    """Old exports imply their native input convention from the architecture."""
    mode = config.dflash_config.get("mtp_input_mode", "vllm" if linear else "legacy")
    if mode not in ("legacy", "vllm"):
        raise ValueError(f"Unsupported DMTP mtp_input_mode={mode!r}")
    return mode == "vllm"


class T1HiddenResidual(nn.Module):
    def __init__(self, hidden_size: int, rank: int, eps: float, dtype: torch.dtype, *, linear: bool = False):
        super().__init__()
        self.eps = eps
        self.down = nn.Linear(hidden_size, rank, bias=False, dtype=dtype)
        self.act = nn.Identity() if linear else nn.SiLU()
        self.up = nn.Linear(rank, hidden_size, bias=False, dtype=dtype)

    def forward(self, token_embedding: torch.Tensor, mtp_hidden: torch.Tensor) -> torch.Tensor:
        hidden = mtp_hidden.float()
        hidden = hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + self.eps)
        return token_embedding + self.up(self.act(self.down(hidden.to(token_embedding.dtype))))


def target_mtp_weights(model: str, revision: str | None, cache_dir: str | None) -> Iterator[tuple[str, torch.Tensor]]:
    """Read only the native MTP tensors on CPU, retaining the target checkpoint's HF names."""
    location = dict(revision=revision, cache_dir=cache_dir)
    index = cached_file(model, "model.safetensors.index.json", _raise_exceptions_for_missing_entries=False, **location)
    files: dict[str, list[str]] = defaultdict(list)
    if index is not None:
        with open(index, encoding="utf-8") as handle:
            for name, filename in json.load(handle)["weight_map"].items():
                if name.startswith("mtp."):
                    files[filename].append(name)
    else:
        files["model.safetensors"] = []

    found = False
    for filename, names in files.items():
        path = cached_file(model, filename, **location)
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in names or sorted(k for k in shard.keys() if k.startswith("mtp.")):  # noqa: SIM118
                found = True
                yield name.removeprefix("mtp."), shard.get_tensor(name)
    if not found:
        raise ValueError(f"T1 residual draft requires native mtp.* weights in the target checkpoint {model}")
