# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""D-MTP2 draft model for the Ascend MRV2 model runner.

Port of the upstream reference implementation (vLLM ``qwen3_dmtp2``): the
DFlash2 trunk (grouped convolutions + candidate selector) plus a frozen
first-token path. The verifier's native MTP block proposes T1 each round and a
residual fusion folds the MTP hidden into T1's slot embedding. DMTP2DraftModel
projects the normalized token and MTP states together. DFlash2T1ResidualDraftModel
adds a low-rank SiLU projection of the normalized MTP state to the token.

The draft block is ``[anchor, T1, MASK x (B-2)]``: slot 0 is the bonus token,
slot 1 carries T1 (proposed by the frozen MTP block before the DFlash2 pass),
slots 2+ are drafted by DFlash2 with the selector walk seeded by T1 as the
first predecessor.

Unlike the earlier hand-rolled attempt, the MTP block is vLLM's own
``Qwen3_5MultiTokenPredictor`` -- the same module the verifier's native MTP
uses -- so it carries the real pre-fc norms, the MoE decoder layer, its own
causal KV cache group, and can run through the regular attention metadata.
"""

import logging
from collections.abc import Iterable
from copy import copy

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.utils import maybe_prefix

from vllm_ascend.models.dmtp2_residual import T1HiddenResidual, anchor_window_attention, target_mtp_weights
from vllm_ascend.models.qwen3_dflash2 import (
    DFlash2Qwen3DecoderLayer,
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
)

__all__ = ["DMTP2Qwen3ForCausalLM", "DMTP2Qwen3Model", "MTPTokenFusion"]

logger = logging.getLogger(__name__)

# Speculators checkpoints store the frozen MTP block under mtp_layers.0.* with
# training-side module names; Qwen3.5's MTP predictor uses the original HF
# names. (Inverse of speculators' MTPConverter remap.)
_MTP_EXACT_REMAP: dict[str, str] = {
    "mtp_layers.0.input_proj.weight": "fc.weight",
    "mtp_layers.0.final_layernorm.weight": "norm.weight",
}
_MTP_PREFIX_REMAP: list[tuple[str, str]] = [
    ("mtp_layers.0.hidden_layernorm.", "pre_fc_norm_hidden."),
    ("mtp_layers.0.token_layernorm.", "pre_fc_norm_embedding."),
    ("mtp_layers.0.", "layers.0."),
]

_SUPPORTED_MTP_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"})


class MTPTokenFusion(nn.Module):
    """Zero-initialized residual fusion of T1's embedding with its MTP hidden.

    Mirrors speculators' ``MTPTokenFusion``; registered as ``fusion`` so the
    checkpoint's ``fusion.*`` tensors load through the DFlash weight loader
    unchanged.
    """

    def __init__(
        self,
        hidden_size: int,
        rms_norm_eps: float,
        params_dtype: torch.dtype,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.emb_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mtp_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.fusion_proj = ReplicatedLinear(
            2 * hidden_size,
            hidden_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "fusion_proj"),
            return_bias=False,
        )

    def forward(
        self,
        token_embedding: torch.Tensor,  # [..., hidden_size]
        mtp_hidden: torch.Tensor,  # [..., hidden_size]
    ) -> torch.Tensor:
        fused = torch.cat(
            [
                self.emb_norm(token_embedding),
                self.mtp_norm(mtp_hidden.to(token_embedding.dtype)),
            ],
            dim=-1,
        )
        return token_embedding + self.fusion_proj(fused)


class T1ResidualDecoderLayer(DFlash2Qwen3DecoderLayer):
    """All slots in the standalone draft see the same context window."""

    def __init__(self, vllm_config, *, config, layer_idx, **kwargs):
        self.window = config.dflash_config["draft_layer_context_windows"][layer_idx]
        self.slots = config.dflash_config["block_size"]
        # Reserve enough pages for the oldest visible prefix even at the last
        # proposal slot. The exact window is applied at the anchor below.
        layer_config = copy(config)
        # Absolute positions in the draft use the serving position space even
        # when only a short sliding window is attended. Keep scaled RoPE's
        # original frequency parameters; its cache may already include scaling.
        max_model_len = vllm_config.model_config.max_model_len
        rope_parameters = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        if rope_parameters.get("rope_type", rope_parameters.get("type", "default")) == "default":
            layer_config.max_position_embeddings = max(config.max_position_embeddings, max_model_len)
        layer_config.dflash_config = dict(config.dflash_config, use_swa=True, swa_window_size=self.window + self.slots)
        super().__init__(vllm_config, config=layer_config, layer_idx=layer_idx, **kwargs)
        cache_len = self.self_attn.rotary_emb.cos_sin_cache.shape[0]
        if cache_len < max_model_len:
            raise ValueError(
                f"T1 residual draft RoPE cache has {cache_len} positions; serving requires {max_model_len}"
            )

    def attend(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        attention = self.self_attn
        layer = attention.attn
        metadata = get_forward_context().attn_metadata
        if metadata is None:  # memory profiling before pages have been allocated
            return super().attend(positions, hidden_states)
        tables = metadata[layer.layer_name].block_tables
        tokens = hidden_states.shape[0]
        # A graph-padded tail need not contain a full request.
        requests = min(tokens // self.slots, tables.shape[0])
        active = requests * self.slots
        if active == 0:
            return torch.zeros_like(hidden_states)
        qkv, _ = attention.qkv_proj(hidden_states[:active])
        q, k, v = qkv.split((attention.q_size, attention.kv_size, attention.kv_size), dim=-1)
        dim = attention.head_dim
        q = attention.q_norm(q.reshape(active, -1, dim)).flatten(1)
        k = attention.k_norm(k.reshape(active, -1, dim)).flatten(1)
        q, k = attention.rotary_emb(positions[:active], q, k)
        key_pages, value_pages = layer.kv_cache
        if key_pages.dtype != k.dtype or value_pages.dtype != v.dtype:
            raise ValueError("T1 residual window attention requires unquantized draft KV matching the draft dtype")
        if getattr(layer.impl, "use_bnsd_kv_cache", False):
            key_pages, value_pages = key_pages.transpose(1, 2), value_pages.transpose(1, 2)
        rows = (requests, self.slots, -1, dim)
        output = anchor_window_attention(
            q.reshape(rows),
            k.reshape(rows),
            v.reshape(rows),
            positions[: active : self.slots],
            key_pages,
            value_pages,
            tables[:requests],
            self.window,
        )
        output, _ = attention.o_proj(output.reshape(active, attention.q_size))
        return nn.functional.pad(output, (0, 0, 0, tokens - active))


class DMTP2Qwen3Model(DFlash2Qwen3Model):
    """DFlash2 draft trunk that also owns the T1 fusion module."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        residual_export = (
            "DFlash2T1ResidualDraftModel" in vllm_config.speculative_config.draft_model_config.architectures
        )
        if residual_export:
            parallel = vllm_config.parallel_config
            if parallel.prefill_context_parallel_size > 1 or parallel.decode_context_parallel_size > 1:
                raise NotImplementedError("T1 residual window attention requires local context pages (PCP=DCP=1)")
            self.decoder_layer_cls = T1ResidualDecoderLayer
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        dc = self.config.dflash_config
        if residual_export:
            if not (dc.get("mtp_hidden_only") and dc.get("mtp_t1_residual") and dc.get("mtp_t1_residual_type") is None):
                raise ValueError("Expected a hidden-only RMS/SiLU T1 residual draft")
            if dc["block_size"] != 1 + vllm_config.speculative_config.num_speculative_tokens:
                raise ValueError(f"Set num_speculative_tokens to {dc['block_size'] - 1} for this T1 residual draft")
            if self.config.hidden_norm_zero_centered_gamma:
                self.hidden_norm = GemmaRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
            self.mtp_prefix_conditioner = T1HiddenResidual(
                self.config.hidden_size, dc["mtp_prefix_rank"], dc["mtp_prefix_eps"], vllm_config.model_config.dtype
            )
        else:
            self.fusion = MTPTokenFusion(
                hidden_size=self.config.hidden_size,
                rms_norm_eps=self.config.rms_norm_eps,
                params_dtype=vllm_config.model_config.dtype,
                prefix=maybe_prefix(prefix, "fusion"),
            )

    def _build_fused_kv_buffers(self):
        super()._build_fused_kv_buffers()
        if isinstance(self.hidden_norm, GemmaRMSNorm):
            # The upstream fused path takes an ordinary gain; the Ascend path
            # calls hidden_norm directly and keeps its zero-centered parameter.
            weight = self.hidden_norm.weight
            self._hidden_norm_weight = (1 + weight.detach().float()).to(weight.dtype)


class DMTP2Qwen3ForCausalLM(DFlash2Qwen3ForCausalLM):
    """D-MTP2 draft model: DFlash2 trunk + frozen-MTP first token."""

    model_cls = DMTP2Qwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # ``vllm_config.model_config`` is still the TARGET's config here: the
        # draft loader only swaps the attention/cache settings, so the frozen
        # MTP block is built from the verifier architecture the draft was
        # trained against.
        target_text_config = vllm_config.model_config.hf_text_config
        self.residual_export = hasattr(self.model, "mtp_prefix_conditioner")
        if self.residual_export:
            self.has_own_embed_tokens = False
            target_config = vllm_config.speculative_config.target_model_config
            self.mtp_source = (target_config.model, target_config.revision, vllm_config.load_config.download_dir)
            if (self.config.hidden_size, self.config.num_target_layers, self.config.vocab_size) != (
                target_text_config.hidden_size,
                target_text_config.num_hidden_layers,
                target_text_config.vocab_size,
            ):
                raise ValueError("T1 residual draft hidden size, target depth or vocabulary differs from the target")
        if target_text_config.model_type not in _SUPPORTED_MTP_MODEL_TYPES:
            raise NotImplementedError(
                "D-MTP2 builds its frozen MTP block from Qwen3.5-family "
                f"targets; got model_type={target_text_config.model_type!r}."
            )
        mtp_hidden = getattr(self.config, "dflash_config", {}).get("mtp_hidden_size")
        if mtp_hidden is not None and mtp_hidden != target_text_config.hidden_size:
            raise ValueError(
                "The draft's frozen MTP block was trained with hidden_size="
                f"{mtp_hidden} but the target has {target_text_config.hidden_size}; "
                "the target must be the verifier the draft was trained against."
            )

        from vllm.compilation.backends import set_model_tag
        from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor

        with set_model_tag("dmtp2_mtp"):
            self.mtp = Qwen3_5MultiTokenPredictor(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "mtp"))
        self.mtp.requires_grad_(False)
        assert self.draft_id_to_target_id is None, "D-MTP2 requires draft_vocab_size == the target vocab size."

    # -- frozen MTP pass -------------------------------------------------

    def mtp_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """One frozen-MTP pass over the (shifted) target batch.

        Row t carries ``(h_t, emb(x_{t+1}))`` and its output predicts
        ``x_{t+2}``; the last valid row of each request is the hidden that
        proposes T1. Running the whole batch also keeps the MTP KV in sync.

        The token side is embedded with the draft trunk's embedding (= the
        frozen verifier embedding, which the checkpoint ships as the trunk's
        ``embed_tokens.weight``), NOT ``self.mtp``'s own embedding parameter:
        the draft checkpoint has no key for the MTP block's embed_tokens, so
        relying on it would feed an all-zero token half into the MTP. The raw
        ``embed_tokens`` (not ``embed_input_ids``) matches training, which feeds
        the MTP the plain embedding without the DFlash2 input scale.
        """
        return self.mtp(
            input_ids,
            positions,
            hidden_states,
            inputs_embeds=self.model.embed_tokens(input_ids),
        )

    def compute_t1_logits(self, mtp_hidden: torch.Tensor) -> torch.Tensor:
        # The MTP block shares the verifier LM head, which the DFlash loader
        # already shares into self.lm_head.
        return self.logits_processor(self.lm_head, mtp_hidden)

    def fuse_t1_embedding(self, t1_embedding: torch.Tensor, mtp_hidden: torch.Tensor) -> torch.Tensor:
        if self.residual_export:
            return self.model.mtp_prefix_conditioner(t1_embedding, mtp_hidden)
        return self.model.fusion(t1_embedding, mtp_hidden)

    # -- draft attention / KV wiring -------------------------------------

    def _mtp_attn_layer_names(self) -> list[str]:
        from vllm.model_executor.layers.attention import Attention

        names = [module.layer_name for module in self.mtp.modules() if isinstance(module, Attention)]
        assert names, "The frozen MTP block registered no attention layers."
        return names

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        # The MTP layers come LAST so the context-KV slot lists built from this
        # order still index the DFlash2 layers 0..L-1.
        return super().get_draft_kv_cache_layer_names() + self._mtp_attn_layer_names()

    def get_draft_attn_causal(self) -> list[bool]:
        causal = super().get_draft_attn_causal()
        causal.extend(True for _ in self._mtp_attn_layer_names())
        return causal

    # -- weights ----------------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        trunk_weights: list[tuple[str, torch.Tensor]] = []
        mtp_weights: list[tuple[str, torch.Tensor]] = []
        ckpt_keys: set[str] = set()
        for name, weight in weights:
            ckpt_keys.add(name)
            if name.startswith("mtp_layers."):
                mtp_weights.append((self._remap_mtp_key(name), weight))
            else:
                # fusion.* flows through the parent loader as model.fusion.*.
                trunk_weights.append((name, weight))
        if self.residual_export:
            required = {"mtp_prefix_conditioner.down.weight", "mtp_prefix_conditioner.up.weight", "hidden_norm.weight"}
            if missing := required - ckpt_keys:
                raise ValueError(f"T1 residual draft is missing weights: {sorted(missing)}")
            if mtp_weights:
                raise ValueError("Standalone T1 residual draft must use the target's native MTP weights")
            loaded = self.mtp.load_weights(target_mtp_weights(*self.mtp_source))
            expected = {name for name, _ in self.mtp.named_parameters() if not name.startswith("embed_tokens.")}
            if missing := expected - loaded:
                raise ValueError(f"Incomplete native MTP in target {self.mtp_source[0]}: {sorted(missing)}")
        elif mtp_weights:
            self.mtp.load_weights(mtp_weights)
        super().load_weights(trunk_weights)
        if not self.residual_export:
            self._audit_critical_weights(ckpt_keys)

    def _audit_critical_weights(self, ckpt_keys: set[str]) -> None:
        """Log whether the DMTP2-critical modules were actually loaded.

        The trunk loader raises on unexpected checkpoint keys but stays silent
        when a module parameter has NO matching checkpoint key -- it simply
        keeps its init value, which for a zero-initialized parameter is
        invisible at runtime (e.g. an unloaded fusion residual degrades slot 1
        to the bare T1 embedding). The MTP block's own embed_tokens is the
        known exception: the draft checkpoint has no key for it, and
        ``mtp_forward`` passes the trunk embedding via ``inputs_embeds``, so the
        parameter being zero is expected and harmless.
        """
        groups = {
            "fusion": self.model.fusion,
            "candidate_selector": getattr(self.model, "candidate_selector", None),
            "draft_embed": getattr(self.model, "embed_tokens", None),
            "mtp": self.mtp,
        }
        for group_name, module in groups.items():
            if module is None:
                logger.warning("DMTP2 weight audit: no %s module", group_name)
                continue
            total = zero = 0
            for pname, param in module.named_parameters():
                total += 1
                if torch.count_nonzero(param).item() != 0:
                    continue
                zero += 1
                if group_name == "mtp" and pname.startswith("embed_tokens"):
                    logger.info(
                        "DMTP2 weight audit: mtp.%s is all-zero (expected: the "
                        "MTP token side embeds via the trunk embedding, passed "
                        "as inputs_embeds).",
                        pname,
                    )
                    continue
                logger.warning(
                    "DMTP2 weight audit: %s.%s is ALL-ZERO after loading "
                    "(shape=%s) -- no matching checkpoint key, the parameter "
                    "keeps its initialization.",
                    group_name,
                    pname,
                    tuple(param.shape),
                )
            logger.info(
                "DMTP2 weight audit: %s: %d params, %d all-zero",
                group_name,
                total,
                zero,
            )
        # Which checkpoint keys exist for each critical prefix (catches a
        # missing/renamed export on the training side).
        for prefix in ("fusion.", "candidate_selector.", "mtp_layers."):
            matched = sorted(k for k in ckpt_keys if k.startswith(prefix))
            if matched:
                logger.info(
                    "DMTP2 weight audit: checkpoint has %d %s* keys: %s",
                    len(matched),
                    prefix,
                    matched[:8],
                )
            else:
                logger.warning(
                    "DMTP2 weight audit: checkpoint has NO %s* keys -- the "
                    "corresponding module keeps its initialization.",
                    prefix,
                )

    @staticmethod
    def _remap_mtp_key(name: str) -> str:
        if name in _MTP_EXACT_REMAP:
            return _MTP_EXACT_REMAP[name]
        for src, dst in _MTP_PREFIX_REMAP:
            if name.startswith(src):
                return dst + name[len(src) :]
        return name


EntryClass = DMTP2Qwen3ForCausalLM
