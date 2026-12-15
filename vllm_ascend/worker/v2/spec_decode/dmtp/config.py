# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for Ascend from vllm-project/vllm#71185 (b5398a98fa).
"""DMTP: native MTP proposes T1, a DFlash2 block drafter proposes T2..T7.

Enable with `--speculative-config '{"method": "dmtp", "model": <DMTP draft>,
"num_speculative_tokens": 7}'`. This module must not import the speculator.
"""

from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

DMTP_ARCHITECTURES = (
    "DFlash2T1ResidualDraftModel",
    "DFlash2T1LowRankResidualDraftModel",
)
# One native MTP proposal plus six DFlash2 proposals, drafted as [A, T1, MASK x 6].
DMTP_NUM_SPECULATIVE_TOKENS = 7
DMTP_BLOCK_SIZE = DMTP_NUM_SPECULATIVE_TOKENS + 1

# The draft layout this implementation follows (see qwen3_dmtp.py).
_REQUIRED_LAYOUT = {
    "block_size": DMTP_BLOCK_SIZE,
    "known_prefix_tokens": 2,
    "mtp_t1_residual": True,
    "mtp_t1_input_slot": 1,
    "mtp_proposal_token_count": 1,
    "dflash_proposal_token_count": 6,
    "context_kv_boundary": "strictly_before_anchor",
    "mtp_prefix_injection": "add_to_t1_input_embedding",
}
# Only checked when the export sets them: the Qwen3.6 export states the block
# attention explicitly, the Qwen3.8 one leaves it to the draft's layer types.
_OPTIONAL_LAYOUT = {
    "block_attention": ("bidirectional",),
}


class DMTPSpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = "vllm_ascend.worker.v2.spec_decode.dmtp.speculator.AscendDMTPSpeculator"
    supports_watermarking = False
    # The native layer's KV at position i reads the token at i + 1, so a block's
    # cache entry is only valid if that token matches. Covering it in the block
    # hash keeps prefix caching correct without recomputing the boundary row.
    draft_kv_depends_on_lookahead = True

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        super().adapt_draft_model_config(spec)
        hf_config = spec.draft_model_config.hf_config
        # The export keeps rope_theta / partial_rotary_factor at the top level;
        # get_rope reads them from rope_parameters.
        rope = dict(getattr(hf_config, "rope_parameters", None) or {})
        rope.setdefault("rope_type", "default")
        rope["rope_theta"] = float(getattr(hf_config, "rope_theta", None) or rope.get("rope_theta", 1e7))
        rope["partial_rotary_factor"] = float(
            getattr(hf_config, "partial_rotary_factor", None)
            or hf_config.dflash_config.get("partial_rotary_factor", 1.0)
        )
        hf_config.rope_parameters = rope

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        super().apply_options(spec)
        draft = spec.draft_model_config
        if draft is None or not any(arch in draft.architectures for arch in DMTP_ARCHITECTURES):
            raise ValueError(f"method='dmtp' requires a {' or '.join(DMTP_ARCHITECTURES)} draft.")
        if spec.num_speculative_tokens != DMTP_NUM_SPECULATIVE_TOKENS:
            raise ValueError(
                "DMTP requires num_speculative_tokens=7 (one native MTP proposal and six DFlash2 proposals)."
            )
        if spec.draft_sample_method != "greedy":
            raise ValueError("DMTP currently supports draft_sample_method='greedy'.")
        if spec.enable_adaptive_verification:
            raise ValueError("DMTP does not support adaptive verification.")
        parallel = spec.target_parallel_config
        if parallel.pipeline_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
            raise ValueError("Ascend DMTP requires PP=1 and PCP=1.")
        if spec.draft_tensor_parallel_size not in (None, parallel.tensor_parallel_size):
            raise ValueError("Ascend DMTP shares target embeddings and requires matching target and draft TP.")
        # vLLM 0.34 has no context-only prefill mode.
        if getattr(spec, "prefill_context_kv_only", False) or spec.num_speculative_tokens_per_batch_size:
            raise ValueError("DMTP requires complete fixed-width proposals.")
        layout = draft.hf_config.dflash_config
        if "DFlash2T1LowRankResidualDraftModel" in draft.architectures:
            if layout.get("mtp_t1_residual_type") != "low_rank_linear" or layout.get("mtp_prefix_activation") != "none":
                raise ValueError("The Qwen3.8 linear draft requires low_rank_linear and mtp_prefix_activation='none'.")
        elif layout.get("mtp_prefix_activation", "silu") != "silu":
            raise ValueError("The Qwen3.6 residual draft requires SiLU.")
        for name, expected in _REQUIRED_LAYOUT.items():
            if layout.get(name) != expected:
                raise ValueError(
                    f"Unsupported DMTP checkpoint: expected dflash_config.{name}="
                    f"{expected!r}, got {layout.get(name)!r}."
                )
        for name, allowed in _OPTIONAL_LAYOUT.items():
            if layout.get(name) is not None and layout[name] not in allowed:
                raise ValueError(
                    f"Unsupported DMTP checkpoint: expected dflash_config.{name} in {allowed!r}, got {layout[name]!r}."
                )
        target = spec.target_model_config.hf_text_config
        if (
            not str(target.model_type).startswith("qwen3_5")
            or getattr(target, "mtp_num_hidden_layers", 0) < 1
            or getattr(target, "mtp_use_dedicated_embeddings", False)
        ):
            raise ValueError(
                "DMTP requires a Qwen3.5/3.6 target with a native MTP layer that shares the target embeddings."
            )
        if spec.target_model_config.quantization or draft.quantization:
            raise ValueError("DMTP currently requires unquantized weights.")
