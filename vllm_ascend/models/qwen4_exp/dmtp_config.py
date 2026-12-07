# SPDX-License-Identifier: Apache-2.0
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

QWEN4_DMTP_SPECULATOR = "vllm_ascend.worker.v2.spec_decode.qwen4_dmtp.Qwen4DMTPSpeculator"


class AscendDFlash2Config(DFlash2SpeculatorConfig):
    @property
    def speculator_class(self):
        if is_qwen4_dmtp(self.spec_config.draft_model_config.hf_config):
            return QWEN4_DMTP_SPECULATOR
        return super().speculator_class

    @property
    def sample_from_anchor(self):
        # The input producer must reserve A, T1 and six mask rows, while
        # the checkpoint scores next tokens from rows 1..6.
        if is_qwen4_dmtp(self.spec_config.draft_model_config.hf_config):
            return False
        return super().sample_from_anchor

    @property
    def draft_kv_depends_on_lookahead(self):
        return is_qwen4_dmtp(self.spec_config.draft_model_config.hf_config) or super().draft_kv_depends_on_lookahead


def is_qwen4_dmtp(config):
    dc = getattr(config, "dflash_config", None) or {}
    return (
        "DFlash2DraftModel" in (getattr(config, "architectures", None) or ())
        and dc.get("mtp_prefix") is True
        and dc.get("target_hidden_source") == "post_next_hc_mix"
    )


def validate_qwen4_dmtp(config, num_speculative_tokens):
    dc = config.dflash_config
    required = {
        "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
        "target_hidden_source": "post_next_hc_mix",
        "use_hc": True,
        "hc_per_branch_norm": True,
        "use_final_hc_mixer": True,
        "has_final_layernorm": False,
        "use_attn_output_gate": True,
        "mtp_t1_input_slot": 1,
        "mtp_drop_anchor": False,
        "known_prefix_tokens": 2,
        "mask_mode": "consecutive",
        "mtp_t1_residual_norm_zero_centered_gamma": False,
        "sample_from_anchor": True,
        "block_size": 8,
        "scored_query_slots": list(range(1, 7)),
    }
    for key, expected in required.items():
        if dc.get(key) != expected:
            raise ValueError(f"Unsupported Qwen4 DMTP {key}={dc.get(key)!r}, expected {expected!r}")
    if num_speculative_tokens != 7:
        raise ValueError("Qwen4 DMTP requires num_speculative_tokens=7 (one native MTP and six draft tokens)")
