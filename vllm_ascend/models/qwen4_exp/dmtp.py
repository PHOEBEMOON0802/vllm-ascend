# SPDX-License-Identifier: Apache-2.0
"""Qwen4 HC DFlash2 with the verifier's frozen native MTP."""

from copy import copy

import torch
from vllm.compilation.backends import set_model_tag
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer, DFlash2Qwen3ForCausalLM, DFlash2Qwen3Model

from .dmtp_config import validate_qwen4_dmtp
from .dmtp_ops import HyperConnection, LowRankT1Residual
from .dmtp_weights import target_mtp_weights


def hyper_connection(config, *, inject=True):
    dc = config.dflash_config
    return HyperConnection(config.hidden_size, dc["hc_count"], dc["hc_lowrank"], config.rms_norm_eps, inject=inject)


class Qwen4DMTPBlock(DFlash2Qwen3DecoderLayer):
    def __init__(self, vllm_config, *, config, layer_idx, prefix="", **kwargs):
        config = copy(config)
        # MRV2 provides scalar text positions. All three axes coincide on
        # text, so interleaving their frequencies is identical to 1-D RoPE.
        config.rope_parameters = dict(config.rope_parameters)
        for key in ("mrope_section", "mrope_interleaved"):
            config.rope_parameters.pop(key, None)
        config.rope_parameters["partial_rotary_factor"] = config.dflash_config["partial_rotary_factor"]
        # Ascend's FIA window width includes the current query.
        config.dflash_config = dict(config.dflash_config, swa_window_size=config.sliding_window)
        super().__init__(vllm_config, config=config, layer_idx=layer_idx, prefix=prefix, **kwargs)
        del self.input_layernorm, self.post_attention_layernorm
        self.attn_hc = hyper_connection(config)
        self.mlp_hc = hyper_connection(config)
        self.clip = config.dflash_config.get("clip_mlp_output")
        attn = self.self_attn
        attn.q_norm = GemmaRMSNorm(attn.head_dim, eps=config.rms_norm_eps)
        attn.k_norm = GemmaRMSNorm(attn.head_dim, eps=config.rms_norm_eps)
        attn.output_gate_proj = ColumnParallelLinear(
            config.hidden_size,
            config.num_attention_heads * attn.head_dim,
            bias=False,
            prefix=f"{prefix}.self_attn.output_gate_proj",
            return_bias=False,
        )

    def forward(self, positions, states):
        hidden, normed = self.attn_hc.mix(states)
        hidden, kernel = self.attention_conv.prepare(hidden)
        a = self.self_attn
        qkv, _ = a.qkv_proj(hidden)
        q, k, v = qkv.split((a.q_size, a.kv_size, a.kv_size), dim=-1)
        q = a.q_norm(q.unflatten(-1, (-1, a.head_dim))).flatten(1)
        k = a.k_norm(k.unflatten(-1, (-1, a.head_dim))).flatten(1)
        q, k = a.rotary_emb(positions, q, k)
        attended = a.attn(q, k, v) * a.output_gate_proj(hidden).sigmoid()
        output, _ = a.o_proj(attended)
        states = self.attn_hc.combine(states, normed, self.attention_conv.finish(output, kernel))
        hidden, normed = self.mlp_hc.mix(states)
        hidden, kernel = self.mlp_conv.prepare(hidden)
        output = self.mlp_conv.finish(self.mlp(hidden), kernel)
        if self.clip:
            output = output.clamp(-self.clip, self.clip)
        return self.mlp_hc.combine(states, normed, output)


class Qwen4DMTPModel(DFlash2Qwen3Model):
    decoder_layer_cls = Qwen4DMTPBlock

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        dc = self.config.dflash_config
        self.hc_mixer = hyper_connection(self.config, inject=False)
        del self.norm
        self.hidden_norm = GemmaRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        self.mtp_prefix_conditioner = LowRankT1Residual(
            self.config.hidden_size, dc["mtp_t1_residual_rank"], dc["mtp_t1_residual_eps"]
        )

    def load_weights(self, weights):
        # The normal loader reports a packed parameter as loaded after the first
        # shard. Verify the raw split names as well so missing K/V or gate shards
        # cannot silently leave rows uninitialized.
        expected = set()
        for name, _ in self.named_parameters():
            if name in {"embed_tokens.weight", "mask_embedding"}:
                continue
            if ".qkv_proj." in name:
                expected.update(name.replace(".qkv_proj.", f".{part}_proj.") for part in ("q", "k", "v"))
            elif ".gate_up_proj." in name:
                expected.update(name.replace(".gate_up_proj.", f".{part}_proj.") for part in ("gate", "up"))
            else:
                expected.add(name)

        def checked():
            for name, tensor in weights:
                expected.discard(name)
                yield name, tensor
            if expected:
                raise ValueError(f"Incomplete Qwen4 DMTP draft: {sorted(expected)}")

        return super().load_weights(checked())

    def forward(self, input_ids, positions, inputs_embeds=None):
        hidden = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        states = hidden.repeat(1, self.hc_mixer.branches)
        for layer in self.layers:
            states = layer(positions, states)
        return self.hc_mixer.mix(states)[0]


class Qwen4DMTPForCausalLM(DFlash2Qwen3ForCausalLM):
    model_cls = Qwen4DMTPModel
    has_own_embed_tokens = False

    def __init__(self, *, vllm_config, prefix=""):
        from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMultiTokenPredictor

        spec = vllm_config.speculative_config
        config = spec.draft_model_config.hf_config
        validate_qwen4_dmtp(config, spec.num_speculative_tokens)
        target = spec.target_model_config
        if target.quantization or target.dtype != torch.bfloat16:
            raise ValueError("Qwen4 DMTP currently requires a BF16 verifier and native MTP weights")
        if target.max_model_len > config.max_position_embeddings:
            raise ValueError("Target maximum sequence length exceeds the DMTP rotary cache")
        tc = target.hf_text_config
        if tc.model_type not in ("qwen4_exp_text", "qwen4_moe_text") or (
            tc.hidden_size,
            tc.num_hidden_layers,
            tc.hc_count,
            tc.vocab_size,
        ) != (config.hidden_size, config.num_target_layers, config.dflash_config["hc_count"], config.vocab_size):
            raise ValueError("The Qwen4 DMTP draft requires the matching Qwen4 HC target")
        # The planner identifies the non-QSA draft owners by this namespace.
        super().__init__(vllm_config=vllm_config, prefix="qwen4_dmtp")
        mtp_config = copy(vllm_config)
        mtp_config.speculative_config = copy(spec)
        mtp_config.speculative_config.draft_model_config = target
        mtp_config.model_config = target
        mtp_config.attention_config = copy(vllm_config.attention_config)
        mtp_config.attention_config.use_non_causal = False
        self.mtp_source = (target.model, target.revision, vllm_config.load_config.download_dir)
        context = mtp_config.compilation_config.static_forward_context
        existing_layers = set(context)
        with set_model_tag("dmtp2_mtp"):
            self.mtp = AscendQwen4ExpMultiTokenPredictor(vllm_config=mtp_config, prefix="mtp")
        self.mtp.requires_grad_(False)
        # QSA owns the main cache and two indexer caches. Their identifiers
        # are the forward-context keys (side caches expose prefix, not layer_name).
        self.mtp_cache_names = [
            name
            for name, module in context.items()
            if name not in existing_layers and isinstance(module, AttentionLayerBase)
        ]

    def mtp_forward(self, input_ids, positions, hidden_states):
        head_input, _ = self.mtp(input_ids, positions, hidden_states, inputs_embeds=self.model.embed_tokens(input_ids))
        return head_input

    def load_weights(self, weights):
        loaded = self.mtp.load_weights(target_mtp_weights(*self.mtp_source))
        expected = {name for name, _ in self.mtp.named_parameters() if not name.startswith("embed_tokens.")}
        if missing := expected - loaded:
            raise ValueError(f"Incomplete native Qwen4 MTP: {sorted(missing)}")
        DFlash2Qwen3ForCausalLM.load_weights(self, weights)

    def process_weights_after_loading(self):
        from vllm_ascend.models.qwen4_exp.hc_fused import prepare_model_textgr_weights

        super().process_weights_after_loading()
        prepare_model_textgr_weights(self.mtp)
