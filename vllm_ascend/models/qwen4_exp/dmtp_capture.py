# SPDX-License-Identifier: Apache-2.0
"""Capture Qwen4 DMTP features at the next layer's attention input."""

import torch

from .dmtp_config import is_qwen4_dmtp


def enable_dmtp_captures(target, backbone, config):
    spec = config.speculative_config
    if spec is None or spec.draft_model_config is None or not is_qwen4_dmtp(spec.draft_model_config.hf_config):
        return
    if config.parallel_config.pipeline_parallel_size != 1 or not config.model_config.enforce_eager:
        raise ValueError("Qwen4 DMTP capture currently requires PP=1 and --enforce-eager")
    if not getattr(config.model_config.multimodal_config, "language_model_only", False):
        raise ValueError("Qwen4 DMTP currently requires --language-model-only for text RoPE positions")
    if backbone.mono is not None:
        raise ValueError("Qwen4 DMTP requires the standard decoder with monokernel disabled")
    dc = spec.draft_model_config.hf_config.dflash_config
    layers = tuple(i + 1 for i in dc["target_layer_ids"])
    depth = len(backbone.layers)
    if layers != tuple(sorted(set(layers))) or not layers or layers[0] < 1 or layers[-1] != depth:
        raise ValueError("Qwen4 DMTP requires ordered next-layer taps ending in the final mixer")
    target.supports_eagle3 = True
    target.has_own_embed_tokens = False
    target.has_own_lm_head = False
    target.get_eagle3_default_aux_hidden_state_layers = lambda: layers

    def set_layers(requested):
        if tuple(requested) != layers:
            raise ValueError(f"Qwen4 DMTP target taps must match the trained layers {layers}")
        if getattr(backbone, "_dmtp_capture_handles", None):
            return
        captured = {}

        def capture(layer_index):
            def save_input(module, args, kwargs):
                # The next layer's PLE and HC mix have already run here.
                captured[layer_index] = kwargs["hidden_states"].clone()

            return save_input

        handles = []
        for index in layers[:-1]:
            layer = backbone.layers[index]
            attention = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
            handles.append(attention.register_forward_pre_hook(capture(index), with_kwargs=True))

        # Native MTP consumes the four pre-collapse streams. The final mixed
        # H-wide state is separately the last trunk feature.
        backbone._mtp_hidden_buffer = torch.empty(
            config.scheduler_config.max_num_batched_tokens,
            dc["hc_count"] * backbone.config.hidden_size,
            dtype=config.model_config.dtype,
            device=backbone.hyper_connection_mixer.hc_norm.weight.device,
        )

        def collect(module, args, output):
            try:
                return output, [
                    *(captured[i] for i in layers[:-1]),
                    output,
                    module._mtp_hidden_buffer[: output.shape[0]],
                ]
            finally:
                captured.clear()

        handles.append(backbone.register_forward_hook(collect))
        backbone._dmtp_capture_handles = handles

    target.set_aux_hidden_state_layers = set_layers
