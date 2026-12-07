#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Two-pass Qwen4 HC drafting on Ascend Model Runner V2."""

from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as _dflash2_spec
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)

from vllm_ascend.models.qwen4_exp.dmtp_ops import set_dmtp_query_tokens, tail_hidden_states
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    AscendDFlash2Speculator,
)


class Qwen4DMTPSpeculator(AscendDFlash2Speculator):
    """Qwen4 DMTP drafter: frozen-MTP first token + DFlash2 continuation."""

    _speculator_name = "DMTP2"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        from vllm_ascend.models.qwen4_exp.dmtp_config import validate_qwen4_dmtp

        config = self.speculative_config.draft_model_config.hf_config
        validate_qwen4_dmtp(config, self.num_speculative_steps)
        self.mask_ids = config.dflash_config["mask_token_id"] + torch.arange(1, 7, device=device)
        self.num_trunk_captures = len(config.dflash_config["target_layer_ids"])
        self.num_target_captures = self.num_trunk_captures + 1
        if self.enable_adaptive_verification:
            raise NotImplementedError("Qwen4 DMTP does not support adaptive verification yet.")
        if self.use_draft_logits:
            raise NotImplementedError("Qwen4 DMTP only supports draft_sample_method='greedy' for now.")
        if self.num_query_per_req != self.num_speculative_steps + 1:
            raise ValueError("The Qwen4 HC draft requires an anchor followed by one query per proposal")
        if self.context_kv_only:
            raise NotImplementedError("DMTP requires the native MTP cache to advance on every prefill")
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise NotImplementedError("DMTP needs the target embedding, final residual, and LM head on each draft rank")
        if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            raise NotImplementedError("DMTP requires full target sequences on each draft rank")
        if vllm_config.parallel_config.data_parallel_size > 1:
            raise NotImplementedError(
                "Qwen4 DMTP's MTP pass does not synchronize token counts across data-parallel ranks yet."
            )
        if vllm_config.parallel_config.use_ubatching:
            raise NotImplementedError("Qwen4 DMTP cannot reuse the target attention metadata with ubatching enabled.")
        if vllm_config.parallel_config.enable_eplb:
            raise NotImplementedError("Qwen4 DMTP does not prepare EPLB state for the frozen MTP MoE forward yet.")

        # Dual-anchor layout: slot 0 is the bonus anchor, slot 1 is T1, and only
        # the remaining block slots are drafted by the DFlash2 pass.
        self.num_sample_steps = self.num_speculative_steps - 1

        # The base constructor sized this for ``num_speculative_steps``; the
        # re-indexed sample buffers carry one fewer step, and the walk kernel
        # strides by ``self.num_steps``.
        self.candidate_sampler = _dflash2_spec.CandidateSampler(
            self.max_num_reqs, self.num_sample_steps, self.top_k, device
        )

        self._fusion_rows = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device) * self.num_query_per_req + 1
        )
        self.t1_tokens = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.t1_hidden = torch.zeros(self.max_num_reqs, config.hidden_size, dtype=self.dtype, device=device)
        self.walk_tokens = torch.zeros(
            self.max_num_reqs,
            self.num_sample_steps,
            dtype=torch.int64,
            device=device,
        )
        self.mtp_last_token_indices = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        # prepare_prefill_inputs resets this scratch to 0 every call.
        self._mtp_step_scratch = torch.zeros((), dtype=torch.int64, device=device)

    # -- bring-up ---------------------------------------------------------

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Eager page gathers consume the current request block tables.
        super().init_cudagraph_manager(CUDAGraphMode.NONE)

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        target_lm = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        target_inner = getattr(target_lm, "model", target_lm)
        embedding = target_inner.embed_tokens
        if model.model.embed_tokens is not getattr(embedding, "base_layer", embedding):
            raise ValueError("Standalone T1 residual draft requires the target token embedding")
        head = getattr(target_lm, "lm_head", None) or getattr(target_model, "lm_head", None)
        if head is None or model.lm_head is not head:
            raise ValueError("Standalone T1 residual draft requires the target LM head")

        model.mtp.embed_tokens = model.model.embed_tokens
        model.mtp.set_skip_topk(False)
        return model

    def set_attn(
        self, model_state, kv_cache_config, block_tables, target_input_buffers, target_attn_groups, kernel_block_sizes
    ):
        from vllm.v1.worker.gpu.attn_utils import init_attn_backend

        # The query pass prepares eight GQA rows. Native QSA uses the target
        # batch shape and its own raw/compressed metadata builders.
        all_names = self.draft_attn_layer_names
        trunk = set(self.model.get_draft_kv_cache_layer_names())
        native = set(self.model.mtp_cache_names)
        if not native or trunk & native or native | trunk != all_names:
            raise ValueError(f"Unaccounted Qwen4 DMTP cache owners: {all_names ^ (trunk | native)}")
        self.draft_attn_layer_names = trunk
        try:
            super().set_attn(
                model_state, kv_cache_config, block_tables, target_input_buffers, target_attn_groups, kernel_block_sizes
            )
        finally:
            self.draft_attn_layer_names = all_names
        self.native_attn_groups, _, _ = init_attn_backend(
            kv_cache_config,
            self.vllm_config,
            self.device,
            active_layer_names=native,
            kernel_block_sizes=kernel_block_sizes,
        )

    # -- MTP first-token pass ---------------------------------------------

    @torch.inference_mode()
    def _propose_t1(
        self,
        input_batch: InputBatch,
        last_hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
    ) -> None:
        """Run the frozen MTP block over the target batch.

        Keeps the MTP KV cache in sync and proposes T1 (+ ``h_MTP``) for every
        request. Runs before ``prepare_dflash_inputs``, which overwrites the
        draft input buffers.
        """
        num_reqs = input_batch.num_reqs
        num_tokens_padded = input_batch.num_tokens_after_padding

        # Shift the target tokens one position left inside each request's
        # query segment and record its last valid row. Writes the draft input
        # buffers, which ``prepare_dflash_inputs`` refills for the DFlash2
        # pass immediately after.
        self.input_buffers.positions[:num_tokens_padded].copy_(input_batch.positions[:num_tokens_padded])
        prepare_prefill_inputs(
            self.mtp_last_token_indices,
            self._mtp_step_scratch,
            self.input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self.max_num_reqs,
        )
        mtp_ids = self.input_buffers.input_ids[:num_tokens_padded]
        mtp_positions = self.input_buffers.positions[:num_tokens_padded]

        tables = tuple(t[: input_batch.num_reqs_after_padding] for t in self.block_tables.input_block_tables)
        slots = self.block_tables.slot_mappings[:, :num_tokens_padded]
        mtp_attn_metadata = self.model_state.prepare_attn(
            input_batch,
            CUDAGraphMode.NONE,
            tables,
            slots,
            self.native_attn_groups,
            self.kv_cache_config,
            for_capture=False,
        )
        mtp_slot_mappings = build_slot_mappings_by_layer(slots, self.kv_cache_config)
        with set_forward_context(
            mtp_attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens_padded,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            slot_mapping=mtp_slot_mappings,
            is_padding=input_batch.is_padding[:num_tokens_padded],
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens_padded),
        ):
            mtp_hidden = self.model.mtp_forward(
                input_ids=mtp_ids,
                positions=mtp_positions,
                hidden_states=last_hidden_states[:num_tokens_padded],
            )

        rows = self.mtp_last_token_indices[:num_reqs]
        h_mtp = mtp_hidden[rows]
        self.t1_hidden[:num_reqs] = h_mtp
        t1_logits = self.model.logits_processor(self.model.lm_head, h_mtp)
        self.t1_tokens[:num_reqs] = t1_logits.argmax(dim=-1)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if aux_hidden_states is None or len(aux_hidden_states) != self.num_target_captures:
            raise ValueError(
                f"Expected {self.num_target_captures} DMTP target captures including the native multi-stream state"
            )
        # The final mixed feature is H wide. Native MTP needs all four HC streams.
        last_hidden_states = aux_hidden_states[-2]
        mtp_input = aux_hidden_states[-1]
        aux_hidden_states = aux_hidden_states[: self.num_trunk_captures]
        if dummy_run:
            # Profiling paths skip the real MTP pass; the fusion then adds a
            # zero-normed residual to a mask-token slot, which is shape-exact.
            self.t1_tokens[:num_reqs] = self.parallel_drafting_token_id
            self.t1_hidden[:num_reqs].zero_()
        else:
            # Runs even when no drafts are needed this step: the MTP KV cache
            # must stay in sync with the accepted tokens.
            self._propose_t1(
                input_batch,
                mtp_input,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
            )
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )

    # -- DFlash2 pass with T1 injected -------------------------------------

    @torch.inference_mode()
    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        num_query_tokens = num_reqs * self.num_query_per_req
        input_ids = self.input_buffers.input_ids
        t1 = self.t1_tokens[:num_reqs]

        # Inject T1 into slot 1 of every block (prepare_dflash_inputs wrote the
        # mask token there) and add the fusion residual to its embedding.
        block_ids = input_ids[:num_query_tokens].view(num_reqs, self.num_query_per_req)
        set_dmtp_query_tokens(block_ids, t1, self.mask_ids)
        inputs_embeds = self.model.embed_input_ids(input_ids[:num_tokens_padded])
        fusion_rows = self._fusion_rows[:num_reqs]
        inputs_embeds[fusion_rows] = self.model.model.mtp_prefix_conditioner(
            inputs_embeds[fusion_rows], self.t1_hidden[:num_reqs]
        ).to(inputs_embeds.dtype)

        last_hidden_states = self._run_model_with_embeds(
            num_tokens_padded,
            inputs_embeds,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )

        # Hidden rows 1..6 predict tokens T2..T7 at proposal positions 2..7.
        hidden_states = tail_hidden_states(last_hidden_states, num_reqs)
        num_samples = num_reqs * self.num_speculative_steps
        sample_pos = self.sample_pos[:num_samples].view(num_reqs, -1)[:, 1:].reshape(-1)
        sample_idx_mapping = self.sample_idx_mapping[:num_samples].view(num_reqs, -1)[:, 1:].reshape(-1)
        candidate_ids, unary_logits = self.model.compute_candidates(hidden_states.flatten(0, 1))
        candidate_ids = candidate_ids.view(num_reqs, self.num_sample_steps, self.top_k)
        unary_logits = unary_logits.view_as(candidate_ids)
        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            sample_pos,
            sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.walk_tokens,
            None,  # draft_logits: greedy-only
            self.use_fp64_gumbel,
        )
        self.draft_tokens[:num_reqs, 0] = t1
        self.draft_tokens[:num_reqs, 1:] = self.walk_tokens[:num_reqs]

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Selector scores seeded with T1 as the first predecessor.

        DFlash2 seeds the walk from the anchor; DMTP2's first walked slot
        follows the MTP-proposed T1, so the predecessor column is T1.
        """
        t1 = self.t1_tokens[: candidate_ids.shape[0]]
        return self.model.model.candidate_selector(candidate_ids, unary_logits, hidden_states, t1)

    @torch.inference_mode()
    def _run_model_with_embeds(
        self,
        num_tokens: int,
        inputs_embeds: torch.Tensor,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> torch.Tensor:
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            is_padding=self.input_buffers.is_padding[:num_tokens],
            batch_descriptor=batch_descriptor,
        ):
            return self.model(
                input_ids=self.input_buffers.input_ids[:num_tokens],
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=inputs_embeds,
            )
