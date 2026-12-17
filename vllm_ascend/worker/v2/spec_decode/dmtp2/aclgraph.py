# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections import Counter
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager

from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.compilation.updatable_graph import ContextSource
from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import prepare_dflash_inputs_triton
from vllm_ascend.worker.v2.aclgraph_utils import model_capture_wrapper
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.utils import communicator_switch


class _DMTPTrunkDispatch:
    """Both attention modes require exact decode batches with a full live block."""

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, **kwargs):
        desc = super().dispatch(num_reqs, num_tokens, uniform_token_count, num_active_loras, **kwargs)
        batch = self.speculator.input_batch
        # The host upper bound is conservative after rejection. A clipped
        # lookahead block has no cache slots for its tail and needs eager attention.
        if (
            batch.has_prefill
            or desc.num_reqs != num_reqs
            or desc.num_tokens != num_tokens
            or num_reqs == 0
            or int(batch.seq_lens_cpu_upper_bound[:num_reqs].max()) + self.decode_query_len
            >= self.speculator.max_model_len
        ):
            return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_reqs=num_reqs, num_tokens=num_tokens)
        return desc

    def run_fullgraph(self, desc):
        logger.info_once("ACL graph replay is active for the DMTP2 residual draft trunk.")
        return super().run_fullgraph(desc)


class DMTPResidualGraphManager(_DMTPTrunkDispatch, DFlashCudaGraphManager):
    """Fixed-width query and selector; the residual layers read device page tables."""

    def __init__(self, speculator):
        super().__init__(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {speculator.num_query_per_req: speculator.max_num_reqs},
        )
        self.speculator = speculator

    def capture(self, *args, **kwargs):
        with communicator_switch(), model_capture_wrapper(self.speculator, False):
            super().capture(*args, **kwargs)


class DMTPDFlashGraphManager(_DMTPTrunkDispatch, DFlashAclGraphManager):
    """Use DFlash's normal capture and live FIA task updates for the trunk."""

    def __init__(self, speculator):
        super().__init__(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {speculator.num_query_per_req: speculator.max_num_reqs},
            speculator=speculator,
        )
        self.update_stream = speculator.update_stream


class DMTPFirstTokenGraphManager(DFlashCudaGraphManager):
    """Causal MTP pass over the verifier rows, including last-valid-row selection."""

    def __init__(self, speculator, layer_names):
        super().__init__(
            speculator.vllm_config,
            speculator.device,
            CUDAGraphMode.FULL_DECODE_ONLY,
            {speculator.num_query_per_req: speculator.max_num_reqs},
        )
        self.layer_names = layer_names
        self.update_stream = speculator.update_stream

    phase = "DMTP2 T1"

    def capture_t1(self, speculator, *, forward=None):
        # Keep the cache-group indices (including empty groups) and the configured
        # attention builders. Only native MTP layers execute in this graph.
        groups = []
        for bucket in speculator.attn_groups:
            native_groups = []
            for group in bucket:
                names = [name for name in group.layer_names if name in self.layer_names]
                if names:
                    native_groups.append(replace(group, layer_names=names))
            groups.append(native_groups)

        def prepare_forward(num_reqs, metadata):
            for bucket in groups:
                for group in bucket:
                    if group.backend is AscendFlashAttentionBackend:
                        # Recompute the FA plan on device from this step's persistent lengths.
                        group.update_draft_decode_metadata(metadata)

        with communicator_switch():
            super().capture(
                speculator._capture_t1 if forward is None else forward,
                speculator.input_buffers,
                speculator.block_tables,
                groups,
                speculator.kv_cache_config,
                speculator.max_model_len,
                causal=True,
                prepare_forward=prepare_forward,
                progress_bar_desc=f"Capturing {self.phase} ACL graphs",
            )

    def _match_batch(self, batch):
        num_reqs, num_tokens = batch.num_reqs, batch.num_tokens
        if not num_reqs:
            return None, "empty"
        if batch.has_prefill:
            return None, "prefill_or_mixed"
        if num_tokens != batch.num_tokens_after_padding:
            return None, "padding"
        if (
            num_tokens != num_reqs * self.decode_query_len
            or not (batch.num_scheduled_tokens[:num_reqs] == self.decode_query_len).all()
        ):
            return None, "nonuniform"
        desc = self.dispatch(num_reqs, num_tokens, self.decode_query_len, 0)
        if desc.cg_mode == CUDAGraphMode.FULL and desc.num_reqs == num_reqs and desc.num_tokens == num_tokens:
            return desc, "hit"
        return None, "uncaptured"

    def match(self, batch):
        return self._match_batch(batch)[0]

    def replay_t1(self, desc, metadata):
        logger.info_once("ACL graph replay is active for %s.", self.phase)
        graph = self.graphs[desc]
        # FA reads the persistent device lengths. FIA binds the live lengths
        # and page tables to the tasks registered by this capture.
        if not graph.tasks:
            return super().run_fullgraph(desc)
        tasks = graph.resolve_tasks(ContextSource(metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        super().run_fullgraph(desc)
        graph.update(self.update_stream, tasks)


class DMTPSingleGraphManager(DMTPFirstTokenGraphManager):
    """One replay for native T1, anchor attention, the selector and the walk.

    Only the native attention registers dynamic tasks. The anchor FIA mask,
    page table and window are computed from live device inputs in the graph.
    """

    phase = "DMTP2 T1 + anchor trunk (single graph)"

    def __init__(self, speculator, layer_names, *, overlap_context=False):
        super().__init__(speculator, layer_names)
        # The normal path overwrites the native inputs *after* replay. Here
        # both sets must be live before the same replay, including KV slots.
        self.query = InputBuffers(speculator.max_num_reqs, speculator.max_num_tokens, speculator.device)
        self.query_slots = torch.full_like(speculator.block_tables.slot_mappings, -1)

        # Exact decode has one dense verifier block per request. The native
        # prepare step already resolved the global request mapping and bonus ID.
        n, width = speculator.max_num_reqs, speculator.num_query_per_req
        self.local_rows = torch.arange(n, device=speculator.device)
        self.last_rows = (self.local_rows + 1) * width - 1
        self.scheduled = np.full(n, width, dtype=np.int32)
        self.sampled = torch.ones_like(self.local_rows)
        self.greedy_temperature = torch.zeros_like(speculator.temperature)
        self.greedy_seeds = torch.zeros_like(speculator.seeds)
        self.dispatch_counts: Counter[str] = Counter()
        self.total_batches = 0

        # Keep both resources alive for every captured size. The serial path
        # reuses the native hidden buffer after T1 and needs neither resource.
        self.context_stream = None
        self.context_hidden = None
        if overlap_context:
            self.context_stream = torch.npu.Stream(device=speculator.device)
            self.context_hidden = torch.empty_like(speculator.hidden_states[: n * width])
        logger.info_once("DMTP2 single graph multistream_overlap_draft_context=%s", overlap_context)

    def record_dispatch(self, reason):
        self.dispatch_counts[reason] += 1
        self.total_batches += 1
        if self.total_batches == 1 or self.total_batches % 512 == 0:
            logger.info(
                "DMTP2 single graph hits=%d/%d (%.2f%%), batches=%s",
                self.dispatch_counts["hit"],
                self.total_batches,
                100 * self.dispatch_counts["hit"] / self.total_batches,
                dict(self.dispatch_counts),
            )

    def match_decode(self, batch, max_model_len):
        desc, reason = self._match_batch(batch)
        if desc is not None:
            if desc not in self.graphs:
                desc, reason = None, "uncaptured"
            elif int(batch.seq_lens_cpu_upper_bound[: batch.num_reqs].max()) + self.decode_query_len >= max_model_len:
                desc, reason = None, "length_limit"
        self.record_dispatch(reason)
        return desc

    def capture_both(self, speculator):
        # The two forwards share parameters and T1 outputs.
        # Use a separate view so the ordinary graph managers keep their buffers.
        trunk = copy(speculator)
        trunk.input_buffers = self.query
        if self.context_hidden is not None:
            trunk.hidden_states = self.context_hidden
        # Capture with one valid last row per dummy request. Real replays
        # overwrite these indices in prepare_prefill_inputs before entering.
        speculator.mtp_last_token_indices.copy_(self.last_rows)
        # Keep the precomputed tensor alive on the manager after the temporary
        # capture view is released. ACL replay references its device address.
        self.sample_rows = (
            self.local_rows[:, None] * speculator.num_query_per_req
            + torch.arange(2, speculator.num_query_per_req, device=speculator.device)
        ).reshape(-1)
        trunk._single_sample_rows = self.sample_rows

        def prepare_context(num_reqs, num_tokens):
            # Only the shifted native inputs and staged target taps are needed.
            # T1 is injected later by _generate_draft on the main stream.
            self._prepare_query(speculator, num_reqs, num_tokens)
            trunk._prepare_anchor_context(num_reqs)

        def forward(num_reqs, num_tokens, metadata, slots, across_dp, mode):
            side = self.context_stream
            if side is None:
                speculator._capture_t1(num_reqs, num_tokens, metadata, slots, across_dp, mode)
                prepare_context(num_reqs, num_tokens)
            else:
                # Fork after staging, before native MTP. All cross-stream inputs
                # and outputs are persistent; projection temporaries stay local.
                main = torch.npu.current_stream()
                side.wait_stream(main)
                try:
                    with torch.npu.stream(side):
                        prepare_context(num_reqs, num_tokens)
                    speculator._capture_t1(num_reqs, num_tokens, metadata, slots, across_dp, mode)
                finally:
                    # Join inside capture before consuming query slots or KV.
                    main.wait_stream(side)

            mappings = build_slot_mappings_by_layer(self.query_slots[:, :num_tokens], trunk.kv_cache_config)
            query_metadata = {name: SimpleNamespace(slot_mapping=slot) for name, slot in mappings.items()}
            trunk._map_anchor_tables(num_reqs, query_metadata)
            trunk._generate_draft(num_reqs, num_tokens, query_metadata, mappings, across_dp, mode)

        with model_capture_wrapper(trunk, False):
            self.capture_t1(speculator, forward=forward)

    def _prepare_query(self, spec, num_reqs, num_tokens):
        # Run inside capture. After rejection the shifted native IDs end at
        # the bonus token, and only positions up to that row are valid.
        native = spec.input_buffers
        rows = spec.mtp_last_token_indices[:num_reqs]
        rejected = self.last_rows[:num_reqs] - rows
        bonus = native.input_ids.index_select(0, rows)
        batch = SimpleNamespace(
            num_reqs=num_reqs,
            num_scheduled_tokens=self.scheduled,
            query_start_loc=native.query_start_loc,
            positions=native.positions,
            idx_mapping=self.local_rows,
        )
        # DMTP is greedy-only. The walk only needs valid local request IDs.
        # Exact captures never read padding beyond these active rows.
        tables = spec.block_tables
        for i, gid in enumerate(spec.draft_kv_cache_group_ids):
            group = spec.attn_groups[gid][0]
            stride = getattr(group, "kernel_block_stride", None)
            prepare_dflash_inputs_triton(
                self.query,
                self.query_slots[gid],
                spec.context_positions,
                spec._context_slot_mappings[i],
                spec.sample_indices,
                spec.sample_pos,
                spec.sample_idx_mapping,
                spec.temperature,
                spec.seeds,
                batch,
                self.sampled,
                rejected,
                bonus,
                bonus,
                self.greedy_temperature,
                self.greedy_seeds,
                tables.input_block_tables[gid],
                tables.block_sizes[gid],
                tables.cp_rank,
                spec.dcp_size,
                tables.cp_interleave,
                spec.parallel_drafting_token_id,
                spec.num_query_per_req,
                spec.num_speculative_steps,
                num_reqs,
                num_tokens,
                spec.max_model_len,
                spec.sample_from_anchor,
                batch.num_reqs,
                block_stride=stride * group.kernel_block_size if stride else None,
            )
