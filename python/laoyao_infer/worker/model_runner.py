"""GPU ModelRunner: model loading, KV pool probing/init, and ExecutionPlan execution."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Union

import torch

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase
from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
    ExecutionKind,
    ExecutionPlan,
    GroupSlotDelta,
    KVInitPlan,
    LocalPoolSpec,
    NewRequestExec,
    PoolTier,
    WorkerItemOutput,
    WorkerOutput,
    WorkerSpec,
)
from laoyao_infer.layers.sampler import GreedySampler
from laoyao_infer.models.registry import build_model, load_model_config, resolve_dtype
from laoyao_infer.weights.weight_loader import iter_safetensors_weights
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, set_forward_context
from laoyao_infer.worker.request_slots import RequestSlots


@dataclass
class WorkerConfig:
    model_path: str
    page_size: int = 16
    gpu_memory_utilization: float = 0.85
    max_reqs: int = 256
    max_model_len: Optional[int] = None
    max_blocks: Optional[int] = None
    profile_num_tokens: int = 256
    dtype: Optional[str] = None


class ModelRunner:
    """Executes C++ ExecutionPlans on one GPU rank in Eager mode (Stage 3a)."""

    def __init__(self, config: WorkerConfig, output_rank: int = 0) -> None:
        if config.page_size <= 0:
            raise ValueError("page_size must be positive")
        if not (0.0 < config.gpu_memory_utilization <= 1.0):
            raise ValueError("gpu_memory_utilization must be in (0, 1]")

        ps = get_parallel_state()
        self.config = config
        self.rank = ps.rank
        self.output_rank = output_rank
        self.device = torch.device("cuda", torch.cuda.current_device())

        self.model_config = load_model_config(config.model_path)
        self.dtype = resolve_dtype(self.model_config, config.dtype)
        model_max_pos = int(self.model_config.get("max_position_embeddings", 4096))
        if config.max_model_len is not None:
            if config.max_model_len <= 0 or config.max_model_len > model_max_pos:
                raise ValueError(f"max_model_len ({config.max_model_len}) out of range [1, {model_max_pos}]")
            self.max_model_len = config.max_model_len
        else:
            self.max_model_len = model_max_pos

        self.model = build_model(self.model_config, self.device, config.dtype)
        self.model.eval()
        self.model.load_weights(iter_safetensors_weights(config.model_path))

        self.attn_backends: list[AttentionBackend] = []
        self._group_layers_into_backends()

        self.sampler = GreedySampler()
        self.request_slots = RequestSlots(config.max_reqs, self.device)
        self._dummy_batch = StepBatch(
            input_ids=torch.zeros((1,), dtype=torch.long, device=self.device),
            positions=torch.zeros((1,), dtype=torch.int32, device=self.device),
            req_slots=torch.zeros((1,), dtype=torch.int32, device=self.device),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=self.device),
            seq_lens=torch.ones((1,), dtype=torch.int32, device=self.device),
            logits_indices=torch.empty((0,), dtype=torch.long, device=self.device),
            q_lens_cpu=[1],
            seq_lens_cpu=[1],
            req_slots_cpu=[0],
            is_decode=True,
        )
        self._kv_initialized = False

    def _group_layers_into_backends(self) -> None:
        """Group model AttentionLayerBase modules by backend_key() into shared AttentionBackends."""
        key_to_group: dict[tuple[Any, ...], int] = {}
        grouped_layers: list[list[AttentionLayerBase]] = []

        for module in self.model.modules():
            if not isinstance(module, AttentionLayerBase):
                continue
            key = module.backend_key()
            group_id = key_to_group.get(key)
            if group_id is None:
                group_id = len(grouped_layers)
                key_to_group[key] = group_id
                grouped_layers.append([])
            module.local_group_id = group_id
            module.local_layer_idx = len(grouped_layers[group_id])
            grouped_layers[group_id].append(module)

        if not grouped_layers:
            raise RuntimeError("model contains no AttentionLayerBase modules")

        self.attn_backends = [
            layers[0].create_backend(layers, self.dtype, self.device) for layers in grouped_layers
        ]

    @torch.inference_mode()
    def probe_worker_spec(self) -> WorkerSpec:
        """Run a profile forward (is_profile=True) to warm workspaces and compute available KV blocks."""
        profile_tokens = max(1, min(self.config.profile_num_tokens, self.max_model_len))
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        before_alloc = torch.cuda.memory_allocated(self.device)

        dummy_ids = torch.zeros((profile_tokens,), dtype=torch.long, device=self.device)
        dummy_pos = torch.arange(profile_tokens, dtype=torch.int32, device=self.device)
        ctx = ForwardContext(attn_backends=self.attn_backends, attn_metadata=[], is_profile=True)
        with set_forward_context(ctx):
            hidden = self.model(dummy_ids, dummy_pos)
            _ = self.model.compute_logits(hidden[:1])
        torch.cuda.synchronize(self.device)

        peak_alloc = torch.cuda.max_memory_allocated(self.device)
        activation_peak = max(0, peak_alloc - before_alloc)
        del dummy_ids, dummy_pos, hidden, _
        torch.cuda.empty_cache()

        free_mem, total_mem = torch.cuda.mem_get_info(self.device)
        current_used = total_mem - free_mem
        target_used = int(total_mem * self.config.gpu_memory_utilization)
        max_blocks_per_req = max(1, math.ceil(self.max_model_len / self.config.page_size))
        block_table_bytes = len(self.attn_backends) * (self.config.max_reqs + 1) * max_blocks_per_req * 4
        avail_for_kv = target_used - current_used - activation_peak - block_table_bytes

        total_bytes_per_block = sum(b.bytes_per_block(self.config.page_size) for b in self.attn_backends)
        if total_bytes_per_block <= 0:
            raise RuntimeError("total bytes_per_block must be positive")

        # 每个后端预留 1 块作 0 号 padding sink，因此净可上报块数减 1。
        avail_blocks = avail_for_kv // total_bytes_per_block - 1
        if self.config.max_blocks is not None:
            avail_blocks = min(avail_blocks, self.config.max_blocks)
        if avail_blocks < 1:
            raise RuntimeError(
                f"insufficient GPU memory for KV cache on rank {self.rank}: "
                f"avail_for_kv={avail_for_kv}, bytes_per_block={total_bytes_per_block}"
            )

        groups = [backend.cache_group_spec() for backend in self.attn_backends]
        pools = [
            LocalPoolSpec(local_pool_id=gid, available_blocks=int(avail_blocks), group_indices=[gid])
            for gid in range(len(self.attn_backends))
        ]
        return WorkerSpec(rank=self.rank, page_size=self.config.page_size, groups=groups, pools=pools)

    def init_kv(self, init_plan: KVInitPlan) -> None:
        """Allocate physical GPU KV/State pools according to the aligned C++ KVInitPlan."""
        if self._kv_initialized:
            raise RuntimeError("init_kv already called")
        if init_plan.rank != self.rank:
            raise ValueError(f"KVInitPlan rank ({init_plan.rank}) != worker rank ({self.rank})")
        if init_plan.page_size != self.config.page_size:
            raise ValueError(f"KVInitPlan page_size ({init_plan.page_size}) != config ({self.config.page_size})")

        alloc_by_pool = {p.local_pool_id: p.num_blocks for p in init_plan.pools if p.tier == PoolTier.DEVICE_HBM}
        if len(alloc_by_pool) != len(self.attn_backends):
            raise ValueError(
                f"KVInitPlan pool count ({len(alloc_by_pool)}) != backend count ({len(self.attn_backends)})"
            )

        for gid, backend in enumerate(self.attn_backends):
            num_blocks = alloc_by_pool.get(gid)
            if num_blocks is None or num_blocks <= 0:
                raise ValueError(f"missing or invalid allocation for local_pool_id={gid}")
            backend.init_pool(num_blocks, init_plan.page_size, self.config.max_reqs, self.max_model_len)
        self._kv_initialized = True

    def _run_forward(self, batch: StepBatch) -> torch.Tensor:
        attn_meta = [b.prepare_metadata(batch) for b in self.attn_backends]
        ctx = ForwardContext(attn_backends=self.attn_backends, attn_metadata=attn_meta, is_profile=False)
        with set_forward_context(ctx):
            return self.model(batch.input_ids, batch.positions)

    def _build_step_batch(
        self, items: list[tuple[Union[NewRequestExec, CachedRequestExec], int]]
    ) -> tuple[StepBatch, list[int]]:
        req_slots_cpu: list[int] = []
        q_lens_cpu: list[int] = []
        seq_lens_cpu: list[int] = []
        cu_seqlens_cpu: list[int] = [0]
        logits_indices_cpu: list[int] = []
        sampled_req_slots: list[int] = []

        pure_decode = True
        for req, slot in items:
            q_len = req.end - req.begin
            if q_len <= 0:
                raise ValueError(f"invalid token range [{req.begin}, {req.end}) for request {req.request_id}")
            if req.end > self.max_model_len:
                raise ValueError(
                    f"request {req.request_id} end ({req.end}) exceeds max_model_len ({self.max_model_len})"
                )
            p_len = self.request_slots.prompt_len(slot)
            if req.begin < p_len:
                if req.end > p_len:
                    raise ValueError(
                        f"request {req.request_id} range [{req.begin}, {req.end}) crosses prompt_len ({p_len})"
                    )
                pure_decode = False
            elif q_len != 1:
                raise ValueError(f"decode request {req.request_id} expected q_len==1, got {q_len}")

            req_slots_cpu.append(slot)
            q_lens_cpu.append(q_len)
            seq_lens_cpu.append(req.end)
            cu_seqlens_cpu.append(cu_seqlens_cpu[-1] + q_len)
            if req.sample:
                logits_indices_cpu.append(cu_seqlens_cpu[-1] - 1)
                sampled_req_slots.append(slot)

        req_slots_t = torch.tensor(req_slots_cpu, dtype=torch.int32, device=self.device)
        cu_seqlens_t = torch.tensor(cu_seqlens_cpu, dtype=torch.int32, device=self.device)
        seq_lens_t = torch.tensor(seq_lens_cpu, dtype=torch.int32, device=self.device)
        logits_indices_t = torch.tensor(logits_indices_cpu, dtype=torch.long, device=self.device)

        if pure_decode:
            # 纯 Decode 零 H2D：直接从 GPU 原地 last_sampled_token[req_slot] 收集本步输入 token。
            input_ids = self.request_slots.last_sampled_token.index_select(0, req_slots_t.long()).long()
            positions = torch.tensor([req.begin for req, _ in items], dtype=torch.int32, device=self.device)
        else:
            input_ids_cpu: list[int] = []
            positions_cpu: list[int] = []
            decode_positions: list[int] = []
            decode_slots: list[int] = []
            for req, slot in items:
                p_len = self.request_slots.prompt_len(slot)
                if req.begin < p_len:
                    input_ids_cpu.extend(self.request_slots.get_prompt_slice(slot, req.begin, req.end))
                    positions_cpu.extend(range(req.begin, req.end))
                else:
                    decode_positions.append(len(input_ids_cpu))
                    decode_slots.append(slot)
                    input_ids_cpu.append(0)
                    positions_cpu.append(req.begin)

            input_ids = torch.tensor(input_ids_cpu, dtype=torch.long, device=self.device)
            positions = torch.tensor(positions_cpu, dtype=torch.int32, device=self.device)
            if decode_positions:
                dst_idx = torch.tensor(decode_positions, dtype=torch.long, device=self.device)
                src_slots = torch.tensor(decode_slots, dtype=torch.long, device=self.device)
                input_ids.index_copy_(0, dst_idx, self.request_slots.last_sampled_token.index_select(0, src_slots).long())

        batch = StepBatch(
            input_ids=input_ids,
            positions=positions,
            req_slots=req_slots_t,
            cu_seqlens_q=cu_seqlens_t,
            seq_lens=seq_lens_t,
            logits_indices=logits_indices_t,
            q_lens_cpu=q_lens_cpu,
            seq_lens_cpu=seq_lens_cpu,
            req_slots_cpu=req_slots_cpu,
            is_decode=pure_decode,
        )
        return batch, sampled_req_slots

    @torch.inference_mode()
    def execute_plan(self, plan: ExecutionPlan) -> Optional[WorkerOutput]:
        """Execute one ExecutionPlan step and return WorkerOutput on output_rank (None for Cleanup/Dummy/non-output)."""
        if not self._kv_initialized:
            raise RuntimeError("init_kv must complete before execute_plan")

        # 1. 先释放退场请求槽位（支持同步同名 request_id 重入），Cleanup 步直接返回。
        if plan.finished_request_ids:
            freed = self.request_slots.free_requests(plan.finished_request_ids)
            if freed:
                for backend in self.attn_backends:
                    backend.free_slots(freed)
        if plan.kind == ExecutionKind.CLEANUP:
            return None

        # 2. Dummy 步复用保留槽 0 走完模型前向以配合多卡集合通信，不采样、不回包。
        if plan.kind == ExecutionKind.DUMMY:
            _ = self._run_forward(self._dummy_batch)
            return None

        # 3. 登记入场请求、查找驻留槽位并向各 AttentionBackend 应用 KV/State 增量。
        items: list[tuple[Union[NewRequestExec, CachedRequestExec], int]] = []
        deltas_by_group: list[list[tuple[int, bool, GroupSlotDelta]]] = [[] for _ in self.attn_backends]

        for req in plan.new_requests:
            slot = self.request_slots.add_request(req.request_id, req.prompt_token_ids)
            items.append((req, slot))
            for delta in req.slots:
                deltas_by_group[delta.local_group_id].append((slot, True, delta))

        for req in plan.cached_requests:
            slot = self.request_slots.get_slot(req.request_id)
            items.append((req, slot))
            for delta in req.slot_deltas:
                deltas_by_group[delta.local_group_id].append((slot, False, delta))

        for gid, backend in enumerate(self.attn_backends):
            if deltas_by_group[gid]:
                backend.apply_deltas(deltas_by_group[gid])

        if not items:
            if self.rank == self.output_rank:
                return WorkerOutput(step_id=plan.step_id, rank=self.rank, items=[])
            return None

        # 4. 翻译为 5 个通用扁平张量，组装各组算子元数据并执行纯模型前向。
        batch, sampled_req_slots = self._build_step_batch(items)
        hidden_states = self._run_forward(batch)

        # 5. 仅对 sample=True 请求计算 logits、跨 TP 广播采样结果并原地写回 last_sampled_token。
        sampled_tokens_gpu: Optional[torch.Tensor] = None
        if sampled_req_slots:
            sampled_hidden = hidden_states.index_select(0, batch.logits_indices)
            logits = self.model.compute_logits(sampled_hidden)
            sampled_tokens_gpu = self.sampler(logits, output_rank=self.output_rank)
            self.request_slots.update_sampled_tokens(sampled_req_slots, sampled_tokens_gpu)

        # 6. 仅 output_rank 执行唯一一次小张量 D2H 并封装 WorkerOutput 回包。
        if self.rank != self.output_rank:
            return None

        tokens_cpu = sampled_tokens_gpu.tolist() if sampled_tokens_gpu is not None else []
        out_items: list[WorkerItemOutput] = []
        cursor = 0
        for req, _slot in items:
            if req.sample:
                out_toks = [int(tokens_cpu[cursor])]
                cursor += 1
            else:
                out_toks = []
            out_items.append(
                WorkerItemOutput(
                    request_id=req.request_id,
                    confirmed_end=req.end,
                    output_tokens=out_toks,
                    failed=False,
                )
            )
        return WorkerOutput(step_id=plan.step_id, rank=self.rank, items=out_items)
