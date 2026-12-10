"""GPU ModelRunner: model loading, KV pool probing/init, and ExecutionPlan execution."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Union

import laoyao_ops
import torch
import torch.distributed as dist

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase
from laoyao_infer.attention.kda_attn import KdaBackend
from laoyao_infer.distributed.parallel_state import get_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
    EpStepMeta,
    ExecutionKind,
    ExecutionPlan,
    GraphMode,
    GroupSlotDelta,
    KVInitPlan,
    KVTransferOp,
    NewRequestExec,
    PoolTier,
    TransferResult,
    WorkerItemOutput,
    WorkerOutput,
    WorkerSpec,
)
from laoyao_infer.kernels import copy_kv_pages
from laoyao_infer.kv_pool import GroupPoolSpec, KVPoolStore, PhysicalKVPool
from laoyao_infer.layers.latent_moe import LatentMoE
from laoyao_infer.layers.sampler import Sampler
from laoyao_infer.models.registry import build_model, load_model_config, resolve_dtype
from laoyao_infer.spec_decode import Speculator, create_speculator
from laoyao_infer.weights.weight_loader import iter_safetensors_weights
from laoyao_infer.worker.cuda_graph_runner import (
    CudaGraphRunner,
    default_decode_capture_sizes,
    validate_capture_sizes,
)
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
    linear_state_slots: int = 0
    linear_state_memory_fraction: float = 0.25
    dram_kv_gb: float = 0.0
    dram_kv_blocks: int = 0
    profile_num_tokens: int = 256
    ep_max_tokens: Optional[int] = None
    enable_cuda_graph: bool = False
    cuda_graph_capture_sizes: Optional[Sequence[int]] = None
    dtype: Optional[str] = None
    role: str = "hybrid"
    speculative_model_path: str = ""
    num_speculative_tokens: int = 0


@dataclass(frozen=True)
class _StepTransferState:
    transfer_ids: list[int]
    has_sharded_transfer: bool


class ModelRunner:
    """Executes C++ ExecutionPlans on one GPU rank in Eager or Full Decode CUDA Graph mode."""

    def __init__(self, config: WorkerConfig, output_rank: int = 0, *, sync_after_step: bool = False) -> None:
        if config.page_size <= 0:
            raise ValueError("page_size must be positive")
        if not (0.0 < config.gpu_memory_utilization <= 1.0):
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if config.linear_state_slots < 0:
            raise ValueError("linear_state_slots must be non-negative")
        if not math.isfinite(config.linear_state_memory_fraction) or not (
            0.0 <= config.linear_state_memory_fraction < 1.0
        ):
            raise ValueError("linear_state_memory_fraction must be in [0, 1)")
        if not math.isfinite(config.dram_kv_gb) or config.dram_kv_gb < 0.0:
            raise ValueError("dram_kv_gb must be finite and non-negative")
        if config.dram_kv_blocks < 0:
            raise ValueError("dram_kv_blocks must be non-negative")
        if config.role not in ("hybrid", "prefill", "decode"):
            raise ValueError(f"role must be 'hybrid', 'prefill', or 'decode', got {config.role!r}")
        if bool(config.speculative_model_path) != (config.num_speculative_tokens > 0):
            raise ValueError(
                "speculative_model_path and num_speculative_tokens > 0 must both be set or both unset"
            )

        ps = get_parallel_state()
        self.config = config
        self.rank = ps.rank
        self.output_rank = output_rank
        self._sync_after_step = sync_after_step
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
        key_filter = getattr(self.model, "should_load_weight", None)
        self.model.load_weights(
            iter_safetensors_weights(config.model_path, key_filter=key_filter, rank=ps.rank, world_size=ps.world_size)
        )

        self.target_attn_backends: list[AttentionBackend] = []
        self.attn_backends: list[AttentionBackend] = []
        self._group_layers_into_backends()

        self.speculator: Optional[Speculator] = None
        self.decode_tokens_per_req = 1
        if config.speculative_model_path:
            self.decode_tokens_per_req = 1 + config.num_speculative_tokens
            for backend in self.target_attn_backends:
                if isinstance(backend, KdaBackend):
                    backend.configure_speculative(self.decode_tokens_per_req)
            self.speculator = create_speculator(
                speculative_model_path=config.speculative_model_path,
                num_speculative_tokens=config.num_speculative_tokens,
                role=config.role,
                target_model=self.model,
                target_config=self.model_config,
                target_attn_backends=self.target_attn_backends,
                max_model_len=self.max_model_len,
                dtype=self.dtype,
                device=self.device,
                output_rank=output_rank,
            )
            if self.speculator.aux_hidden_layer_ids:
                setter = getattr(self.model, "set_aux_hidden_layer_ids", None)
                if setter is None:
                    raise RuntimeError(
                        f"target model {type(self.model).__name__} does not support aux_hidden_layer_ids tapping"
                    )
                setter(self.speculator.aux_hidden_layer_ids)
            self.attn_backends = self.target_attn_backends + self.speculator.attention_backends()
        else:
            self.attn_backends = list(self.target_attn_backends)

        self._ep_symm_buffers: list[Any] = []
        self._init_ep_buffers()

        self.sampler = Sampler()
        self.request_slots = RequestSlots(
            config.max_reqs,
            self.device,
            num_speculative_tokens=config.num_speculative_tokens,
            max_model_len=self.max_model_len,
        )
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
        if config.enable_cuda_graph:
            self.cuda_graph_capture_sizes: tuple[int, ...] = (
                validate_capture_sizes(config.cuda_graph_capture_sizes, config.max_reqs)
                if config.cuda_graph_capture_sizes is not None
                else default_decode_capture_sizes(config.max_reqs)
            )
        else:
            if config.cuda_graph_capture_sizes is not None:
                raise ValueError("cuda_graph_capture_sizes requires enable_cuda_graph=True")
            self.cuda_graph_capture_sizes = ()
        self.cuda_graph_runner: Optional[CudaGraphRunner] = None
        self._kv_initialized = False
        self.kv_pool_store: Optional[KVPoolStore] = None
        self._transfer_stream: Optional[torch.cuda.Stream] = None
        self._ev_h2d_done: Optional[torch.cuda.Event] = None
        self._ev_before_xfer: Optional[torch.cuda.Event] = None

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

        self.target_attn_backends = [
            layers[0].create_backend(layers, self.dtype, self.device) for layers in grouped_layers
        ]

    def _init_ep_buffers(self) -> None:
        """Allocate shared NVLink MegaMoE symmetric buffers before KV profiling so HBM budget stays exact."""
        ps = get_parallel_state()
        if ps.ep_size <= 1:
            return
        moe_layers = [m for m in self.model.modules() if isinstance(m, LatentMoE)]
        if not moe_layers:
            return
        if self.config.ep_max_tokens is not None:
            if self.config.ep_max_tokens <= 0:
                raise ValueError(f"ep_max_tokens must be positive, got {self.config.ep_max_tokens}")
            max_tokens = self.config.ep_max_tokens
        else:
            decode_tok_budget = self.config.max_reqs * self.decode_tokens_per_req
            max_tokens = min(self.max_model_len, max(decode_tok_budget, self.config.profile_num_tokens, 512), max(2048, decode_tok_budget))

        by_shape: dict[tuple[int, int, int, int], Any] = {}
        for moe in moe_layers:
            key = (moe.latent_size, moe.moe_intermediate_size, moe.num_local_experts, moe.top_k)
            buf = by_shape.get(key)
            if buf is None:
                buf = laoyao_ops.create_mxfp4_mega_moe_buffer(
                    ps.ep_group,
                    max_num_tokens=max_tokens,
                    hidden_size=moe.latent_size,
                    intermediate_size=moe.moe_intermediate_size,
                    num_local_experts=moe.num_local_experts,
                    top_k=moe.top_k,
                    device=self.device,
                )
                by_shape[key] = buf
                self._ep_symm_buffers.append(buf)
            moe.bind_symm_buffer(buf)

    def _group_pool_specs(self, page_size: int) -> list[GroupPoolSpec]:
        return [
            GroupPoolSpec(
                cache_group=b.cache_group_spec(),
                num_layers=b.num_layers,
                page_bytes_per_layer=b.page_bytes_per_layer(page_size),
                tp_shared_dram=b.tp_shared_kv(),
            )
            for b in self.attn_backends
        ]

    @torch.inference_mode()
    def _profile_activation_peak(self) -> int:
        max_cg_bs = self.cuda_graph_capture_sizes[-1] if self.cuda_graph_capture_sizes else 0
        profile_tokens = max(
            1,
            min(max(self.config.profile_num_tokens, max_cg_bs * self.decode_tokens_per_req), self.max_model_len),
        )
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        before_alloc = torch.cuda.memory_allocated(self.device)

        dummy_ids = torch.zeros((profile_tokens,), dtype=torch.long, device=self.device)
        dummy_pos = torch.arange(profile_tokens, dtype=torch.int32, device=self.device)
        ps = get_parallel_state()
        ep_meta = (
            EpStepMeta(padded_tokens=(profile_tokens + ps.tp_size - 1) // ps.tp_size)
            if ps.ep_size > 1
            else None
        )
        ctx = ForwardContext(attn_backends=self.target_attn_backends, attn_metadata=[], is_profile=True, ep_meta=ep_meta)
        with set_forward_context(ctx):
            hidden = self.model(dummy_ids, dummy_pos)
            _ = self.model.compute_logits(hidden[:1])
        torch.cuda.synchronize(self.device)

        peak = max(0, torch.cuda.max_memory_allocated(self.device) - before_alloc)
        del dummy_ids, dummy_pos, hidden, _
        torch.cuda.empty_cache()

        decode_bs_peak = max_cg_bs if max_cg_bs > 0 else self.config.max_reqs
        extra_ws = sum(
            b.profile_workspace_bytes(decode_bs_peak, self.max_model_len, self.config.page_size)
            for b in self.attn_backends
        )
        if self.speculator is not None:
            extra_ws += self.speculator.profile_workspace_bytes(self.config.max_reqs, max_cg_bs)
        return peak + extra_ws

    @torch.inference_mode()
    def probe_worker_spec(self) -> WorkerSpec:
        """Profile activation peak and delegate local HBM/DRAM pool sizing to KVPoolStore."""
        ps = get_parallel_state()
        return KVPoolStore.build_worker_spec(
            rank=self.rank,
            page_size=self.config.page_size,
            group_specs=self._group_pool_specs(self.config.page_size),
            device=self.device,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            activation_peak_bytes=self._profile_activation_peak(),
            max_reqs=self.config.max_reqs,
            max_model_len=self.max_model_len,
            max_blocks=self.config.max_blocks,
            linear_state_slots=self.config.linear_state_slots,
            linear_state_memory_fraction=self.config.linear_state_memory_fraction,
            dram_kv_gb=self.config.dram_kv_gb,
            dram_kv_blocks=self.config.dram_kv_blocks,
            tp_size=ps.tp_size,
            pp_size=ps.pp_size,
            cp_size=ps.cp_size,
        )

    def init_kv(self, init_plan: KVInitPlan, shm_fds: Sequence[int] = ()) -> None:
        """Allocate Layer-First HBM/DRAM pools via KVPoolStore and bind zero-copy views to each backend."""
        if self._kv_initialized:
            raise RuntimeError("init_kv already called")
        if init_plan.rank != self.rank:
            raise ValueError(f"KVInitPlan rank ({init_plan.rank}) != worker rank ({self.rank})")
        if init_plan.page_size != self.config.page_size:
            raise ValueError(f"KVInitPlan page_size ({init_plan.page_size}) != config ({self.config.page_size})")

        store = KVPoolStore.allocate_for_groups(
            init_plan, self._group_pool_specs(init_plan.page_size), self.device, shm_fds
        )
        cg_runner: Optional[CudaGraphRunner] = None
        try:
            for gid, backend in enumerate(self.attn_backends):
                backend.init_pool(store.get(gid), init_plan.page_size, self.config.max_reqs, self.max_model_len)
            if self.speculator is not None:
                self.speculator.init_post_kv(self.config.max_reqs, self.max_model_len, init_plan.page_size)
            if self.cuda_graph_capture_sizes:
                cg_runner = CudaGraphRunner(
                    self.model,
                    self.target_attn_backends,
                    self.cuda_graph_capture_sizes,
                    int(self.model_config["hidden_size"]),
                    self.dtype,
                    self.device,
                    q_per_req=self.decode_tokens_per_req,
                    aux_hidden_size=self.speculator.aux_hidden_size if self.speculator is not None else 0,
                )
                cg_runner.capture()
                if self.speculator is not None:
                    self.speculator.capture_cuda_graphs(self.cuda_graph_capture_sizes, cg_runner.graph_pool)
        except Exception:
            if self.speculator is not None:
                self.speculator.close()
            if cg_runner is not None:
                cg_runner.close()
            for backend in self.attn_backends:
                backend.release_pool()
            store.close()
            raise

        self.cuda_graph_runner = cg_runner
        self.kv_pool_store = store
        self._kv_initialized = True

    def close(self) -> None:
        """Destroy captured graphs first, then release EP buffers, KV pools, and pinned HostDRAM."""
        if self._transfer_stream is not None:
            self._transfer_stream.synchronize()
            self._transfer_stream = None
            self._ev_h2d_done = None
            self._ev_before_xfer = None
        if self.speculator is not None:
            self.speculator.close()
        if self.cuda_graph_runner is not None:
            self.cuda_graph_runner.close()
            self.cuda_graph_runner = None
        if self._ep_symm_buffers:
            torch.cuda.synchronize(self.device)
            for module in self.model.modules():
                if isinstance(module, LatentMoE):
                    module.bind_symm_buffer(None)
            self._ep_symm_buffers.clear()
        for backend in self.attn_backends:
            backend.release_pool()
        if self.kv_pool_store is not None:
            self.kv_pool_store.close()
            self.kv_pool_store = None
        self._kv_initialized = False

    def _run_forward(
        self,
        batch: StepBatch,
        *,
        ep_meta: Optional[EpStepMeta] = None,
        is_dummy: bool = False,
        aux_hidden_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ps = get_parallel_state()
        if ps.ep_size > 1:
            min_chunk = (batch.input_ids.shape[0] + ps.tp_size - 1) // ps.tp_size
            if ep_meta is None or ep_meta.padded_tokens < min_chunk:
                raise ValueError(
                    f"ep_meta ({ep_meta}) missing or padded_tokens < required local chunk ({min_chunk}) on rank {self.rank}"
                )
        attn_meta = [b.prepare_metadata(batch) for b in self.target_attn_backends]
        ctx = ForwardContext(
            attn_backends=self.target_attn_backends,
            attn_metadata=attn_meta,
            is_profile=False,
            is_dummy=is_dummy,
            ep_meta=ep_meta if ps.ep_size > 1 else None,
            aux_hidden_out=aux_hidden_out,
        )
        with set_forward_context(ctx):
            return self.model(batch.input_ids, batch.positions)

    def _build_step_batch(
        self, items: list[tuple[Union[NewRequestExec, CachedRequestExec], int]]
    ) -> tuple[StepBatch, list[int], list[int]]:
        req_slots_cpu: list[int] = []
        q_lens_cpu: list[int] = []
        seq_lens_cpu: list[int] = []
        cu_seqlens_cpu: list[int] = [0]
        logits_indices_cpu: list[int] = []
        sampled_req_slots: list[int] = []
        sampled_positions: list[int] = []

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
                sampled_positions.append(req.end)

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
        return batch, sampled_req_slots, sampled_positions

    def _start_local_transfers(self, transfers: Sequence[KVTransferOp]) -> Optional[_StepTransferState]:
        """Launch H2D (Promote) before Forward and overlap D2H (Demote) on the dedicated DMA stream."""
        if not transfers:
            return None
        assert self.kv_pool_store is not None
        if self._transfer_stream is None:
            self._transfer_stream = torch.cuda.Stream(device=self.device)
            self._ev_h2d_done = torch.cuda.Event()
            self._ev_before_xfer = torch.cuda.Event()
        assert self._ev_h2d_done is not None and self._ev_before_xfer is not None

        h2d_by_pair: dict[tuple[int, int], tuple[PhysicalKVPool, PhysicalKVPool, list[tuple[int, int]]]] = {}
        d2h_by_pair: dict[tuple[int, int], tuple[PhysicalKVPool, PhysicalKVPool, list[tuple[int, int]]]] = {}
        seen_ids: set[int] = set()
        transfer_ids: list[int] = []
        has_sharded = False

        for op in transfers:
            if op.transfer_id not in seen_ids:
                seen_ids.add(op.transfer_id)
                transfer_ids.append(op.transfer_id)
            src_pool = self.kv_pool_store.get(op.src_local_pool_id)
            dst_pool = self.kv_pool_store.get(op.dst_local_pool_id)
            if not dst_pool.tp_shared:
                has_sharded = True
            target = d2h_by_pair if dst_pool.tier == PoolTier.HOST_DRAM else h2d_by_pair
            key = (op.src_local_pool_id, op.dst_local_pool_id)
            entry = target.get(key)
            if entry is None:
                target[key] = (src_pool, dst_pool, [(op.src_page_id, op.dst_page_id)])
            else:
                entry[2].append((op.src_page_id, op.dst_page_id))

        compute_stream = torch.cuda.current_stream(self.device)
        # 在本步前向与 H2D wait 之前打点：保证 H2D 不覆写前序在途读页、D2H 读到前序写完的热页，且 D2H 与本步前向并行。
        self._ev_before_xfer.record(compute_stream)
        self._transfer_stream.wait_event(self._ev_before_xfer)
        if h2d_by_pair:
            copy_kv_pages(list(h2d_by_pair.values()), stream=self._transfer_stream)
            self._ev_h2d_done.record(self._transfer_stream)
            compute_stream.wait_event(self._ev_h2d_done)
        if d2h_by_pair:
            copy_kv_pages(list(d2h_by_pair.values()), stream=self._transfer_stream)

        return _StepTransferState(transfer_ids=transfer_ids, has_sharded_transfer=has_sharded)

    def _finish_local_transfers(self, state: Optional[_StepTransferState]) -> list[TransferResult]:
        """Wait for DMA stream completion (and TP shard barrier when needed) before returning transfer acks."""
        if state is None:
            return []
        assert self._transfer_stream is not None
        self._transfer_stream.synchronize()
        ps = get_parallel_state()
        if ps.tp_size > 1 and state.has_sharded_transfer:
            dist.barrier(group=ps.tp_group)
        if self.rank != self.output_rank:
            return []
        return [TransferResult(transfer_id=tid, success=True) for tid in state.transfer_ids]

    @torch.inference_mode()
    def execute_plan(self, plan: ExecutionPlan) -> Optional[WorkerOutput]:
        """Execute one ExecutionPlan step and return WorkerOutput on output_rank (None for Cleanup/Dummy/non-output)."""
        if not self._kv_initialized:
            raise RuntimeError("init_kv must complete before execute_plan")

        # 0. 若上步有副流异步提交（如 KDA RecoverSSM Commit），先以 GPU Event 同步至主流再动任何槽位或前向。
        if self.speculator is not None:
            self.speculator.sync_before_target_step()

        # 1. 先释放退场请求槽位（支持同步同名 request_id 重入），随后启动本步本地 HBM<->DRAM 搬运。
        if plan.finished_request_ids:
            freed = self.request_slots.free_requests(plan.finished_request_ids)
            if freed:
                for backend in self.attn_backends:
                    backend.free_slots(freed)
                if self.speculator is not None:
                    self.speculator.free_requests(freed)

        xfer_state = self._start_local_transfers(plan.transfers)
        if plan.kind == ExecutionKind.CLEANUP:
            done_xfers = self._finish_local_transfers(xfer_state)
            if done_xfers:
                return WorkerOutput(step_id=plan.step_id, rank=self.rank, items=[], completed_transfers=done_xfers)
            return None

        use_graph = plan.graph_meta is not None and plan.graph_meta.mode == GraphMode.FULL
        if use_graph and self.cuda_graph_runner is None:
            raise RuntimeError("ExecutionPlan requested GraphMode.FULL but ModelRunner has CUDA Graph disabled")

        # 2. Dummy 步走完模型前向以配合多卡集合通信（Graph 锁步下直接回放对应 bucket 且全行 is_padding=True），仅携带搬运时回包。
        if plan.kind == ExecutionKind.DUMMY:
            if use_graph:
                assert plan.graph_meta is not None and self.cuda_graph_runner is not None
                _ = self.cuda_graph_runner.replay(plan.graph_meta.padded_bs, 0, None, ep_meta=plan.ep_meta)
            else:
                _ = self._run_forward(self._dummy_batch, ep_meta=plan.ep_meta, is_dummy=True)
            done_xfers = self._finish_local_transfers(xfer_state)
            if done_xfers:
                return WorkerOutput(step_id=plan.step_id, rank=self.rank, items=[], completed_transfers=done_xfers)
            return None

        # 3. 登记入场请求、查找驻留槽位并向各 AttentionBackend 应用 KV/State 增量。
        items: list[tuple[Union[NewRequestExec, CachedRequestExec], int]] = []
        deltas_by_group: list[list[tuple[int, bool, GroupSlotDelta]]] = [[] for _ in self.attn_backends]

        for req in plan.new_requests:
            slot = self.request_slots.add_request(
                req.request_id,
                req.prompt_token_ids,
                initial_decode_token=req.initial_decode_token,
                sampling=req.sampling,
                max_new_tokens=req.max_new_tokens,
                is_decode_without_handoff=(plan.kind == ExecutionKind.DECODE and req.initial_decode_token is None),
            )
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
            done_xfers = self._finish_local_transfers(xfer_state)
            if self.rank == self.output_rank:
                return WorkerOutput(step_id=plan.step_id, rank=self.rank, items=[], completed_transfers=done_xfers)
            return None

        # 4a. 启用 MTP 的 Decode 步：GPU 自治统一 Q=1+K Target Verify -> 拒绝采样 -> 副流状态提交 ∥ Draft。
        if self.speculator is not None and plan.kind == ExecutionKind.DECODE:
            req_slots_cpu: list[int] = []
            seq_lens_upper_cpu: list[int] = []
            for req, slot in items:
                q_len = req.end - req.begin
                p_len = self.request_slots.prompt_len(slot)
                if req.begin < p_len or q_len <= 0 or q_len > self.decode_tokens_per_req:
                    raise ValueError(
                        f"MTP decode request {req.request_id} range [{req.begin}, {req.end}) invalid "
                        f"(prompt_len={p_len}, decode_tokens_per_req={self.decode_tokens_per_req})"
                    )
                if req.end > self.max_model_len:
                    raise ValueError(
                        f"request {req.request_id} end ({req.end}) exceeds max_model_len ({self.max_model_len})"
                    )
                req_slots_cpu.append(slot)
                seq_lens_upper_cpu.append(req.end)

            batch = self.speculator.prepare_verify_batch(req_slots_cpu, seq_lens_upper_cpu, self.request_slots)
            if use_graph:
                assert plan.graph_meta is not None and self.cuda_graph_runner is not None
                hidden_states = self.cuda_graph_runner.replay(
                    plan.graph_meta.padded_bs, len(items), batch, ep_meta=plan.ep_meta
                )
                aux_hidden = self.cuda_graph_runner.last_aux_hidden(len(items))
                graph_bs: Optional[int] = plan.graph_meta.padded_bs
            else:
                aux_hidden = (
                    torch.empty(
                        (batch.input_ids.shape[0], self.speculator.aux_hidden_size),
                        dtype=self.dtype,
                        device=self.device,
                    )
                    if self.speculator.aux_hidden_size > 0
                    else None
                )
                hidden_states = self._run_forward(
                    batch, ep_meta=plan.ep_meta, is_dummy=False, aux_hidden_out=aux_hidden
                )
                graph_bs = None

            verify_res = self.speculator.verify_and_draft(
                batch,
                hidden_states,
                aux_hidden,
                self.request_slots,
                graph_bs=graph_bs,
                output_rank=self.output_rank,
            )
            if self._sync_after_step:
                self.speculator.sync_before_target_step()
                if self.rank != self.output_rank:
                    torch.cuda.current_stream(self.device).synchronize()
            done_xfers = self._finish_local_transfers(xfer_state)
            if self.rank != self.output_rank:
                return None

            packed_out = torch.cat(
                (
                    verify_res.confirmed_ends.unsqueeze(1),
                    verify_res.commit_lens.unsqueeze(1),
                    verify_res.accepted_tokens,
                ),
                dim=1,
            ).tolist()
            out_items = [
                WorkerItemOutput(
                    request_id=req.request_id,
                    confirmed_end=int(row[0]),
                    output_tokens=[int(t) for t in row[2 : 2 + int(row[1])]],
                    failed=False,
                )
                for (req, _slot), row in zip(items, packed_out)
            ]
            return WorkerOutput(
                step_id=plan.step_id, rank=self.rank, items=out_items, completed_transfers=done_xfers
            )

        # 4b. 常规路径（非 MTP 全流程 & MTP 的 Prefill 步）：按控制面决策走 Full CUDA Graph 回放或 Eager 前向。
        batch, sampled_req_slots, sampled_positions = self._build_step_batch(items)
        aux_hidden_prefill: Optional[torch.Tensor] = None
        if use_graph:
            assert plan.graph_meta is not None and self.cuda_graph_runner is not None
            if not batch.is_decode:
                raise RuntimeError("GraphMode.FULL requires a pure decode batch")
            hidden_states = self.cuda_graph_runner.replay(
                plan.graph_meta.padded_bs, len(items), batch, ep_meta=plan.ep_meta
            )
        else:
            if self.speculator is not None and self.speculator.aux_hidden_size > 0:
                aux_hidden_prefill = torch.empty(
                    (batch.input_ids.shape[0], self.speculator.aux_hidden_size),
                    dtype=self.dtype,
                    device=self.device,
                )
            hidden_states = self._run_forward(
                batch, ep_meta=plan.ep_meta, is_dummy=False, aux_hidden_out=aux_hidden_prefill
            )

        # 5. 仅对 sample=True 请求计算 logits、跨 TP 广播采样结果并原地写回 last_sampled_token。
        sampled_tokens_gpu: Optional[torch.Tensor] = None
        if sampled_req_slots:
            sampled_hidden = hidden_states.index_select(0, batch.logits_indices)
            logits = self.model.compute_logits(sampled_hidden)
            sampling_meta = (
                self.request_slots.sampling_metadata(sampled_req_slots, sampled_positions)
                if self.rank == self.output_rank
                else None
            )
            sampled_tokens_gpu = self.sampler(logits, output_rank=self.output_rank, meta=sampling_meta)
            self.request_slots.update_sampled_tokens(sampled_req_slots, sampled_tokens_gpu)

        if self.speculator is not None:
            self.speculator.on_prefill_step(
                batch,
                hidden_states,
                aux_hidden_prefill,
                sampled_req_slots,
                sampled_tokens_gpu,
                self.request_slots,
            )

        # 6. 跨实例 KV 传输启用时确保本卡写入的 KV 在前向返回前对 RDMA 可见（output_rank 有采样时由 tolist 隐式同步）。
        if self._sync_after_step and (self.rank != self.output_rank or sampled_tokens_gpu is None):
            torch.cuda.current_stream(self.device).synchronize()

        done_xfers = self._finish_local_transfers(xfer_state)

        # 7. 仅 output_rank 执行唯一一次小张量 D2H 并封装 WorkerOutput 回包。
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
        return WorkerOutput(
            step_id=plan.step_id, rank=self.rank, items=out_items, completed_transfers=done_xfers
        )
