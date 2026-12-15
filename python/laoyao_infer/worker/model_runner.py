"""GPU ModelRunner: model loading, KV pool probing/init, and ExecutionPlan execution."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any, Optional, Sequence, Union

import laoyao_ops
import torch
import torch.distributed as dist

from laoyao_infer.attention.base import AttentionBackend, AttentionLayerBase, CacheDtypeConfig
from laoyao_infer.attention.kda_attn import KdaAttention, KdaBackend
from laoyao_infer.attention.mla_dsa_attn import MlaDsaBackend
from laoyao_infer.distributed.parallel_state import (
    LamportCommChannel,
    PingPongMcBuffer,
    create_lamport_comm_channel,
    cuda_stream_priorities,
    get_parallel_state,
)
from laoyao_infer.distributed.pcp_layout import PcpStepLayout, partition_step_batch
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
    EpStepMeta,
    ExecutionKind,
    ExecutionPlan,
    GraphMode,
    GroupSlotDelta,
    KVInitPlan,
    NewRequestExec,
    TransferResult,
    WorkerItemOutput,
    WorkerOutput,
    WorkerSpec,
)
from laoyao_infer.kv_pool import GroupPoolSpec, KVPoolStore, detect_gpu_numa_node
from laoyao_infer.layers.latent_moe import LatentMoE, build_shared_weight_ag_dst_idx
from laoyao_infer.layers.mxfp8_proj import is_mxfp8_linear
from laoyao_infer.layers.sampler import Sampler
from laoyao_infer.models.registry import build_model, load_model_config, resolve_dtype
from laoyao_infer.spec_decode import Speculator, create_speculator
from laoyao_infer.weights.dummy_loader import initialize_dummy_weights
from laoyao_infer.weights.weight_loader import iter_safetensors_weights
from laoyao_infer.worker.async_output import AsyncOutputSender
from laoyao_infer.worker.cuda_graph_runner import (
    CudaGraphRunner,
    default_decode_capture_sizes,
    validate_capture_sizes,
)
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch, set_forward_context
from laoyao_infer.worker.local_transfer_executor import LocalTransferExecutor, StepTransferHandles
from laoyao_infer.worker.multimodal import MultimodalRuntime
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
    kda_decode_checkpoints: bool = True
    dram_kv_gb: float = 0.0
    dram_kv_blocks: int = 0
    enable_hisparse: bool = False
    hisparse_host_pool_gb: float = 0.0
    hisparse_hot_tokens_per_req: int = 0
    profile_num_tokens: int = 256
    ep_max_tokens: Optional[int] = None
    enable_cuda_graph: bool = False
    cuda_graph_capture_sizes: Optional[Sequence[int]] = None
    dtype: Optional[str] = None
    load_format: str = "auto"
    zero_init_kv: bool = False
    kv_cache_dtype: str = "auto"
    indexer_kv_dtype: str = "auto"
    linear_state_dtype: str = "auto"
    draft_kv_cache_dtype: str = "auto"
    proj_fp8: str = "none"
    role: str = "hybrid"
    speculative_model_path: str = ""
    num_speculative_tokens: int = 0
    speculative_rejection_method: str = "strict"


class ModelRunner:
    """Executes C++ ExecutionPlans on one GPU rank in Eager or Full Decode CUDA Graph mode."""

    def __init__(self, config: WorkerConfig, output_rank: int = 0, *, kv_transfer_enabled: bool = False) -> None:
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
        if not math.isfinite(config.hisparse_host_pool_gb) or config.hisparse_host_pool_gb < 0.0:
            raise ValueError("hisparse_host_pool_gb must be finite and non-negative")
        if config.hisparse_hot_tokens_per_req < 0 or config.hisparse_hot_tokens_per_req > 32768:
            raise ValueError("hisparse_hot_tokens_per_req must be in [0, 32768]")
        if config.role not in ("hybrid", "prefill", "decode"):
            raise ValueError(f"role must be 'hybrid', 'prefill', or 'decode', got {config.role!r}")
        if config.load_format not in ("auto", "dummy"):
            raise ValueError(f"load_format must be 'auto' or 'dummy', got {config.load_format!r}")
        if config.proj_fp8 not in ("none", "mxfp8"):
            raise ValueError(f"proj_fp8 must be 'none' or 'mxfp8', got {config.proj_fp8!r}")
        if bool(config.speculative_model_path) != (config.num_speculative_tokens > 0):
            raise ValueError(
                "speculative_model_path and num_speculative_tokens > 0 must both be set or both unset"
            )
        if config.speculative_rejection_method not in ("strict", "block"):
            raise ValueError(
                f"speculative_rejection_method must be 'strict' or 'block', got {config.speculative_rejection_method!r}"
            )
        if config.speculative_rejection_method != "strict" and not config.speculative_model_path:
            raise ValueError(
                f"speculative_rejection_method={config.speculative_rejection_method!r} requires speculative_model_path"
            )

        ps = get_parallel_state()
        self.config = config
        self.rank = ps.rank
        self.output_rank = output_rank
        self._kv_transfer_enabled = kv_transfer_enabled
        self.device = torch.device("cuda", torch.cuda.current_device())
        _, self._compute_prio, self._prefetch_prio = cuda_stream_priorities(self.device)
        self._prev_stream: Optional[torch.cuda.Stream] = None
        self._compute_stream: Optional[torch.cuda.Stream] = None
        if self._compute_prio < 0:
            prev_stream = torch.cuda.current_stream(self.device)
            if prev_stream == torch.cuda.default_stream(self.device):
                promoted = torch.cuda.Stream(device=self.device, priority=self._compute_prio)
                promoted.wait_stream(prev_stream)
                torch.cuda.set_stream(promoted)
                self._prev_stream = prev_stream
                self._compute_stream = promoted
        self._kv_ready_lock = threading.Lock()
        self._kv_ready_ring: list[torch.cuda.Event] = [torch.cuda.Event(blocking=True) for _ in range(8)]
        self._kv_ready_idx = 0
        self._latest_kv_events: tuple[torch.cuda.Event, ...] = ()
        # 常规纯 Decode 零可分页 H2D 环形锁页缓冲（[3, max_reqs]: req_slots, positions, seq_lens）与静态索引。
        self._decode_pinned_ring: list[torch.Tensor] = [
            torch.zeros((3, config.max_reqs), dtype=torch.int32, pin_memory=True) for _ in range(4)
        ]
        self._decode_pinned_np = [t.numpy() for t in self._decode_pinned_ring]
        self._decode_pinned_idx = 0
        self._decode_cu_seqlens = torch.arange(0, config.max_reqs + 1, dtype=torch.int32, device=self.device)
        self._decode_logits_idx = torch.arange(0, config.max_reqs, dtype=torch.long, device=self.device)

        self.model_config = load_model_config(config.model_path)
        self.dtype = resolve_dtype(self.model_config, config.dtype)
        model_max_pos = int(self.model_config.get("max_position_embeddings", 4096))
        if config.max_model_len is not None:
            if config.max_model_len <= 0 or config.max_model_len > model_max_pos:
                raise ValueError(f"max_model_len ({config.max_model_len}) out of range [1, {model_max_pos}]")
            self.max_model_len = config.max_model_len
        else:
            self.max_model_len = model_max_pos

        cache_dtypes = CacheDtypeConfig(
            kv_cache_dtype=config.kv_cache_dtype,
            indexer_kv_dtype=config.indexer_kv_dtype,
            linear_state_dtype=config.linear_state_dtype,
        )
        self.model = build_model(
            self.model_config,
            self.device,
            config.dtype,
            cache_dtypes,
            load_vision=(config.role != "decode"),
            proj_fp8=config.proj_fp8,
        )
        self.model.eval()
        if config.load_format == "dummy":
            initialize_dummy_weights(self.model)
        else:
            key_filter = getattr(self.model, "should_load_weight", None)
            self.model.load_weights(
                iter_safetensors_weights(
                    config.model_path, key_filter=key_filter, rank=ps.rank, world_size=ps.world_size
                )
            )
        if config.proj_fp8 == "mxfp8":
            quant_fn = getattr(self.model, "quantize_projections_mxfp8", None)
            if quant_fn is None:
                raise RuntimeError(f"model {type(self.model).__name__} does not support proj_fp8='mxfp8'")
            # PCP 模式下 shared_experts 走 BF16 权重预取 AG，保持 BF16；DP/非 PCP 下全量量化为 MXFP8。
            quant_fn(quantize_shared_experts=(ps.cp_size == 1))
        self.multimodal = MultimodalRuntime(
            vision_tower=getattr(self.model, "vision_tower", None),
            media_placeholder_token_id=getattr(self.model, "media_placeholder_token_id", None),
            hidden_size=int(self.model_config["hidden_size"]),
            dtype=self.dtype,
            device=self.device,
        )

        self.target_attn_backends: list[AttentionBackend] = []
        self.attn_backends: list[AttentionBackend] = []
        self._target_layer_order: list[tuple[int, int]] = []
        self._group_layers_into_backends()

        self.speculator: Optional[Speculator] = None
        self.decode_tokens_per_req = 1
        if config.speculative_model_path:
            self.decode_tokens_per_req = 1 + config.num_speculative_tokens
            for backend in self.target_attn_backends:
                if isinstance(backend, KdaBackend):
                    backend.configure_speculative(
                        self.decode_tokens_per_req,
                        decode_checkpoints=config.kda_decode_checkpoints,
                    )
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
                draft_kv_cache_dtype=config.draft_kv_cache_dtype,
                load_format=config.load_format,
                rejection_method=config.speculative_rejection_method,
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
            if config.draft_kv_cache_dtype != "auto":
                raise ValueError(
                    f"draft_kv_cache_dtype={config.draft_kv_cache_dtype!r} requires speculative_model_path"
                )
            self.attn_backends = list(self.target_attn_backends)

        if config.enable_hisparse:
            if config.role == "prefill":
                raise ValueError("enable_hisparse cannot be combined with role='prefill'")
            if ps.cp_size > 1:
                raise ValueError("enable_hisparse requires cp_size == 1")
            if ps.pp_size != 1:
                raise ValueError("enable_hisparse requires pp_size == 1")
            if config.hisparse_host_pool_gb <= 0.0:
                raise ValueError("enable_hisparse requires hisparse_host_pool_gb > 0")
            if config.page_size < self.decode_tokens_per_req:
                raise ValueError(
                    f"enable_hisparse requires page_size ({config.page_size}) >= "
                    f"decode_tokens_per_req ({self.decode_tokens_per_req})"
                )
            mla_backends = [b for b in self.target_attn_backends if isinstance(b, MlaDsaBackend)]
            if not mla_backends or any(b.index_kv_format is None or b.index_topk <= 0 for b in mla_backends):
                raise ValueError("enable_hisparse requires a model with DSA sparse MLA attention (index_topk > 0)")
            for b in mla_backends:
                b.configure_hisparse(
                    max_reqs=config.max_reqs,
                    decode_tokens_per_req=self.decode_tokens_per_req,
                    hot_tokens_per_req=config.hisparse_hot_tokens_per_req,
                )

        self._hisparse_executors: list[Any] = [
            b.hisparse_executor
            for b in self.target_attn_backends
            if isinstance(b, MlaDsaBackend) and b.hisparse_executor is not None
        ]
        self._hisparse_backend_indices: list[int] = [
            b_idx
            for b_idx, b in enumerate(self.target_attn_backends)
            if isinstance(b, MlaDsaBackend) and b.hisparse_executor is not None
        ]
        model_layers = getattr(self.model, "layers", None)
        self._last_layer_has_ep: bool = bool(
            model_layers and isinstance(getattr(model_layers[-1], "mlp", None), LatentMoE)
        )
        self._empty_long = torch.empty((0,), dtype=torch.long, device=self.device)

        self._group_map: list[tuple[AttentionBackend, int]] = []
        self._backend_group_ids: list[tuple[int, ...]] = []
        self._num_target_groups: int = 0
        for b_idx, backend in enumerate(self.attn_backends):
            n_sub = len(backend.group_pool_specs(config.page_size))
            start_gid = len(self._group_map)
            gids = tuple(range(start_gid, start_gid + n_sub))
            self._backend_group_ids.append(gids)
            for sub_idx in range(n_sub):
                self._group_map.append((backend, sub_idx))
            if b_idx == len(self.target_attn_backends) - 1:
                self._num_target_groups = len(self._group_map)

        self._ep_symm_buffers: list[Any] = []
        self._shared_ag_mc_buffers: list[PingPongMcBuffer] = []
        self._aux_stream: Optional[torch.cuda.Stream] = None
        self._aux_events: Optional[tuple[torch.cuda.Event, torch.cuda.Event]] = None
        self._down_proj_stream: Optional[torch.cuda.Stream] = None
        self._down_proj_event: Optional[torch.cuda.Event] = None
        self._init_ep_buffers()
        if self._aux_stream is None and any(
            isinstance(b, MlaDsaBackend) and b.index_topk > 0 for b in self.target_attn_backends
        ):
            self._aux_stream = torch.cuda.Stream(device=self.device, priority=self._compute_prio)
            self._aux_events = (torch.cuda.Event(), torch.cuda.Event())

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
        self._transfer_executor: Optional[LocalTransferExecutor] = None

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
            self._target_layer_order.append((group_id, module.local_layer_idx))

        if not grouped_layers:
            raise RuntimeError("model contains no AttentionLayerBase modules")

        self.target_attn_backends = [
            layers[0].create_backend(layers, self.dtype, self.device) for layers in grouped_layers
        ]

    def _init_ep_buffers(self) -> None:
        """Allocate shared NVLink MegaMoE & Lamport symmetric buffers before KV profiling so HBM budget stays exact."""
        ps = get_parallel_state()
        if ps.lockstep_group_size <= 1:
            return
        moe_layers = [m for m in self.model.modules() if isinstance(m, LatentMoE)]
        kda_cross_dp = ps.kda_cross_dp and any(isinstance(m, KdaAttention) for m in self.model.modules())
        shared_over_ep = ps.ep_size > 1 and any(moe.shard_shared_over_ep for moe in moe_layers)

        # 按通信组 rank 集合去重分配隔离通道（64 MiB 3-stage data + 32 MiB 2-stage MC gemm_rs + 64 KiB meta），
        # 避免 Direct<->MC 模式切换 barrier 与 int32 元数据 AG 触发 1-CTA 大缓冲脏清零。
        channels_by_ranks: dict[tuple[int, ...], LamportCommChannel] = {}
        kda_needs_meta = kda_cross_dp and ps.cp_size == 1

        def _get_or_create_channel(
            group: Optional[dist.ProcessGroup], ranks: tuple[int, ...]
        ) -> LamportCommChannel:
            ch = channels_by_ranks.get(ranks)
            if ch is None:
                assert group is not None
                ch = create_lamport_comm_channel(
                    group,
                    device=self.device,
                    need_gemm_rs=True,
                    need_meta=(kda_needs_meta and ranks == ps.kda_tp_ranks),
                )
                channels_by_ranks[ranks] = ch
            return ch

        if shared_over_ep:
            aux_prio = self._prefetch_prio if ps.cp_size > 1 else self._compute_prio
            self._aux_stream = torch.cuda.Stream(device=self.device, priority=aux_prio)
            self._aux_events = (torch.cuda.Event(), torch.cuda.Event())
            self._down_proj_stream = torch.cuda.Stream(device=self.device, priority=self._compute_prio)
            self._down_proj_event = torch.cuda.Event()
            ep_ch = _get_or_create_channel(ps.ep_group, ps.ep_ranks)
            ps.bind_ep_comm_buffer(ep_ch)
            shared_bufs: dict[
                tuple[int, int, torch.dtype], tuple[Union[PingPongMcBuffer, torch.Tensor], torch.Tensor]
            ] = {}
            for moe in moe_layers:
                if (
                    not moe.shard_shared_over_ep
                    or moe.shared_experts is None
                    or is_mxfp8_linear(moe.shared_experts.gate_up_proj)
                ):
                    continue
                sh = moe.shared_experts
                skey = (sh.local_intermediate_size, moe.hidden_size, sh.gate_up_proj.weight.dtype)
                entry = shared_bufs.get(skey)
                if entry is None:
                    dst_idx = build_shared_weight_ag_dst_idx(ps.ep_size, sh.local_intermediate_size, self.device)
                    rows = ps.ep_size * 3 * sh.local_intermediate_size
                    if ep_ch.data.use_multicast:
                        assert ps.ep_group is not None
                        slot_bytes = rows * moe.hidden_size * sh.gate_up_proj.weight.element_size()
                        se_buf: Union[PingPongMcBuffer, torch.Tensor] = PingPongMcBuffer(
                            ps.ep_group, slot_bytes, self.device
                        )
                        self._shared_ag_mc_buffers.append(se_buf)
                    else:
                        se_buf = torch.empty(
                            (rows, moe.hidden_size),
                            dtype=sh.gate_up_proj.weight.dtype,
                            device=self.device,
                        )
                    entry = (se_buf, dst_idx)
                    shared_bufs[skey] = entry
                moe.bind_shared_ag_buffer(entry[0], entry[1])

        if kda_cross_dp:
            ps.bind_kda_comm_buffer(_get_or_create_channel(ps.kda_tp_group, ps.kda_tp_ranks))

        if ps.cp_size > 1 and ps.cp_size in (2, 4, 6, 8):
            cp_ch = _get_or_create_channel(ps.cp_group, ps.cp_ranks)
            ps.bind_cp_comm_buffer(cp_ch)
            if cp_ch.data.use_multicast:
                assert ps.cp_group is not None
                cp_max_local = (
                    self.config.ep_max_tokens
                    if self.config.ep_max_tokens is not None
                    else min(4096, max(1, (self.max_model_len + ps.cp_size - 1) // ps.cp_size))
                )
                kda_rows = ps.cp_size * cp_max_local
                hidden_size = int(self.model_config["hidden_size"])
                if self.config.proj_fp8 == "mxfp8":
                    q_bytes = (kda_rows * hidden_size + 255) & ~255
                    sf_bytes = (((kda_rows + 127) // 128) * 128) * ((((hidden_size // 32) + 3) // 4) * 4)
                    kda_bytes = q_bytes + sf_bytes
                else:
                    kda_bytes = kda_rows * hidden_size * self.dtype.itemsize
                dsa_bytes = 0
                for b in self.target_attn_backends:
                    if isinstance(b, MlaDsaBackend):
                        mla_pb, idx_pb = b._page_layout(self.config.page_size)
                        max_pages = math.ceil(self.max_model_len / self.config.page_size) + ps.cp_size
                        dsa_bytes = max(dsa_bytes, max_pages * (mla_pb + idx_pb))
                cp_slot_bytes = max(kda_bytes, dsa_bytes, 1024 * 1024)
                ps.bind_cp_mc_buffer(PingPongMcBuffer(ps.cp_group, cp_slot_bytes, self.device))

        if ps.ep_size <= 1 or not moe_layers:
            return
        if self.config.ep_max_tokens is not None:
            if self.config.ep_max_tokens <= 0:
                raise ValueError(f"ep_max_tokens must be positive, got {self.config.ep_max_tokens}")
            max_tokens = self.config.ep_max_tokens
        else:
            decode_tok_budget = self.config.max_reqs * self.decode_tokens_per_req
            if self.config.role == "prefill" or ps.cp_size > 1:
                # Prefill/PCP 默认按单 chunk 本地 token 上限（最高 4096，对应 PCP8 chunk=32768）分配，避免 512 多次切分。
                prefill_cap = min(4096, max(1, (self.max_model_len + ps.cp_size - 1) // ps.cp_size))
                max_tokens = min(
                    self.max_model_len,
                    max(decode_tok_budget, self.config.profile_num_tokens, prefill_cap),
                )
            else:
                max_tokens = min(
                    self.max_model_len,
                    max(decode_tok_budget, self.config.profile_num_tokens, 512),
                    max(2048, decode_tok_budget),
                )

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
        return [spec for b in self.attn_backends for spec in b.group_pool_specs(page_size)]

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
            EpStepMeta(padded_tokens=(profile_tokens + ps.tp_size - 1) // ps.tp_size, is_decode=False)
            if ps.lockstep_group_size > 1
            else None
        )
        ctx = ForwardContext(
            attn_backends=self.target_attn_backends,
            attn_metadata=[],
            is_profile=True,
            ep_meta=ep_meta,
            aux_stream=self._aux_stream,
            aux_events=self._aux_events,
            down_proj_stream=self._down_proj_stream,
            down_proj_event=self._down_proj_event,
        )
        with set_forward_context(ctx):
            hidden = self.model(dummy_ids, dummy_pos)
            _ = self.model.compute_logits(hidden[:1])
        self.sampler.warmup(self.dtype, self.device)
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
            hisparse_host_pool_gb=self.config.hisparse_host_pool_gb if self.config.enable_hisparse else 0.0,
            numa_node=detect_gpu_numa_node(self.device),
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
            init_plan,
            self._group_pool_specs(init_plan.page_size),
            self.device,
            shm_fds,
            zero_init_hbm=self.config.zero_init_kv,
        )
        cg_runner: Optional[CudaGraphRunner] = None
        try:
            for backend, gids in zip(self.attn_backends, self._backend_group_ids):
                backend.init_pools(
                    [store.get(gid) for gid in gids], init_plan.page_size, self.config.max_reqs, self.max_model_len
                )
            if self.config.zero_init_kv:
                for hs in self._hisparse_executors:
                    if hs._gpu_slab_pool is not None:
                        hs._gpu_slab_pool.data.zero_()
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
                    aux_stream=self._aux_stream,
                    aux_events=self._aux_events,
                    down_proj_stream=self._down_proj_stream,
                    down_proj_event=self._down_proj_event,
                    speculator=self.speculator,
                    request_slots=self.request_slots,
                    hisparse_executors=self._hisparse_executors,
                    output_rank=self.output_rank,
                )
                cg_runner.capture()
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
        target_layer_groups = [
            (b_idx, self._backend_group_ids[b_idx], l_idx) for b_idx, l_idx in self._target_layer_order
        ]
        self._transfer_executor = LocalTransferExecutor(
            self.device,
            store,
            target_layer_groups,
            self._num_target_groups,
        )
        self._kv_initialized = True

    def close(self) -> None:
        """Destroy captured graphs first, then release EP buffers, KV pools, and pinned HostDRAM."""
        if self._transfer_executor is not None:
            self._transfer_executor.drain_all()
            self._transfer_executor = None
        self.multimodal.clear()
        if self.speculator is not None:
            self.speculator.close()
        if self.cuda_graph_runner is not None:
            self.cuda_graph_runner.close()
            self.cuda_graph_runner = None
        if self._aux_stream is not None:
            self._aux_stream.synchronize()
            self._aux_stream = None
            self._aux_events = None
        if self._down_proj_stream is not None:
            self._down_proj_stream.synchronize()
            self._down_proj_stream = None
            self._down_proj_event = None
        ps = get_parallel_state()
        if (
            ps.ep_comm_buf is not None
            or ps.kda_comm_buf is not None
            or ps.cp_comm_buf is not None
            or ps.cp_mc_buf is not None
            or self._shared_ag_mc_buffers
        ):
            torch.cuda.synchronize(self.device)
            ps.bind_cp_mc_buffer(None)
            ps.bind_ep_comm_buffer(None)
            ps.bind_kda_comm_buffer(None)
            ps.bind_cp_comm_buffer(None)
        if self._ep_symm_buffers or self._shared_ag_mc_buffers:
            torch.cuda.synchronize(self.device)
            for module in self.model.modules():
                if isinstance(module, LatentMoE):
                    module.bind_symm_buffer(None)
                    module.bind_shared_ag_buffer(None, None)
            self._ep_symm_buffers.clear()
            self._shared_ag_mc_buffers.clear()
        for backend in self.attn_backends:
            backend.release_pool()
        if self.kv_pool_store is not None:
            self.kv_pool_store.close()
            self.kv_pool_store = None
        if self._compute_stream is not None:
            self._compute_stream.synchronize()
            assert self._prev_stream is not None
            torch.cuda.set_stream(self._prev_stream)
            self._compute_stream = None
            self._prev_stream = None
        self._kv_initialized = False

    def _run_forward(
        self,
        batch: StepBatch,
        *,
        local_batch: Optional[StepBatch] = None,
        pcp_layout: Optional[PcpStepLayout] = None,
        ep_meta: Optional[EpStepMeta] = None,
        is_dummy: bool = False,
        aux_hidden_out: Optional[torch.Tensor] = None,
        output_row_indices: Optional[torch.Tensor] = None,
        layer_ready_events: Optional[dict[tuple[int, int], torch.cuda.Event]] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ps = get_parallel_state()
        exec_batch = local_batch if local_batch is not None else batch
        if ps.lockstep_group_size > 1:
            min_chunk = (exec_batch.input_ids.shape[0] + ps.tp_size - 1) // ps.tp_size
            if ep_meta is None or ep_meta.padded_tokens < min_chunk:
                raise ValueError(
                    f"ep_meta ({ep_meta}) missing or padded_tokens < required local chunk ({min_chunk}) on rank {self.rank}"
                )
        attn_meta = []
        for b in self.target_attn_backends:
            if pcp_layout is not None and isinstance(b, MlaDsaBackend):
                attn_meta.append(b.prepare_pcp_metadata(batch, pcp_layout))
            elif pcp_layout is not None and isinstance(b, KdaBackend):
                attn_meta.append(b.prepare_metadata(batch, is_pcp=True))
            else:
                attn_meta.append(b.prepare_metadata(batch))
        ctx = ForwardContext(
            attn_backends=self.target_attn_backends,
            attn_metadata=attn_meta,
            is_profile=False,
            is_dummy=is_dummy,
            is_padding=pcp_layout.local_is_padding if pcp_layout is not None else None,
            ep_meta=ep_meta if ps.lockstep_group_size > 1 else None,
            cp_meta=pcp_layout,
            aux_hidden_out=aux_hidden_out,
            output_row_indices=output_row_indices,
            layer_ready_events=layer_ready_events,
            aux_stream=self._aux_stream,
            aux_events=self._aux_events,
            down_proj_stream=self._down_proj_stream,
            down_proj_event=self._down_proj_event,
        )
        with set_forward_context(ctx):
            if inputs_embeds is not None:
                return self.model(exec_batch.input_ids, exec_batch.positions, inputs_embeds=inputs_embeds)
            return self.model(exec_batch.input_ids, exec_batch.positions)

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

        if pure_decode:
            bs = len(items)
            ring_i = self._decode_pinned_idx
            self._decode_pinned_idx = (ring_i + 1) & 3
            arr = self._decode_pinned_np[ring_i]
            arr[0, :bs] = req_slots_cpu
            arr[1, :bs] = [req.begin for req, _ in items]
            arr[2, :bs] = seq_lens_cpu
            meta_gpu = self._decode_pinned_ring[ring_i][:, :bs].to(self.device, non_blocking=True)
            req_slots_t = meta_gpu[0]
            positions = meta_gpu[1]
            seq_lens_t = meta_gpu[2]
            cu_seqlens_t = self._decode_cu_seqlens[: bs + 1]
            logits_indices_t = (
                self._decode_logits_idx[:bs]
                if len(logits_indices_cpu) == bs
                else torch.tensor(logits_indices_cpu, dtype=torch.long, device=self.device)
            )
            # 纯 Decode 零 H2D：直接从 GPU 原地 last_sampled_token[req_slot] 收集本步输入 token。
            input_ids = self.request_slots.last_sampled_token.index_select(0, req_slots_t.long()).long()
        else:
            req_slots_t = torch.tensor(req_slots_cpu, dtype=torch.int32, device=self.device)
            cu_seqlens_t = torch.tensor(cu_seqlens_cpu, dtype=torch.int32, device=self.device)
            seq_lens_t = torch.tensor(seq_lens_cpu, dtype=torch.int32, device=self.device)
            logits_indices_t = torch.tensor(logits_indices_cpu, dtype=torch.long, device=self.device)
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

    def _wait_h2d_done(self, handles: Optional[StepTransferHandles]) -> None:
        if handles is not None and handles.h2d_done_event is not None:
            torch.cuda.current_stream(self.device).wait_event(handles.h2d_done_event)

    def _build_step_output(
        self,
        plan: ExecutionPlan,
        out_items: list[WorkerItemOutput],
        done_xfers: list[TransferResult],
    ) -> Optional[WorkerOutput]:
        expects_step = self.rank == self.output_rank and (
            plan.kind in (ExecutionKind.PREFILL, ExecutionKind.DECODE) or bool(plan.transfers)
        )
        if expects_step:
            return WorkerOutput(step_id=plan.step_id, rank=self.rank, items=out_items, completed_transfers=done_xfers)
        if done_xfers:
            return WorkerOutput(step_id=None, rank=self.rank, items=[], completed_transfers=done_xfers)
        return None

    def _collect_side_events(self) -> list[torch.cuda.Event]:
        events: list[torch.cuda.Event] = []
        if self.speculator is not None:
            ev = self.speculator.side_stream_done_event
            if ev is not None:
                events.append(ev)
        for hs in self._hisparse_executors:
            ev = hs.d2h_done_event
            if ev is not None:
                events.append(ev)
        return events

    def record_kv_ready(self, extra_events: Sequence[torch.cuda.Event] = ()) -> None:
        """Record a non-blocking GPU event snapshot for on-demand TransferWorkerLoop synchronization."""
        if not self._kv_transfer_enabled:
            return
        ev = self._kv_ready_ring[self._kv_ready_idx]
        self._kv_ready_idx = (self._kv_ready_idx + 1) & 7
        ev.record(torch.cuda.current_stream(self.device))
        snapshot = (ev, *extra_events) if extra_events else (ev,)
        with self._kv_ready_lock:
            self._latest_kv_events = snapshot

    def wait_kv_ready(self) -> None:
        """Block the calling TransferWorkerLoop thread until the latest recorded GPU KV writes have landed."""
        with self._kv_ready_lock:
            events = self._latest_kv_events
        for ev in events:
            ev.synchronize()

    def _emit_immediate(
        self,
        plan: ExecutionPlan,
        out_items: list[WorkerItemOutput],
        done_xfers: list[TransferResult],
        async_sender: Optional[AsyncOutputSender],
    ) -> Optional[WorkerOutput]:
        out = self._build_step_output(plan, out_items, done_xfers)
        if async_sender is not None:
            if out is not None:
                async_sender.enqueue_immediate(out)
            return None
        return out

    @torch.inference_mode()
    def execute_plan(
        self,
        plan: ExecutionPlan,
        *,
        async_sender: Optional[AsyncOutputSender] = None,
    ) -> Optional[WorkerOutput]:
        """Execute one ExecutionPlan step (synchronously or non-blocking via `async_sender`)."""
        if not self._kv_initialized or self._transfer_executor is None:
            raise RuntimeError("init_kv must complete before execute_plan")

        # 0. 若上步有副流异步提交（KDA RecoverSSM Commit / HiSparse UVA Mirror），以 GPU Event 同步至主流（零 CPU 阻塞）。
        if self.speculator is not None:
            self.speculator.sync_before_target_step()
        if self._hisparse_executors:
            for hs in self._hisparse_executors:
                hs.sync_before_decode_step()

        # 1. 先释放退场请求槽位（支持同步同名 request_id 重入），随后启动本步双流异步 HBM<->DRAM 搬运。
        if plan.finished_request_ids:
            freed = self.request_slots.free_requests(plan.finished_request_ids)
            if freed:
                self.multimodal.free_slots(freed)
                for backend in self.attn_backends:
                    backend.free_slots(freed)
                if self.speculator is not None:
                    self.speculator.free_requests(freed)

        use_graph = plan.graph_meta is not None and plan.graph_meta.mode == GraphMode.FULL
        if use_graph and self.cuda_graph_runner is None:
            raise RuntimeError("ExecutionPlan requested GraphMode.FULL but ModelRunner has CUDA Graph disabled")

        per_layer_h2d = plan.kind in (ExecutionKind.PREFILL, ExecutionKind.DECODE) and not use_graph
        xfer_handles = self._transfer_executor.start(plan.transfers, per_layer_h2d=per_layer_h2d)

        if plan.kind == ExecutionKind.CLEANUP:
            return self._emit_immediate(plan, [], self._transfer_executor.drain_all(), async_sender)

        # 2. Dummy 步走完模型前向以配合多卡集合通信（统一 MTP 单图下直接回放空槽图，自动包含跨 DP KDA 提交）。
        if plan.kind == ExecutionKind.DUMMY:
            self._wait_h2d_done(xfer_handles)
            if use_graph:
                assert plan.graph_meta is not None and self.cuda_graph_runner is not None
                if self.cuda_graph_runner.is_unified_mtp:
                    _ = self.cuda_graph_runner.replay_mtp_decode(
                        plan.graph_meta.padded_bs, (), ep_meta=plan.ep_meta
                    )
                else:
                    _ = self.cuda_graph_runner.replay(plan.graph_meta.padded_bs, 0, None, ep_meta=plan.ep_meta)
            else:
                _ = self._run_forward(self._dummy_batch, ep_meta=plan.ep_meta, is_dummy=True)
                if self.speculator is not None and plan.ep_meta is not None and plan.ep_meta.is_decode:
                    self.speculator.on_dummy_decode_step()
            self.record_kv_ready(self._collect_side_events())
            return self._emit_immediate(plan, [], self._transfer_executor.poll_completed(), async_sender)

        # 3. 登记入场请求、查找驻留槽位并向各 AttentionBackend 应用 KV/State 增量。
        items: list[tuple[Union[NewRequestExec, CachedRequestExec], int]] = []
        deltas_by_group: list[list[tuple[int, bool, GroupSlotDelta]]] = [[] for _ in self._group_map]

        for req in plan.new_requests:
            slot = self.request_slots.add_request(
                req.request_id,
                req.prompt_token_ids,
                initial_decode_token=req.initial_decode_token,
                sampling=req.sampling,
                max_new_tokens=req.max_new_tokens,
                is_decode_without_handoff=(plan.kind == ExecutionKind.DECODE and req.initial_decode_token is None),
            )
            self.multimodal.register_request(slot, req)
            items.append((req, slot))
            for delta in req.slots:
                deltas_by_group[delta.local_group_id].append((slot, True, delta))

        for req in plan.cached_requests:
            slot = self.request_slots.get_slot(req.request_id)
            items.append((req, slot))
            for delta in req.slot_deltas:
                deltas_by_group[delta.local_group_id].append((slot, False, delta))

        for gid, (backend, sub_idx) in enumerate(self._group_map):
            if deltas_by_group[gid]:
                backend.apply_deltas_for_sub_group(sub_idx, deltas_by_group[gid])

        if not items:
            return self._emit_immediate(plan, [], self._transfer_executor.poll_completed(), async_sender)

        layer_ready_events = xfer_handles.layer_ready_events if xfer_handles is not None else None
        if self._hisparse_executors:
            is_dec_plan = plan.kind == ExecutionKind.DECODE
            for b_idx, hs in zip(self._hisparse_backend_indices, self._hisparse_executors):
                layer_ready_events = hs.prepare_step_tail_restore(
                    items,
                    is_decode=is_dec_plan,
                    per_layer=not use_graph,
                    backend_idx=b_idx,
                    layer_ready_events=layer_ready_events,
                )

        # 4a. 启用 MTP 的 Decode 步：Full Graph 下单次统一图回放覆盖全部 4 阶段（0 步内微算子间隙）；Eager 走常规分段路径。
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

            if use_graph:
                assert plan.graph_meta is not None and self.cuda_graph_runner is not None
                self._wait_h2d_done(xfer_handles)
                packed_gpu = self.cuda_graph_runner.replay_mtp_decode(
                    plan.graph_meta.padded_bs, req_slots_cpu, ep_meta=plan.ep_meta
                )
                side_events: list[torch.cuda.Event] = []
            else:
                batch = self.speculator.prepare_verify_batch(req_slots_cpu, seq_lens_upper_cpu, self.request_slots)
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
                    batch,
                    ep_meta=plan.ep_meta,
                    is_dummy=False,
                    aux_hidden_out=aux_hidden,
                    layer_ready_events=layer_ready_events,
                )
                self._wait_h2d_done(xfer_handles)
                verify_res = self.speculator.verify_and_draft(
                    batch,
                    hidden_states,
                    aux_hidden,
                    self.request_slots,
                    output_rank=self.output_rank,
                )
                if self._hisparse_executors:
                    for hs in self._hisparse_executors:
                        hs.mirror_decode_rows_gpu(
                            batch.req_slots,
                            verify_res.seq_len_before,
                            verify_res.commit_lens,
                            q_per_req=self.decode_tokens_per_req,
                            sync=(async_sender is None),
                        )
                side_events = self._collect_side_events()
                packed_gpu = torch.cat(
                    (
                        verify_res.confirmed_ends.unsqueeze(1),
                        verify_res.commit_lens.unsqueeze(1),
                        verify_res.accepted_tokens,
                    ),
                    dim=1,
                )

            self.record_kv_ready(side_events)
            done_xfers = self._transfer_executor.poll_completed()
            if self.rank != self.output_rank:
                return self._emit_immediate(plan, [], done_xfers, async_sender)

            if async_sender is not None:
                async_sender.enqueue_mtp_decode(
                    plan.step_id,
                    self.rank,
                    [req.request_id for req, _ in items],
                    packed_gpu,
                    done_xfers,
                    compute_stream=torch.cuda.current_stream(self.device),
                    extra_wait_events=side_events,
                )
                return None

            packed_out = packed_gpu.tolist()
            out_items = [
                WorkerItemOutput(
                    request_id=req.request_id,
                    confirmed_end=int(row[0]),
                    output_tokens=[int(t) for t in row[2 : 2 + int(row[1])]],
                    failed=False,
                )
                for (req, _slot), row in zip(items, packed_out)
            ]
            return self._build_step_output(plan, out_items, done_xfers)

        # 4b. 常规路径（非 MTP 全流程 & MTP 的 Prefill 步）：按控制面决策走 Full CUDA Graph 回放、PCP 或常规 Eager 前向。
        batch, sampled_req_slots, sampled_positions = self._build_step_batch(items)
        local_batch: Optional[StepBatch] = None
        pcp_layout: Optional[PcpStepLayout] = None
        if plan.cp_meta is not None:
            if use_graph:
                raise RuntimeError("GraphMode.FULL cannot be combined with CpStepMeta")
            local_batch, pcp_layout = partition_step_batch(batch, plan.cp_meta)

        aux_hidden_prefill: Optional[torch.Tensor] = None
        spec_ctx_sel: Optional[torch.Tensor] = None
        spec_ctx_sel_cpu: Optional[torch.Tensor] = None
        pcp_out_dst: Optional[torch.Tensor] = None
        pcp_final_item_indices: list[int] = []
        if use_graph:
            assert plan.graph_meta is not None and self.cuda_graph_runner is not None
            if not batch.is_decode:
                raise RuntimeError("GraphMode.FULL requires a pure decode batch")
            self._wait_h2d_done(xfer_handles)
            hidden_states = self.cuda_graph_runner.replay(
                plan.graph_meta.padded_bs, len(items), batch, ep_meta=plan.ep_meta
            )
        else:
            exec_tokens = local_batch.input_ids.shape[0] if local_batch is not None else batch.input_ids.shape[0]
            if self.speculator is not None:
                spec_ctx_sel_cpu = self.speculator.select_prefill_context_indices_cpu(batch, self.request_slots)
                if spec_ctx_sel_cpu is not None:
                    spec_ctx_sel = (
                        self._empty_long
                        if spec_ctx_sel_cpu.numel() == 0
                        else spec_ctx_sel_cpu.to(self.device, non_blocking=True)
                    )
                need_aux = self.speculator.aux_hidden_size > 0 and (
                    spec_ctx_sel_cpu is None or spec_ctx_sel_cpu.numel() > 0
                )
                if need_aux:
                    aux_hidden_prefill = torch.empty(
                        (exec_tokens, self.speculator.aux_hidden_size),
                        dtype=self.dtype,
                        device=self.device,
                    )
            exec_batch = local_batch if local_batch is not None else batch
            inputs_embeds: Optional[torch.Tensor] = None
            if not batch.is_decode and self.multimodal.has_active_requests:
                inputs_embeds = self.multimodal.build_inputs_embeds(
                    items,
                    exec_batch,
                    self.model.embed_tokens,
                    pcp_layout=pcp_layout,
                )
            if pcp_layout is not None:
                # C++ CpPlanner 仅在 cp_rank=0 置 req.sample=True，因此用全部 CP rank 严格一致的
                # `req.end >= prompt_len` 决定是否在本 chunk 末尾做 output_attn_res 与跨 CP 汇聚（中间 chunk 零开销）。
                pcp_final_global_indices: list[int] = []
                cu_q = 0
                for item_i, ((req, slot), ql) in enumerate(zip(items, batch.q_lens_cpu)):
                    cu_q += ql
                    if req.end >= self.request_slots.prompt_len(slot):
                        pcp_final_item_indices.append(item_i)
                        pcp_final_global_indices.append(cu_q - 1)
                    elif req.sample:
                        raise RuntimeError(
                            f"PCP request {req.request_id} set sample=True before prompt_len "
                            f"(end={req.end} < prompt_len={self.request_slots.prompt_len(slot)})"
                        )
                if pcp_final_global_indices:
                    output_row_indices, pcp_out_dst = pcp_layout.select_local_rows(
                        pcp_final_global_indices, self.device
                    )
                else:
                    output_row_indices = self._empty_long
            else:
                output_row_indices = batch.logits_indices
            hidden_states = self._run_forward(
                batch,
                local_batch=local_batch,
                pcp_layout=pcp_layout,
                ep_meta=plan.ep_meta,
                is_dummy=False,
                aux_hidden_out=aux_hidden_prefill,
                output_row_indices=output_row_indices,
                layer_ready_events=layer_ready_events,
                inputs_embeds=inputs_embeds,
            )

        # 5. 仅对终态 chunk 执行跨 CP 汇聚，并仅对 sample=True 请求计算 logits 与采样。
        sampled_tokens_gpu: Optional[torch.Tensor] = None
        if pcp_layout is not None:
            if pcp_final_item_indices:
                assert pcp_out_dst is not None
                req_last_hidden = pcp_layout.gather_trimmed_selected(
                    hidden_states, pcp_out_dst, len(pcp_final_item_indices)
                )
                if sampled_req_slots:
                    if len(sampled_req_slots) == len(pcp_final_item_indices):
                        sampled_hidden = req_last_hidden
                    else:
                        sampled_pos_in_final = [
                            pos for pos, item_i in enumerate(pcp_final_item_indices) if items[item_i][0].sample
                        ]
                        sampled_hidden = req_last_hidden.index_select(
                            0, torch.tensor(sampled_pos_in_final, dtype=torch.long, device=self.device)
                        )
                    logits = self.model.compute_logits(sampled_hidden)
                    sampling_meta = self.request_slots.sampling_metadata(sampled_req_slots, sampled_positions)
                    sampled_tokens_gpu = self.sampler(logits, output_rank=self.output_rank, meta=sampling_meta)
                    self.request_slots.update_sampled_tokens(sampled_req_slots, sampled_tokens_gpu)
        elif sampled_req_slots:
            sampled_hidden = hidden_states.index_select(0, batch.logits_indices) if use_graph else hidden_states
            logits = self.model.compute_logits(sampled_hidden)
            sampling_meta = (
                self.request_slots.sampling_metadata(sampled_req_slots, sampled_positions)
                if self.rank == self.output_rank
                else None
            )
            sampled_tokens_gpu = self.sampler(logits, output_rank=self.output_rank, meta=sampling_meta)
            self.request_slots.update_sampled_tokens(sampled_req_slots, sampled_tokens_gpu)

        if self.speculator is not None:
            self._wait_h2d_done(xfer_handles)
            if pcp_layout is not None:
                if aux_hidden_prefill is None:
                    aux_hidden_root = None
                elif spec_ctx_sel is None:
                    aux_hidden_root = pcp_layout.gather_to_global_on_root(
                        aux_hidden_prefill, root_global_rank=self.output_rank
                    )
                else:
                    aux_hidden_root = pcp_layout.gather_selected_global_on_root(
                        aux_hidden_prefill,
                        spec_ctx_sel,
                        root_global_rank=self.output_rank,
                        global_indices_cpu=spec_ctx_sel_cpu,
                    )
                if self.rank == self.output_rank:
                    self.speculator.on_prefill_step(
                        batch,
                        hidden_states,
                        aux_hidden_root,
                        sampled_req_slots,
                        sampled_tokens_gpu,
                        self.request_slots,
                        selected_indices=spec_ctx_sel,
                    )
                else:
                    self.request_slots.gpu_seq_len.index_copy_(0, batch.req_slots.long(), batch.seq_lens)
            else:
                self.speculator.on_prefill_step(
                    batch,
                    hidden_states,
                    aux_hidden_prefill,
                    sampled_req_slots,
                    sampled_tokens_gpu,
                    self.request_slots,
                    selected_indices=spec_ctx_sel,
                )

        # 6. HiSparse 持久化镜像（Decode 走 GPU UVA 零同步镜像，Prefill 确保已落盘）及 PD Prefill 单边 RDMA 可见性。
        if self._hisparse_executors:
            if batch.is_decode:
                for hs in self._hisparse_executors:
                    hs.mirror_decode_rows_gpu(
                        batch.req_slots,
                        batch.positions,
                        q_per_req=1,
                        sync=(async_sender is None),
                    )
            else:
                for hs in self._hisparse_executors:
                    hs.sync_host_visible()

        if self._kv_transfer_enabled and not batch.is_decode:
            # Prefill 步可能立刻经单边 RDMA READ 导出给远端 Decode/Prefill，确保所有参与 rank 的 KV 写入已落盘。
            # 非 HiSparse 且末层 MLP 含覆盖 cp/tp 组的集合通信（EP MoE / TP AllReduce）时，全部层 KV 写入已通过
            # 硬件集合通信 happens-before output_rank 主流完成，配合 AsyncOutputSender 的 GPU Event 即可零阻塞可见。
            ps = get_parallel_state()
            ordered_by_compute = (
                not self._hisparse_executors
                and (
                    pcp_layout is None
                    or (
                        ps.ep_size == ps.cp_size
                        and ps.cp_ranks == ps.ep_ranks
                        and self._last_layer_has_ep
                    )
                )
            )
            if not ordered_by_compute:
                torch.cuda.current_stream(self.device).synchronize()
                if pcp_layout is not None:
                    dist.barrier(group=ps.cp_group)
                elif ps.tp_size > 1:
                    dist.barrier(group=ps.tp_group)
            elif async_sender is None and self.rank == self.output_rank:
                torch.cuda.current_stream(self.device).synchronize()

        side_events = self._collect_side_events()
        self.record_kv_ready(side_events)
        done_xfers = self._transfer_executor.poll_completed()

        # 7. output_rank 异步回传小张量输出；非 output_rank 零同步仅回传已落盘搬运。
        if self.rank != self.output_rank:
            return self._emit_immediate(plan, [], done_xfers, async_sender)

        if async_sender is not None:
            items_meta = [(req.request_id, req.end, req.sample) for req, _ in items]
            async_sender.enqueue_regular_step(
                plan.step_id,
                self.rank,
                items_meta,
                sampled_tokens_gpu,
                done_xfers,
                compute_stream=torch.cuda.current_stream(self.device),
                extra_wait_events=side_events,
            )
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
        return self._build_step_output(plan, out_items, done_xfers)
