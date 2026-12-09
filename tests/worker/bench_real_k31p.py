"""Real 8-GPU Kimi-K3.1-Pro (1.45 TB) Prefill & Decode verification + Eager vs Full CUDA Graph benchmark.

Single weight load exercises:
1. Startup telemetry: 96-shard streaming load time, HBM footprint, KV/KDA pool sizing, Graph capture time.
2. Prefill verification:
   - Short EN/ZH prompts (<= 2048, Dense MLA + KDA Prefill + Latent MXFP4 MegaMoE).
   - Chunked Prefill vs single-shot Prefill equivalence on real 93-layer weights.
   - Long-context Needle-in-a-Haystack (> 2048 tokens, real DSA Fused MQA+TopK Prefill + Sparse MLA).
3. Decode verification (reusing the same loaded ModelRunner for both Eager and Full CUDA Graph):
   - Short-context EN/ZH generation (padded bs=2 -> bucket=4): Eager vs Graph parity + decoded text.
   - Long-context (> 2048) Needle retrieval generation: Eager vs Graph parity (BF16 DSA Paged Indexer) + decoded text.
   - Zero-sync verification (`torch.cuda.set_sync_debug_mode("error")`) on every Graph replay.
   - Decode TPOT (ms/token) & throughput benchmark across `bs in capture_sizes`: Eager vs Full CUDA Graph.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_infer.distributed.parallel_state import init_parallel_state
from laoyao_infer.ipc.wire_codec import (
    CachedRequestExec,
    EpStepMeta,
    ExecutionKind,
    ExecutionPlan,
    FullSlotDelta,
    GraphMode,
    GraphStepMeta,
    GroupSlotDelta,
    KVInitPlan,
    LinearStateDelta,
    LocalPoolAllocation,
    NewRequestExec,
    PoolTier,
)
from laoyao_infer.worker.model_runner import ModelRunner, WorkerConfig


_PRETOKENIZE_RE = re.compile(
    r"[\u4e00-\u9fff]+| ?[A-Za-z]+(?:'s|'t|'re|'ve|'m|'ll|'d)?|[0-9]{1,3}| ?[^\s\u4e00-\u9fffA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+"
)


class KimiK3Tokenizer:
    """Zero-dependency pure-Python BPE tokenizer/detokenizer for Kimi-K3.1-Pro (`tiktoken.model`)."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.mergeable_ranks: dict[bytes, int] = {}
        self.id_to_bytes: dict[int, bytes] = {}
        with (model_dir / "tiktoken.model").open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tok_b64, rank_s = line.split()
                raw = base64.b64decode(tok_b64)
                rank = int(rank_s)
                self.mergeable_ranks[raw] = rank
                self.id_to_bytes[rank] = raw

        tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        for tid_s, meta in tok_cfg.get("added_tokens_decoder", {}).items():
            tid = int(tid_s)
            text = str(meta["content"])
            self.special_to_id[text] = tid
            self.id_to_special[tid] = text

        self.eos_ids = {
            self.special_to_id.get("[EOS]", 163585),
            self.special_to_id.get("<|end_of_msg|>", 163586),
        }

        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        import encoding_k3  # type: ignore[import-not-found]

        self._encoding_k3 = encoding_k3

    def _bpe(self, piece: bytes) -> list[int]:
        rank_direct = self.mergeable_ranks.get(piece)
        if rank_direct is not None:
            return [rank_direct]
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best_rank = 1 << 60
            best_idx = -1
            for i in range(len(parts) - 1):
                r = self.mergeable_ranks.get(parts[i] + parts[i + 1])
                if r is not None and r < best_rank:
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        return [self.mergeable_ranks[p] for p in parts]

    def encode_text(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in _PRETOKENIZE_RE.finditer(text):
            ids.extend(self._bpe(match.group(0).encode("utf-8")))
        return ids

    def encode_chat(self, user_prompt: str, *, thinking: bool = False) -> list[int]:
        segs = self._encoding_k3.build_chat_segments(
            [{"role": "user", "content": user_prompt}],
            add_generation_prompt=True,
            thinking=thinking,
        )
        ids: list[int] = []
        for seg in segs:
            if seg.allow_special and seg.text in self.special_to_id:
                ids.append(self.special_to_id[seg.text])
            else:
                ids.extend(self.encode_text(seg.text))
        return ids

    def decode(self, ids: list[int]) -> str:
        chunks: list[bytes] = []
        for tid in ids:
            if tid in self.id_to_bytes:
                chunks.append(self.id_to_bytes[tid])
            elif tid in self.id_to_special:
                chunks.append(self.id_to_special[tid].encode("utf-8"))
        return b"".join(chunks).decode("utf-8", errors="replace")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@contextmanager
def _strict_no_sync() -> Iterator[None]:
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


class _PageAlloc:
    """Minimal monotonic page/slot allocator for single-DP verification scripts."""

    def __init__(self, page_size: int) -> None:
        self.page_size = page_size
        self.next_kda_slot = 0
        self.next_mla_page = 0

    def alloc_kda(self) -> int:
        s = self.next_kda_slot
        self.next_kda_slot += 1
        return s

    def alloc_mla(self, num_pages: int) -> list[int]:
        out = list(range(self.next_mla_page, self.next_mla_page + num_pages))
        self.next_mla_page += num_pages
        return out

    def reset(self) -> None:
        self.next_kda_slot = 0
        self.next_mla_page = 0


def _worker(rank: int, port: int, args: argparse.Namespace) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    world_size = args.dp * args.tp
    ps = init_parallel_state(rank=rank, world_size=world_size, dp_size=args.dp, tp_size=args.tp, ep_size=args.ep)
    output_rank = ps.dp_rank * args.tp
    is_r0 = rank == 0

    model_dir = Path(args.model_path)
    tok = KimiK3Tokenizer(model_dir)
    capture_sizes = tuple(int(x) for x in args.capture_sizes.split(",") if x)
    page_size = args.page_size

    runner: ModelRunner | None = None
    try:
        t0 = time.perf_counter()
        runner = ModelRunner(
            WorkerConfig(
                model_path=str(model_dir),
                page_size=page_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_reqs=args.max_reqs,
                max_model_len=args.max_model_len,
                profile_num_tokens=256,
                enable_cuda_graph=True,
                cuda_graph_capture_sizes=capture_sizes,
            ),
            output_rank=output_rank,
        )
        torch.cuda.synchronize(runner.device)
        t_load = time.perf_counter() - t0
        mem_after_load = torch.cuda.memory_allocated(runner.device) / (1024**3)
        if is_r0:
            print(
                f"[LOAD] DP={args.dp} TP={args.tp} EP={args.ep} loaded in {t_load:.1f}s | "
                f"rank0 HBM allocated={mem_after_load:.2f} GiB",
                flush=True,
            )

        t1 = time.perf_counter()
        spec = runner.probe_worker_spec()
        kda_blocks_t = torch.tensor([spec.pools[0].available_blocks], dtype=torch.int64, device=runner.device)
        mla_blocks_t = torch.tensor([spec.pools[1].available_blocks], dtype=torch.int64, device=runner.device)
        if world_size > 1:
            dist.all_reduce(kda_blocks_t, op=dist.ReduceOp.MIN)
            dist.all_reduce(mla_blocks_t, op=dist.ReduceOp.MIN)
        kda_blocks = min(int(kda_blocks_t.item()), args.max_reqs * 2)
        mla_blocks = min(int(mla_blocks_t.item()), args.max_mla_pages)
        t_probe = time.perf_counter() - t1

        if is_r0:
            print(
                f"[PROBE] {t_probe:.2f}s | KDA slots={spec.pools[0].available_blocks} (using {kda_blocks}, "
                f"{spec.pools[0].bytes_per_block / (1024**2):.1f} MiB/slot) | "
                f"MLA pages={spec.pools[1].available_blocks} (using {mla_blocks}, "
                f"{spec.pools[1].bytes_per_block / 1024:.1f} KiB/page)",
                flush=True,
            )

        t2 = time.perf_counter()
        runner.init_kv(
            KVInitPlan(
                rank=rank,
                cache_namespace="real_k31p_bench",
                page_size=page_size,
                pools=[
                    LocalPoolAllocation(0, kda_blocks, PoolTier.DEVICE_HBM, spec.pools[0].bytes_per_block),
                    LocalPoolAllocation(1, mla_blocks, PoolTier.DEVICE_HBM, spec.pools[1].bytes_per_block),
                ],
            )
        )
        torch.cuda.synchronize(runner.device)
        t_init_cg = time.perf_counter() - t2
        mem_after_cg = torch.cuda.memory_allocated(runner.device) / (1024**3)
        free_b, total_b = torch.cuda.mem_get_info(runner.device)
        if is_r0:
            print(
                f"[INIT_KV + CUDA_GRAPH] capture_sizes={list(capture_sizes)} finished in {t_init_cg:.1f}s | "
                f"HBM alloc={mem_after_cg:.2f} GiB, driver used={(total_b - free_b) / (1024**3):.2f}/{total_b / (1024**3):.2f} GiB",
                flush=True,
            )

        # Hook compute_logits & cuda_graph_runner.replay for logits parity + strict zero-sync enforcement.
        captured_logits: list[torch.Tensor] = []
        orig_compute = runner.model.compute_logits
        assert runner.cuda_graph_runner is not None
        orig_replay = runner.cuda_graph_runner.replay

        def _capturing_logits(h: torch.Tensor) -> torch.Tensor:
            out = orig_compute(h)
            if is_r0:
                captured_logits.append(out.detach().cpu())
            return out

        def _strict_replay(*r_args: Any, **r_kwargs: Any) -> torch.Tensor:
            with _strict_no_sync():
                return orig_replay(*r_args, **r_kwargs)

        runner.model.compute_logits = _capturing_logits  # type: ignore[method-assign]
        runner.cuda_graph_runner.replay = _strict_replay  # type: ignore[method-assign]

        step_id = 0

        def next_step() -> int:
            nonlocal step_id
            step_id += 1
            return step_id

        def ep_for(tokens: int) -> EpStepMeta | None:
            return EpStepMeta(_ceil_div(tokens, args.tp)) if args.ep > 1 else None

        # ------------------------------------------------------------------
        # Build real EN, ZH, and Long (> 2048 tokens) prompts
        # ------------------------------------------------------------------
        prompt_en = tok.encode_chat("Calculate 127 * 43 step by step, then give the final integer answer.", thinking=False)
        prompt_zh = tok.encode_chat("用两句话解释什么是 CUDA Graph 以及它为什么能加速大语言模型解码。", thinking=False)

        filler_sentence = (
            "The archival log entry records routine telemetry across orbital relay station Alpha-9, "
            "noting nominal thermal balance, steady solar array output, and clear optical links. "
        )
        needle = "IMPORTANT RECORD: The secret launch code for Project Antigravity is 739184. Remember 739184."
        long_body = (filler_sentence * 45) + "\n" + needle + "\n" + (filler_sentence * 45)
        prompt_long = tok.encode_chat(
            f"Read the following archival document carefully and answer the question at the end.\n\n"
            f"{long_body}\n\nQuestion: What is the exact 6-digit secret launch code for Project Antigravity? "
            f"Reply with only the code.",
            thinking=False,
        )
        if is_r0:
            print(
                f"[PROMPTS] EN={len(prompt_en)} tok, ZH={len(prompt_zh)} tok, LONG={len(prompt_long)} tok (> index_topk=2048)",
                flush=True,
            )
        assert len(prompt_long) > 2048, f"expected long prompt > 2048 tokens, got {len(prompt_long)}"

        alloc = _PageAlloc(page_size)
        failures: list[str] = []

        def _check(cond: bool, msg: str) -> None:
            if not cond:
                failures.append(msg)
                print(f"[FAIL] {msg}", flush=True)

        # ------------------------------------------------------------------
        # STAGE 1: Prefill Verification (Short + Chunked Equivalence + Long > 2048 DSA)
        # ------------------------------------------------------------------
        if is_r0:
            print("\n=== STAGE 1: PREFILL VERIFICATION ===", flush=True)

        # Warmup Prefill kernel path before timing Stage 1a.
        alloc.reset()
        runner.execute_plan(
            ExecutionPlan(
                step_id=next_step(),
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        "warmup_pf",
                        prompt_en[:16],
                        2,
                        [],
                        0,
                        16,
                        True,
                        [
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=alloc.alloc_kda())),
                            GroupSlotDelta(1, 1, FullSlotDelta(alloc.alloc_mla(1))),
                        ],
                    )
                ],
                ep_meta=ep_for(16),
            )
        )
        runner.execute_plan(
            ExecutionPlan(step_id=next_step(), rank=rank, kind=ExecutionKind.CLEANUP, finished_request_ids=["warmup_pf"])
        )
        torch.cuda.synchronize(runner.device)

        # 1a. Single-shot Prefill of EN prompt
        alloc.reset()
        captured_logits.clear()
        en_pages = alloc.alloc_mla(math.ceil(len(prompt_en) / page_size))
        t_p = time.perf_counter()
        out_en_single = runner.execute_plan(
            ExecutionPlan(
                step_id=next_step(),
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        "en_single",
                        prompt_en,
                        32,
                        [],
                        0,
                        len(prompt_en),
                        True,
                        [
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=alloc.alloc_kda())),
                            GroupSlotDelta(1, 1, FullSlotDelta(en_pages)),
                        ],
                    )
                ],
                ep_meta=ep_for(len(prompt_en)),
            )
        )
        torch.cuda.synchronize(runner.device)
        dt_en = (time.perf_counter() - t_p) * 1000.0
        en_single_logits = captured_logits[-1][0] if is_r0 else None
        en_single_tok = out_en_single.items[0].output_tokens[0] if (is_r0 and out_en_single is not None) else -1
        runner.execute_plan(
            ExecutionPlan(step_id=next_step(), rank=rank, kind=ExecutionKind.CLEANUP, finished_request_ids=["en_single"])
        )

        # 1b. Chunked Prefill of EN prompt ([0, mid) + [mid, L))
        alloc.reset()
        captured_logits.clear()
        mid = len(prompt_en) // 2
        c1_pages = alloc.alloc_mla(math.ceil(mid / page_size))
        c2_pages = alloc.alloc_mla(math.ceil(len(prompt_en) / page_size) - len(c1_pages))
        runner.execute_plan(
            ExecutionPlan(
                step_id=next_step(),
                rank=rank,
                kind=ExecutionKind.PREFILL,
                new_requests=[
                    NewRequestExec(
                        "en_chunk",
                        prompt_en,
                        32,
                        [],
                        0,
                        mid,
                        False,
                        [
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=alloc.alloc_kda())),
                            GroupSlotDelta(1, 1, FullSlotDelta(c1_pages)),
                        ],
                    )
                ],
                ep_meta=ep_for(mid),
            )
        )
        out_en_chunk = runner.execute_plan(
            ExecutionPlan(
                step_id=next_step(),
                rank=rank,
                kind=ExecutionKind.PREFILL,
                cached_requests=[
                    CachedRequestExec(
                        "en_chunk",
                        mid,
                        len(prompt_en),
                        True,
                        [GroupSlotDelta(1, 1, FullSlotDelta(c2_pages))] if c2_pages else [],
                    )
                ],
                ep_meta=ep_for(len(prompt_en) - mid),
            )
        )
        torch.cuda.synchronize(runner.device)
        en_chunk_logits = captured_logits[-1][0] if is_r0 else None
        en_chunk_tok = out_en_chunk.items[0].output_tokens[0] if (is_r0 and out_en_chunk is not None) else -1
        runner.execute_plan(
            ExecutionPlan(step_id=next_step(), rank=rank, kind=ExecutionKind.CLEANUP, finished_request_ids=["en_chunk"])
        )

        if is_r0:
            assert en_single_logits is not None and en_chunk_logits is not None
            finite_ok = bool(torch.isfinite(en_single_logits).all() and torch.isfinite(en_chunk_logits).all())
            _check(finite_ok, "prefill logits contain non-finite values")
            cos_chunk = float(F.cosine_similarity(en_single_logits.float(), en_chunk_logits.float(), dim=0))
            ok_chunk = finite_ok and cos_chunk > 0.98 and en_single_tok == en_chunk_tok
            print(
                f"[{'PASS' if ok_chunk else 'FAIL'}] Short Prefill ({len(prompt_en)} tok): {dt_en:.1f} ms | "
                f"Single vs Chunked cos={cos_chunk:.6f}, tok={en_single_tok} ({tok.decode([en_single_tok])!r}) vs {en_chunk_tok}",
                flush=True,
            )
            _check(ok_chunk, f"chunked prefill mismatch: cos={cos_chunk:.6f}, tok={en_single_tok} vs {en_chunk_tok}")

        # ------------------------------------------------------------------
        # STAGE 2: Decode Verification (Short EN+ZH padded bs=2->4 & Long >2048 bs=1, Eager vs Full CUDA Graph)
        # ------------------------------------------------------------------
        if is_r0:
            print("\n=== STAGE 2: DECODE VERIFICATION (EAGER VS FULL CUDA GRAPH) ===", flush=True)

        def _run_batch_generation(
            prompts: list[tuple[str, list[int]]],
            num_decode_steps: int,
            *,
            use_graph: bool,
            bucket_bs: int,
        ) -> tuple[dict[str, list[int]], list[torch.Tensor], float]:
            alloc.reset()
            captured_logits.clear()
            new_reqs: list[NewRequestExec] = []
            req_pages: dict[str, int] = {}
            req_pos: dict[str, int] = {}
            total_pf_toks = 0
            for rid, ptoks in prompts:
                n_pages = math.ceil(len(ptoks) / page_size)
                new_reqs.append(
                    NewRequestExec(
                        rid,
                        ptoks,
                        num_decode_steps + 1,
                        [],
                        0,
                        len(ptoks),
                        True,
                        [
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=alloc.alloc_kda())),
                            GroupSlotDelta(1, 1, FullSlotDelta(alloc.alloc_mla(n_pages))),
                        ],
                    )
                )
                req_pages[rid] = n_pages
                req_pos[rid] = len(ptoks)
                total_pf_toks += len(ptoks)

            t_pf = time.perf_counter()
            out_pf = runner.execute_plan(
                ExecutionPlan(
                    step_id=next_step(),
                    rank=rank,
                    kind=ExecutionKind.PREFILL,
                    new_requests=new_reqs,
                    ep_meta=ep_for(total_pf_toks),
                )
            )
            torch.cuda.synchronize(runner.device)
            pf_ms = (time.perf_counter() - t_pf) * 1000.0

            gen_tokens: dict[str, list[int]] = {rid: [] for rid, _ in prompts}
            if is_r0 and out_pf is not None:
                for it in out_pf.items:
                    gen_tokens[it.request_id].extend(it.output_tokens)

            decode_logits: list[torch.Tensor] = []
            gm = GraphStepMeta(GraphMode.FULL, bucket_bs, bucket_bs) if use_graph else None
            dec_ep = ep_for(bucket_bs if use_graph else len(prompts))

            for _ in range(num_decode_steps):
                captured_logits.clear()
                cached: list[CachedRequestExec] = []
                for rid, _ in prompts:
                    pos = req_pos[rid]
                    need_pages = math.ceil((pos + 1) / page_size)
                    deltas = []
                    if need_pages > req_pages[rid]:
                        deltas.append(GroupSlotDelta(1, 1, FullSlotDelta(alloc.alloc_mla(need_pages - req_pages[rid]))))
                        req_pages[rid] = need_pages
                    cached.append(CachedRequestExec(rid, pos, pos + 1, True, deltas))
                    req_pos[rid] = pos + 1
                out_d = runner.execute_plan(
                    ExecutionPlan(
                        step_id=next_step(),
                        rank=rank,
                        kind=ExecutionKind.DECODE,
                        cached_requests=cached,
                        graph_meta=gm,
                        ep_meta=dec_ep,
                    )
                )
                if is_r0 and out_d is not None:
                    for it in out_d.items:
                        gen_tokens[it.request_id].extend(it.output_tokens)
                    decode_logits.append(captured_logits[-1].clone())

            runner.execute_plan(
                ExecutionPlan(
                    step_id=next_step(),
                    rank=rank,
                    kind=ExecutionKind.CLEANUP,
                    finished_request_ids=[rid for rid, _ in prompts],
                )
            )
            return gen_tokens, decode_logits, pf_ms

        # 2a. Short EN + ZH concurrent batch (raw_bs=2 padded into bucket_bs=4)
        short_prompts = [("en", prompt_en), ("zh", prompt_zh)]
        short_steps = args.decode_steps
        toks_e, logs_e, _ = _run_batch_generation(short_prompts, short_steps, use_graph=False, bucket_bs=4)
        toks_g, logs_g, _ = _run_batch_generation(short_prompts, short_steps, use_graph=True, bucket_bs=4)
        if is_r0:
            cos_list = [
                float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0))
                for a, b in zip(logs_e, logs_g)
            ]
            exact_en = toks_e["en"] == toks_g["en"]
            exact_zh = toks_e["zh"] == toks_g["zh"]
            # 自回归贪心采样在 93 层 BF16/MXFP4 下若某步出现近义词分叉，后续步输入前缀已不同；校验首步与分叉前前缀一致度。
            first_div = short_steps
            for step_i in range(short_steps):
                if toks_e["en"][step_i + 1] != toks_g["en"][step_i + 1] or toks_e["zh"][step_i + 1] != toks_g["zh"][step_i + 1]:
                    first_div = step_i + 1
                    break
            matched_cos = cos_list[:first_div]
            mean_matched_cos = sum(matched_cos) / len(matched_cos)
            ok_short = cos_list[0] > 0.99 and mean_matched_cos > 0.985
            print(
                f"[{'PASS' if ok_short else 'FAIL'}] Short Decode (bs=2 -> bucket=4, {short_steps} steps, zero-sync): "
                f"step0_cos={cos_list[0]:.6f}, matched_prefix={first_div}/{short_steps} "
                f"(mean_cos={mean_matched_cos:.6f}), exact_match=(EN:{exact_en}, ZH:{exact_zh})",
                flush=True,
            )
            en_text_g = tok.decode(toks_g["en"])
            zh_text_g = tok.decode(toks_g["zh"])
            print(f"  [EN Graph] {en_text_g!r}", flush=True)
            print(f"  [ZH Graph] {zh_text_g!r}", flush=True)
            _check(cos_list[0] > 0.99, f"short decode step0 Eager vs Graph cos too low: {cos_list[0]:.6f}")
            _check(mean_matched_cos > 0.985, f"short decode matched-prefix mean cos too low: {mean_matched_cos:.6f}")

        # 2b. Long Context (> 2048 tokens) Prefill + Needle-in-a-Haystack Decode (bs=1, real DSA Sparse!)
        long_steps = 12
        ltoks_e, llogs_e, lpf_ms = _run_batch_generation([("long", prompt_long)], long_steps, use_graph=False, bucket_bs=1)
        ltoks_g, llogs_g, _ = _run_batch_generation([("long", prompt_long)], long_steps, use_graph=True, bucket_bs=1)
        if is_r0:
            def _trim_eos(tids: list[int]) -> list[int]:
                for i, tid in enumerate(tids):
                    if tid in tok.eos_ids:
                        return tids[: i + 1]
                return tids

            pre_eos_e = _trim_eos(ltoks_e["long"])
            pre_eos_g = _trim_eos(ltoks_g["long"])
            n_cmp = min(len(pre_eos_e), len(pre_eos_g), len(llogs_e))
            lcos = [
                float(F.cosine_similarity(llogs_e[i].float().reshape(-1), llogs_g[i].float().reshape(-1), dim=0))
                for i in range(n_cmp)
            ]
            long_text_e = tok.decode(pre_eos_e)
            long_text_g = tok.decode(pre_eos_g)
            l_exact = pre_eos_e == pre_eos_g
            ok_long = lcos[0] > 0.99 and ("739184" in long_text_e) and ("739184" in long_text_g)
            print(
                f"[{'PASS' if ok_long else 'FAIL'}] Long Context ({len(prompt_long)} tok > index_topk=2048): "
                f"DSA Prefill={lpf_ms:.1f} ms | Decode Eager vs Graph (pre-EOS {n_cmp} steps) step0_cos={lcos[0]:.6f}, "
                f"min_cos={min(lcos):.6f}, exact_match={l_exact}",
                flush=True,
            )
            print(f"  [LONG Eager] {long_text_e!r}", flush=True)
            print(f"  [LONG Graph] {long_text_g!r}", flush=True)
            _check(lcos[0] > 0.99, f"long decode step0 Eager vs Graph cos too low: {lcos[0]:.6f}")
            _check("739184" in long_text_e and "739184" in long_text_g, f"missing needle '739184': E={long_text_e!r}, G={long_text_g!r}")

        # ------------------------------------------------------------------
        # STAGE 3: Decode Latency & Throughput Benchmark (Eager vs Full CUDA Graph)
        # ------------------------------------------------------------------
        # Remove logits CPU capture hook before timing!
        runner.model.compute_logits = orig_compute  # type: ignore[method-assign]
        runner.cuda_graph_runner.replay = orig_replay  # type: ignore[method-assign]

        if is_r0:
            print("\n=== STAGE 3: DECODE BENCHMARK (EAGER VS FULL CUDA GRAPH) ===", flush=True)

        bench_warmup = 5
        bench_iters = 20
        for bs in capture_sizes:
            res_ms: dict[str, float] = {}
            for mode_name, use_g in (("eager", False), ("graph", True)):
                alloc.reset()
                base_prompt = prompt_en
                n_pages = math.ceil(len(base_prompt) / page_size)
                new_reqs = [
                    NewRequestExec(
                        f"b_{i}",
                        base_prompt,
                        bench_warmup + bench_iters + 2,
                        [],
                        0,
                        len(base_prompt),
                        True,
                        [
                            GroupSlotDelta(0, 0, LinearStateDelta(working_slot=alloc.alloc_kda())),
                            GroupSlotDelta(1, 1, FullSlotDelta(alloc.alloc_mla(n_pages))),
                        ],
                    )
                    for i in range(bs)
                ]
                runner.execute_plan(
                    ExecutionPlan(
                        step_id=next_step(),
                        rank=rank,
                        kind=ExecutionKind.PREFILL,
                        new_requests=new_reqs,
                        ep_meta=ep_for(bs * len(base_prompt)),
                    )
                )
                cur_pages = n_pages
                cur_pos = len(base_prompt)
                gm = GraphStepMeta(GraphMode.FULL, bs, bs) if use_g else None
                dec_ep = ep_for(bs)

                def _one_decode() -> None:
                    nonlocal cur_pages, cur_pos
                    need_p = math.ceil((cur_pos + 1) / page_size)
                    cached = []
                    for i in range(bs):
                        deltas = (
                            [GroupSlotDelta(1, 1, FullSlotDelta(alloc.alloc_mla(need_p - cur_pages)))]
                            if need_p > cur_pages
                            else []
                        )
                        cached.append(CachedRequestExec(f"b_{i}", cur_pos, cur_pos + 1, True, deltas))
                    cur_pages = need_p
                    cur_pos += 1
                    runner.execute_plan(
                        ExecutionPlan(
                            step_id=next_step(),
                            rank=rank,
                            kind=ExecutionKind.DECODE,
                            cached_requests=cached,
                            graph_meta=gm,
                            ep_meta=dec_ep,
                        )
                    )

                for _ in range(bench_warmup):
                    _one_decode()
                torch.cuda.synchronize(runner.device)
                if world_size > 1:
                    dist.barrier()

                t_start = time.perf_counter()
                for _ in range(bench_iters):
                    _one_decode()
                torch.cuda.synchronize(runner.device)
                res_ms[mode_name] = (time.perf_counter() - t_start) * 1000.0 / bench_iters

                runner.execute_plan(
                    ExecutionPlan(
                        step_id=next_step(),
                        rank=rank,
                        kind=ExecutionKind.CLEANUP,
                        finished_request_ids=[f"b_{i}" for i in range(bs)],
                    )
                )

            if is_r0:
                e_ms, g_ms = res_ms["eager"], res_ms["graph"]
                print(
                    f"  bs={bs:2d} | Eager: {e_ms:6.2f} ms/tok ({bs * 1000.0 / e_ms:6.1f} tok/s) | "
                    f"Graph: {g_ms:6.2f} ms/tok ({bs * 1000.0 / g_ms:6.1f} tok/s) | "
                    f"Speedup: {e_ms / g_ms:.2f}x",
                    flush=True,
                )

        if world_size > 1:
            dist.barrier()
        if is_r0:
            if failures:
                raise AssertionError("Real 8-GPU verification failed:\n  - " + "\n  - ".join(failures))
            print("\nALL REAL 8-GPU KIMI-K3.1-PRO PREFILL & DECODE VERIFICATIONS PASSED", flush=True)
    finally:
        if runner is not None:
            runner.close()
        ps.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real 8-GPU Kimi-K3.1-Pro Prefill/Decode verification")
    parser.add_argument("--model-path", type=str, default="/mnt/beegfs/models/Kimi-K3.1-Pro")
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--max-reqs", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-mla-pages", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--capture-sizes", type=str, default="1,2,4,8")
    parser.add_argument("--decode-steps", type=int, default=32)
    args = parser.parse_args()

    world_size = args.dp * args.tp
    assert torch.cuda.device_count() >= world_size, f"need {world_size} GPUs, found {torch.cuda.device_count()}"
    mp.spawn(_worker, args=(_find_free_port(), args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
