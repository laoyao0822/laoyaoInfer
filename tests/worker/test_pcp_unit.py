"""Fast unit tests for PCP layout, vectorized metadata, KDA pre-o_proj pack, Weight-AG prefetch, and Draft SWA tail pruning."""

from __future__ import annotations

import math
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
from unittest.mock import patch

import laoyao_ops
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from laoyao_infer.attention.base import LinearStateTableMixin
from laoyao_infer.attention.pcp_mla_dsa import PcpMlaDsaExecutor
from laoyao_infer.distributed.pcp_layout import partition_step_batch, zigzag_segment
from laoyao_infer.ipc.wire_codec import CpStepMeta, EpStepMeta
from laoyao_infer.layers.latent_moe import LatentMoE
from laoyao_infer.spec_decode.dspark_runner import DSparkSpeculator
from laoyao_infer.worker.forward_context import ForwardContext, StepBatch
from laoyao_infer.worker.request_slots import RequestSlots


def _make_batch(reqs: list[tuple[int, int, int]], device: torch.device) -> StepBatch:
    """Build StepBatch from `(req_slot, begin, end)` tuples."""
    pos_list: list[int] = []
    q_lens: list[int] = []
    seq_lens: list[int] = []
    req_slots: list[int] = []
    cu = [0]
    for slot, begin, end in reqs:
        ql = end - begin
        pos_list.extend(range(begin, end))
        q_lens.append(ql)
        seq_lens.append(end)
        req_slots.append(slot)
        cu.append(cu[-1] + ql)
    t = cu[-1]
    return StepBatch(
        input_ids=torch.arange(100, 100 + t, dtype=torch.long, device=device),
        positions=torch.tensor(pos_list, dtype=torch.int32, device=device),
        req_slots=torch.tensor(req_slots, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=device),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        logits_indices=torch.tensor([c - 1 for c in cu[1:]], dtype=torch.long, device=device),
        q_lens_cpu=q_lens,
        seq_lens_cpu=seq_lens,
        req_slots_cpu=req_slots,
        is_decode=False,
    )


def test_partition_step_batch_and_pack_to_cp() -> None:
    dev = torch.device("cpu")
    for cp_size, reqs in (
        (8, [(1, 0, 8192)]),
        (4, [(1, 0, 96), (2, 0, 17), (3, 0, 3)]),
        (2, [(1, 0, 17), (2, 0, 79)]),
        (4, [(1, 20, 96)]),
    ):
        batch = _make_batch(reqs, dev)
        padded_local = max(
            1,
            max(
                sum(zigzag_segment(b, e, r, cp_size).token_count for _, b, e in reqs)
                for r in range(cp_size)
            ),
        )
        cp_meta = CpStepMeta(active_cp_size=cp_size, padded_local_tokens=padded_local)
        t_global = int(batch.input_ids.shape[0])

        per_rank_ids = []
        layouts = []
        for r in range(cp_size):
            fake_ps = SimpleNamespace(cp_size=cp_size, cp_rank=r)
            with patch("laoyao_infer.distributed.pcp_layout.get_parallel_state", return_value=fake_ps):
                lb, layout = partition_step_batch(batch, cp_meta)
            per_rank_ids.append(lb.input_ids)
            layouts.append(layout)

        # All ranks produce identical restore_idx & scatter_dst_idx; scatter_dst_idx is a complete bijection.
        for r in range(1, cp_size):
            assert torch.equal(layouts[0].restore_idx, layouts[r].restore_idx)
            assert torch.equal(layouts[0].scatter_dst_idx, layouts[r].scatter_dst_idx)
        gathered = torch.cat(per_rank_ids, dim=0)
        restored = gathered.index_select(0, layouts[0].restore_idx)
        assert torch.equal(restored, batch.input_ids)
        scattered = torch.empty_like(gathered)
        scattered[layouts[0].scatter_dst_idx.long()] = gathered
        assert torch.equal(scattered[:t_global], batch.input_ids)
        assert torch.equal(torch.sort(layouts[0].scatter_dst_idx).values, torch.arange(cp_size * padded_local, dtype=torch.int32))

        # pack_to_cp is exact inverse of restore_idx, and pre-o_proj 1536-dim permute == post-o_proj 7168-dim permute!
        torch.manual_seed(7)
        attn_out = torch.randn((t_global, 16), dtype=torch.float32)
        w_o = torch.randn((32, 16), dtype=torch.float32)  # bias=False linear
        packed_pre = layouts[0].pack_to_cp(attn_out) @ w_o.t()
        packed_post = layouts[0].pack_to_cp(attn_out @ w_o.t())
        assert torch.allclose(packed_pre, packed_post, atol=1e-5, rtol=1e-5)

        # Fail-fast on padded_local overflow.
        if padded_local > 1:
            fake_ps = SimpleNamespace(cp_size=cp_size, cp_rank=0)
            with patch("laoyao_infer.distributed.pcp_layout.get_parallel_state", return_value=fake_ps):
                try:
                    partition_step_batch(batch, CpStepMeta(active_cp_size=cp_size, padded_local_tokens=padded_local - 1))
                    raise AssertionError("expected ValueError on padded_local overflow")
                except ValueError:
                    pass


def test_pcp_mla_prepare_metadata_vectorized() -> None:
    dev = torch.device("cpu")
    page_size = 16
    cp_size = 4
    reqs = [(1, 20, 96), (2, 0, 17), (3, 48, 85)]
    batch = _make_batch(reqs, dev)
    padded_local = max(
        sum(zigzag_segment(b, e, r, cp_size).token_count for _, b, e in reqs)
        for r in range(cp_size)
    )
    cp_meta = CpStepMeta(active_cp_size=cp_size, padded_local_tokens=padded_local)
    block_table = torch.arange(1, 1 + 4 * 32, dtype=torch.int32).view(4, 32)

    for cp_rank in range(cp_size):
        fake_ps = SimpleNamespace(cp_size=cp_size, cp_rank=cp_rank)
        with patch("laoyao_infer.distributed.pcp_layout.get_parallel_state", return_value=fake_ps):
            _, layout = partition_step_batch(batch, cp_meta)
        backend = SimpleNamespace(device=dev, page_size=page_size)
        executor = PcpMlaDsaExecutor(backend)  # type: ignore[arg-type]
        meta = executor.prepare_metadata(batch, layout, block_table)

        # Reference scalar check on ws_bt, new_ws_pages/offsets, hist, and persist!
        ws_cursor = 1
        ref_new_ws: list[int] = []
        ref_new_off: list[int] = []
        ref_persist_ws: list[int] = []
        ref_persist_phys: list[int] = []
        hist_by_r: list[list[tuple[int, int, int]]] = [[] for _ in range(cp_size)]
        for req_i, (slot, begin, end) in enumerate(reqs):
            tot_pages = math.ceil(end / page_size)
            hist_pages = math.ceil(begin / page_size)
            first_new_page = begin // page_size
            ws_base = ws_cursor
            ws_cursor += tot_pages
            assert meta.ws_bt[req_i, :tot_pages].tolist() == list(range(ws_base, ws_base + tot_pages))
            for g in range(hist_pages):
                hist_by_r[g % cp_size].append((ws_base + g, slot, g // cp_size))
            for pos in range(begin, end):
                ref_new_ws.append(ws_base + pos // page_size)
                ref_new_off.append(pos % page_size)
            for g in range(first_new_page, tot_pages):
                if g % cp_size == cp_rank:
                    ref_persist_ws.append(ws_base + g)
                    ref_persist_phys.append(int(block_table[slot, g // cp_size].item()))

        assert meta.total_ws_pages == ws_cursor - 1
        assert meta.new_ws_pages.tolist() == ref_new_ws
        assert meta.new_tok_offsets.tolist() == ref_new_off
        assert meta.persist_src_ws.tolist() == ref_persist_ws
        assert meta.persist_dst_phys.tolist() == ref_persist_phys
        ref_hist_k = max(len(v) for v in hist_by_r)
        assert meta.hist_k_per_rank == ref_hist_k
        assert meta.hist_local_phys.tolist() == [int(block_table[s, m].item()) for _, s, m in hist_by_r[cp_rank]]


def test_dspark_tail_window_selection() -> None:
    dev = torch.device("cpu")
    slots = RequestSlots(max_reqs=8, device=dev)
    s1 = slots.add_request("r1", list(range(260)))
    s2 = slots.add_request("r2", list(range(200)))
    s3 = slots.add_request("r3", list(range(17)))

    class _FakeKda(LinearStateTableMixin):
        pass

    kda = _FakeKda()
    kda._init_state_table(8, dev)

    spec = object.__new__(DSparkSpeculator)
    spec.device = dev
    spec.kda_backend = kda
    spec.swa_backend = SimpleNamespace(sliding_window=128, page_size=16)
    spec._empty_long = torch.empty((0,), dtype=torch.long, device=dev)

    # Chunk 1 [0, 96) of 260-tok prompt (decode_lo=128): completely outside window -> 0 tokens!
    sel0 = spec.select_prefill_context_indices(_make_batch([(s1, 0, 96)], dev), slots)
    assert sel0 is not None and sel0.numel() == 0

    # Chunk 2 [96, 192) of 260-tok prompt: keeps [128, 192) -> local global indices [32..96).
    sel1 = spec.select_prefill_context_indices(_make_batch([(s1, 96, 192)], dev), slots)
    assert sel1 is not None and sel1.tolist() == list(range(32, 96))

    # Chunk 3 [192, 260): fully inside window -> None (keep all).
    sel2 = spec.select_prefill_context_indices(_make_batch([(s1, 192, 260)], dev), slots)
    assert sel2 is None

    # KDA checkpoint at pos=64 inside [0, 96): pulls ckpt window [0, 64) -> keeps [0, 96) -> None.
    kda._checkpoint_pos_cpu[s1] = 64
    sel_ckpt = spec.select_prefill_context_indices(_make_batch([(s1, 0, 96)], dev), slots)
    assert sel_ckpt is None
    kda._checkpoint_pos_cpu[s1] = 0

    # Mixed batch [r3(17, full), r2(0..79 of 200, decode_lo=64)]: keeps [0..17) + [17+64..17+79).
    sel_mix = spec.select_prefill_context_indices(_make_batch([(s3, 0, 17), (s2, 0, 79)], dev), slots)
    assert sel_mix is not None and sel_mix.tolist() == list(range(0, 17)) + list(range(81, 96))


def test_weight_ag_rule_and_forward_context_prefetch() -> None:
    moe = object.__new__(LatentMoE)
    moe.shard_shared_over_ep = True
    moe.shared_experts = SimpleNamespace(local_intermediate_size=768)

    # Prefill with KDA prefetch (4 * t_ep >= 768 -> t_ep >= 192) vs without prefetch (2 * t_ep > 2304 -> t_ep > 1152).
    ctx_1024 = ForwardContext(
        attn_backends=[],
        attn_metadata=[],
        ep_meta=EpStepMeta(padded_tokens=1024, is_decode=False),
        aux_stream=object(),  # type: ignore[arg-type]
    )
    assert moe.should_use_weight_ag(ctx_1024, prefetched=True) is True
    assert moe.should_use_weight_ag(ctx_1024, prefetched=False) is False

    ctx_4096 = ForwardContext(
        attn_backends=[],
        attn_metadata=[],
        ep_meta=EpStepMeta(padded_tokens=4096, is_decode=False),
        aux_stream=object(),  # type: ignore[arg-type]
    )
    assert moe.should_use_weight_ag(ctx_4096, prefetched=False) is True

    ctx_dec = ForwardContext(
        attn_backends=[],
        attn_metadata=[],
        ep_meta=EpStepMeta(padded_tokens=1024, is_decode=True),
        aux_stream=object(),  # type: ignore[arg-type]
    )
    assert moe.should_use_weight_ag(ctx_dec, prefetched=True) is False

    # Fail-fast take_aux_prefetch when no prefetch was started.
    try:
        ctx_1024.take_aux_prefetch()
        raise AssertionError("expected RuntimeError on take_aux_prefetch without active prefetch")
    except RuntimeError:
        pass


def _cp_comm_fusion_worker(rank: int, port: int) -> None:
    from laoyao_infer.distributed.parallel_state import init_parallel_state
    from laoyao_infer.layers.linear import RowParallelLinear

    ps = init_parallel_state(rank=rank, world_size=2, cp_size=2, ep_size=2, master_addr="127.0.0.1", master_port=str(port))
    dev = torch.device("cuda", rank)
    try:
        # Use 256 KiB stage_bytes so small fast tensors exercise BOTH Direct (<=256KiB) and Fused GEMM-RS (>256KiB).
        assert ps.cp_group is not None
        cbuf = laoyao_ops.create_lamport_comm_buffer(ps.cp_group, stage_bytes=256 * 1024, device=dev)
        ps.bind_cp_comm_buffer(cbuf)

        # 1. PcpStepLayout.gather_to_global Direct-Scatter on exact (T=64) and unaligned padded (T=53) Zigzag batches.
        for reqs in ([(1, 0, 64)], [(1, 0, 35), (2, 0, 18)]):
            batch = _make_batch(reqs, dev)
            p_loc = max(sum(zigzag_segment(b, e, r, 2).token_count for _, b, e in reqs) for r in range(2))
            _, layout = partition_step_batch(batch, CpStepMeta(active_cp_size=2, padded_local_tokens=p_loc))
            torch.manual_seed(100 + rank)
            local_x = torch.randn((p_loc, 128), dtype=torch.bfloat16, device=dev)
            ref = ps.cp_all_gather(local_x).index_select(0, layout.restore_idx)
            got = layout.gather_to_global(local_x)
            assert torch.equal(got, ref), f"Direct-Scatter gather_to_global mismatch for reqs={reqs}"

        # 2. cp_linear_reduce_scatter: Direct regime (<= stage_bytes) AND Fused gemm_reduce_scatter (> stage_bytes).
        proj = RowParallelLinear(256, 512, torch.bfloat16, dev, bias=False, reduce_results=False, shard_rank=rank, shard_size=2)
        torch.manual_seed(200 + rank)
        proj.weight.data.copy_(torch.randn_like(proj.weight) * 0.02)
        for p_loc, expect_fused in ((16, False), (256, True)):  # 2*16*512*2=32KiB (Direct) vs 2*256*512*2=512KiB (Fused)
            torch.manual_seed(300 + rank + p_loc)
            a = torch.randn((2 * p_loc, 128), dtype=torch.bfloat16, device=dev) * 0.1
            ref = ps.cp_reduce_scatter(proj(a))
            with patch("laoyao_ops.gemm_reduce_scatter", wraps=laoyao_ops.gemm_reduce_scatter) as spy:
                got = ps.cp_linear_reduce_scatter(a, proj)
                assert (spy.call_count == 1) == expect_fused, f"expected fused={expect_fused} at p_loc={p_loc}, calls={spy.call_count}"
            cos = F.cosine_similarity(got.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
            assert cos >= 0.99999, f"cp_linear_reduce_scatter parity failed at p_loc={p_loc}: cos={cos}"
    finally:
        ps.destroy()


def test_cp_direct_scatter_and_gemm_rs() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    mp.spawn(_cp_comm_fusion_worker, args=(port,), nprocs=2, join=True)


def main() -> None:
    test_partition_step_batch_and_pack_to_cp()
    test_pcp_mla_prepare_metadata_vectorized()
    test_dspark_tail_window_selection()
    test_weight_ag_rule_and_forward_context_prefetch()
    test_cp_direct_scatter_and_gemm_rs()
    print("ALL PCP UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
