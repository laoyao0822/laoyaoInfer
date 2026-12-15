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
    moe.shared_experts = SimpleNamespace(local_intermediate_size=768, gate_up_proj=None)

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
    from laoyao_infer.distributed.parallel_state import (
        DP_SHARED_GEMM_RS_MAX_CTAS,
        PCP_WEIGHT_AG_MAX_CTAS,
        PingPongMcBuffer,
        create_lamport_comm_channel,
        init_parallel_state,
    )
    from laoyao_infer.layers.latent_moe import build_shared_weight_ag_dst_idx
    from laoyao_infer.layers.linear import RowParallelLinear
    from laoyao_infer.layers.norm import FusedRMSNormGated

    ps = init_parallel_state(rank=rank, world_size=2, cp_size=2, ep_size=2, master_addr="127.0.0.1", master_port=str(port))
    dev = torch.device("cuda", rank)
    try:
        assert ps.cp_group is not None
        ch = create_lamport_comm_channel(
            ps.cp_group,
            device=dev,
            data_stage_bytes=256 * 1024,
            gemm_rs_stage_bytes=256 * 1024,
            meta_stage_bytes=64 * 1024,
            need_gemm_rs=True,
            need_meta=True,
        )
        assert ch.meta is not None and ch.meta.stage_bytes == 64 * 1024 and ch.meta is not ch.data
        if ch.data.use_multicast:
            assert ch.gemm_rs is not None and ch.gemm_rs.num_stages == 2 and ch.gemm_rs is not ch.data
        ps.bind_cp_comm_buffer(ch)
        ps.bind_ep_comm_buffer(ch)
        ps.bind_kda_comm_buffer(ch)
        cp_mc = PingPongMcBuffer(ps.cp_group, 1024 * 1024, dev) if ch.data.use_multicast else None
        ps.bind_cp_mc_buffer(cp_mc)

        # 1. PcpStepLayout.gather_to_global Direct-Scatter on bf16 AND binary uint8 (with 0x80000000 sentinel bytes!).
        for reqs in ([(1, 0, 64)], [(1, 0, 35), (2, 0, 18)]):
            batch = _make_batch(reqs, dev)
            p_loc = max(sum(zigzag_segment(b, e, r, 2).token_count for _, b, e in reqs) for r in range(2))
            _, layout = partition_step_batch(batch, CpStepMeta(active_cp_size=2, padded_local_tokens=p_loc))
            torch.manual_seed(100 + rank)
            local_x = torch.randn((p_loc, 128), dtype=torch.bfloat16, device=dev)
            ref = ps.cp_all_gather(local_x).index_select(0, layout.restore_idx)
            with patch("laoyao_ops.lamport_all_gather", wraps=laoyao_ops.lamport_all_gather) as ag_spy:
                got = layout.gather_to_global(local_x)
                assert ag_spy.call_count == 1
                if cp_mc is not None:
                    assert ag_spy.call_args.kwargs.get("out_mc_ptr") is not None
            assert torch.equal(got, ref), f"Direct-Scatter gather_to_global mismatch for reqs={reqs}"

            # Binary uint8 payload explicitly containing -0.0f (0x80000000) bytes must hit 1-pass MC (0 NCCL) safely.
            local_u8 = torch.randint(0, 256, (p_loc, 736), dtype=torch.uint8, device=dev)
            local_u8[:, :4] = torch.tensor([0x00, 0x00, 0x00, 0x80], dtype=torch.uint8, device=dev)
            ref_u8_flat = torch.empty((2 * p_loc, 736), dtype=torch.uint8, device=dev)
            torch.distributed.all_gather_single(ref_u8_flat, local_u8, group=ps.cp_group)
            with patch("laoyao_ops.lamport_all_gather", wraps=laoyao_ops.lamport_all_gather) as ag_spy:
                got_u8_flat = ps.cp_all_gather(local_u8)
                got_u8_sc = layout.gather_to_global(local_u8)
                if cp_mc is not None:
                    assert ag_spy.call_count == 2
                    assert all(c.kwargs.get("out_mc_ptr") is not None for c in ag_spy.call_args_list)
            assert torch.equal(got_u8_flat, ref_u8_flat), f"uint8 cp_all_gather mismatch for reqs={reqs}"
            assert torch.equal(got_u8_sc, ref_u8_flat.index_select(0, layout.restore_idx))

        # 1b. In-place FusedRMSNormGated parity (F1).
        o_norm = FusedRMSNormGated(128, 1e-5, dev)
        torch.manual_seed(150 + rank)
        o_norm.weight.data.copy_(torch.randn_like(o_norm.weight) * 0.2 + 1.0)
        x_norm = torch.randn((32, 4, 128), dtype=torch.bfloat16, device=dev)
        g_norm = torch.randn((32, 4, 128), dtype=torch.bfloat16, device=dev)
        ref_norm = o_norm(x_norm, g_norm)
        x_in = x_norm.clone()
        got_norm = o_norm(x_in, g_norm, inplace=True)
        assert got_norm.data_ptr() == x_in.data_ptr()
        assert torch.equal(got_norm, ref_norm)

        # 2. Isolated 64 KiB meta buffer routing for kda_all_gather_int32 (small -> meta, oversized -> data).
        small_meta = torch.tensor([[rank + 1, rank + 10, 1, 0]], dtype=torch.int32, device=dev)
        with patch("laoyao_ops.lamport_all_gather", wraps=laoyao_ops.lamport_all_gather) as ag_spy:
            g_meta = ps.kda_all_gather_int32(small_meta)
            assert ag_spy.call_count == 1 and ag_spy.call_args.args[1] is ch.meta
        assert g_meta.tolist() == [[1, 10, 1, 0], [2, 11, 1, 0]]

        # 3. Lowered GEMM-RS thresholds & dedicated 2-stage MC buffer isolation across CP / EP / DP KDA.
        proj = RowParallelLinear(256, 512, torch.bfloat16, dev, bias=False, reduce_results=False, shard_rank=rank, shard_size=2)
        torch.manual_seed(200 + rank)
        proj.weight.data.copy_(torch.randn_like(proj.weight) * 0.02)
        expected_rs_buf = ch.gemm_rs if ch.gemm_rs is not None else ch.data
        for p_loc, expect_cp, expect_ep, expect_kda in (
            (32, False, False, False),   # M=64  < 128
            (64, True, True, False),     # M=128 >= 128 (CP/EP fused), < 512 (DP KDA unfused)
            (256, True, True, True),     # M=512 >= 512 (all fused)
        ):
            torch.manual_seed(300 + rank + p_loc)
            a = torch.randn((2 * p_loc, 128), dtype=torch.bfloat16, device=dev) * 0.1
            ref = ps.cp_reduce_scatter(proj(a))
            for fn, expect, max_ctas in (
                (ps.cp_linear_reduce_scatter, expect_cp, None),
                (ps.ep_linear_reduce_scatter, expect_ep, DP_SHARED_GEMM_RS_MAX_CTAS),
                (ps.kda_linear_reduce_scatter, expect_kda, None),
            ):
                with patch("laoyao_ops.gemm_reduce_scatter", wraps=laoyao_ops.gemm_reduce_scatter) as spy:
                    got = fn(a, proj, max_ctas=max_ctas)
                    assert (spy.call_count == 1) == expect, f"{fn.__name__} fused={expect} mismatch at M={2*p_loc}"
                    if expect:
                        assert spy.call_args.args[2] is expected_rs_buf
                        assert spy.call_args.kwargs.get("max_ctas") == max_ctas
                cos = F.cosine_similarity(got.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
                assert cos >= 0.99999, f"{fn.__name__} parity failed at M={2*p_loc}: cos={cos}"

        # 4. LatentMoE Stage 2/3 fused shared-expert GEMM-RS (max_ctas=112) vs unfused parity on aux_stream.
        moe = LatentMoE(
            hidden_size=256,
            latent_size=256,
            moe_intermediate_size=128,
            num_experts=4,
            top_k=2,
            dtype=torch.bfloat16,
            device=dev,
            num_shared_experts=2,
        )
        symm = laoyao_ops.create_mxfp4_mega_moe_buffer(
            ps.ep_group,
            max_num_tokens=128,
            hidden_size=256,
            intermediate_size=128,
            num_local_experts=2,
            top_k=2,
            device=dev,
        )
        moe.bind_symm_buffer(symm)
        torch.manual_seed(400)
        for p in moe.parameters():
            p.data.copy_(torch.randn_like(p) * 0.02)
        moe.load_unquantized_experts(
            torch.randn((4, 128, 256), dtype=torch.bfloat16) * 0.05,
            torch.randn((4, 128, 256), dtype=torch.bfloat16) * 0.05,
            torch.randn((4, 256, 128), dtype=torch.bfloat16) * 0.05,
        )
        assert moe.shared_experts is not None
        ref_w_gu = ps.ep_all_gather(moe.shared_experts.gate_up_proj.weight)
        ref_w_down = ps.ep_all_gather(moe.shared_experts.down_proj.weight.t().contiguous())
        se_dst_idx = build_shared_weight_ag_dst_idx(2, moe.shared_experts.local_intermediate_size, dev)
        se_mc = (
            PingPongMcBuffer(ps.ep_group, 2 * 3 * moe.shared_experts.local_intermediate_size * 256 * 2, dev)
            if ch.data.use_multicast
            else None
        )
        moe.bind_shared_ag_buffer(se_mc, se_dst_idx)
        with patch("laoyao_ops.lamport_all_gather", wraps=laoyao_ops.lamport_all_gather) as ag_spy:
            w_gu, w_down = moe.gather_shared_weights()
            assert ag_spy.call_count == 1
            assert ag_spy.call_args.kwargs.get("max_ctas") == PCP_WEIGHT_AG_MAX_CTAS
            if se_mc is not None:
                assert ag_spy.call_args.kwargs.get("out_mc_ptr") is not None
            assert w_gu.shape == (512, 256) and w_down.shape == (256, 256)
            assert torch.equal(w_gu, ref_w_gu) and torch.equal(w_down, ref_w_down)
        aux_s = torch.cuda.Stream(device=dev)
        down_s = torch.cuda.Stream(device=dev)
        from laoyao_infer.worker.forward_context import set_forward_context

        # 4a. 3-way Stage 1 (T=32 < 64 router-on-main & T=64 >= 64 AG-on-main) + Stage 3 fused GEMM-RS parity.
        for t_ep in (32, 64):
            ctx_3way = ForwardContext(
                attn_backends=[],
                attn_metadata=[],
                ep_meta=EpStepMeta(padded_tokens=t_ep, is_decode=True),
                aux_stream=aux_s,
                aux_events=(torch.cuda.Event(), torch.cuda.Event()),
                down_proj_stream=down_s,
                down_proj_event=torch.cuda.Event(),
            )
            ctx_2way = ForwardContext(
                attn_backends=[],
                attn_metadata=[],
                ep_meta=EpStepMeta(padded_tokens=t_ep, is_decode=True),
                aux_stream=aux_s,
                aux_events=(torch.cuda.Event(), torch.cuda.Event()),
            )
            torch.manual_seed(500 + rank + t_ep)
            x_in = torch.randn((t_ep, 256), dtype=torch.bfloat16, device=dev)
            with set_forward_context(ctx_3way):
                if t_ep == 64:
                    with patch("laoyao_ops.gemm_reduce_scatter", wraps=laoyao_ops.gemm_reduce_scatter) as spy:
                        out_3way = moe(x_in)
                        assert spy.call_count == 1 and spy.call_args.args[2] is expected_rs_buf
                        assert spy.call_args.kwargs.get("max_ctas") == DP_SHARED_GEMM_RS_MAX_CTAS
                else:
                    out_3way = moe(x_in)
            with set_forward_context(ctx_2way):
                with patch.object(ps, "can_ep_linear_reduce_scatter", return_value=False):
                    out_ref = moe(x_in)
            cos = F.cosine_similarity(out_3way.float().reshape(-1), out_ref.float().reshape(-1), dim=0).item()
            assert cos >= 0.9999, f"LatentMoE 3-way Stage 1 / Stage 3 parity failed at T={t_ep}: cos={cos}"
        aux_s.synchronize()
        down_s.synchronize()
        moe.bind_shared_ag_buffer(None, None)
        moe.bind_symm_buffer(None)
        ps.bind_cp_mc_buffer(None)
        del se_mc, cp_mc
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
