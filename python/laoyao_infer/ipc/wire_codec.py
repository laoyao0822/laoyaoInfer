"""Compact little-endian binary wire codec matching csrc/engine/worker_channel/wire_codec.{h,cpp}."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import array
import os
import socket
import struct
from typing import Optional, Sequence, Union

FRAME_HEADER_BYTES = 5
MAX_FRAME_PAYLOAD_BYTES = 256 * 1024 * 1024


class MsgType(IntEnum):
    HANDSHAKE_PROBE = 1
    INIT_KV = 2
    INIT_ACK = 3
    EXEC_PLAN = 4
    EXEC_OUTPUT = 5
    SHUTDOWN = 6
    LOAD_PEER_AGENT = 7
    SUBMIT_TRANSFER_BATCH = 8
    TRANSFER_BATCH_ACK = 9


class CacheGroupKind(IntEnum):
    FULL = 0
    SWA = 1
    LINEAR_STATE = 2


class PoolTier(IntEnum):
    DEVICE_HBM = 0
    HOST_DRAM = 1


class ExecutionKind(IntEnum):
    PREFILL = 0
    DECODE = 1
    CLEANUP = 2
    DUMMY = 3


class GraphMode(IntEnum):
    EAGER = 0
    FULL = 1


@dataclass
class CacheGroupSpec:
    kind: CacheGroupKind = CacheGroupKind.FULL
    window_tokens: int = 0
    checkpoint_interval: int = 0


@dataclass
class LocalPoolSpec:
    local_pool_id: int = 0
    available_blocks: int = 0
    group_indices: list[int] = field(default_factory=list)
    tier: PoolTier = PoolTier.DEVICE_HBM
    tp_shared: bool = False
    bytes_per_block: int = 0
    shard_size: int = 0


@dataclass
class WorkerSpec:
    rank: int = 0
    page_size: int = 0
    groups: list[CacheGroupSpec] = field(default_factory=list)
    pools: list[LocalPoolSpec] = field(default_factory=list)
    numa_node: int = -1


@dataclass
class LocalPoolAllocation:
    local_pool_id: int = 0
    num_blocks: int = 0
    tier: PoolTier = PoolTier.DEVICE_HBM
    bytes_per_block: int = 0
    shm_fd_index: int = -1


@dataclass
class KVInitPlan:
    rank: int = 0
    cache_namespace: str = ""
    page_size: int = 0
    pools: list[LocalPoolAllocation] = field(default_factory=list)


@dataclass
class RegisteredPoolInfo:
    local_pool_id: int = 0
    tier: PoolTier = PoolTier.DEVICE_HBM
    base_addr: int = 0
    num_layers: int = 0
    page_bytes_per_layer: int = 0
    page_offset: int = 0
    layer_stride_bytes: int = 0
    device_id: int = 0
    rkey: int = 0


@dataclass
class WorkerTransferMeta:
    agent_name: str = ""
    agent_metadata: bytes = b""
    pools: list[RegisteredPoolInfo] = field(default_factory=list)


@dataclass
class InitAck:
    ok: bool = True
    error: str = ""
    transfer_meta: Optional[WorkerTransferMeta] = None


@dataclass
class FullSlotDelta:
    appended_pages: list[int] = field(default_factory=list)


@dataclass
class SwaSlotDelta:
    slot_base: int = 0
    appended_pages: list[int] = field(default_factory=list)


@dataclass
class LinearStateDelta:
    working_slot: Optional[int] = None
    restore_from: Optional[int] = None
    clear_restore_from: bool = False
    checkpoint_pos: int = 0
    checkpoint_slot: Optional[int] = None


SlotDeltaPayload = Union[FullSlotDelta, SwaSlotDelta, LinearStateDelta]


@dataclass
class GroupSlotDelta:
    local_group_id: int = 0
    local_pool_id: int = 0
    payload: SlotDeltaPayload = field(default_factory=FullSlotDelta)


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: Optional[int] = None


@dataclass
class MultimodalItem:
    mm_hash: bytes = b""
    offset: int = 0
    length: int = 0
    payload: bytes = b""


@dataclass
class NewRequestExec:
    request_id: str = ""
    prompt_token_ids: list[int] = field(default_factory=list)
    max_new_tokens: int = 0
    eos_token_ids: list[int] = field(default_factory=list)
    begin: int = 0
    end: int = 0
    sample: bool = False
    slots: list[GroupSlotDelta] = field(default_factory=list)
    initial_decode_token: Optional[int] = None
    sampling: SamplingParams = field(default_factory=SamplingParams)
    multimodal_items: list[MultimodalItem] = field(default_factory=list)


@dataclass
class CachedRequestExec:
    request_id: str = ""
    begin: int = 0
    end: int = 0
    sample: bool = False
    slot_deltas: list[GroupSlotDelta] = field(default_factory=list)


@dataclass
class KVTransferOp:
    transfer_id: int = 0
    src_local_pool_id: int = 0
    src_page_id: int = 0
    dst_local_pool_id: int = 0
    dst_page_id: int = 0


@dataclass
class GraphStepMeta:
    mode: GraphMode = GraphMode.EAGER
    padded_tokens: int = 0
    padded_bs: int = 0


@dataclass
class EpStepMeta:
    padded_tokens: int = 0
    is_decode: bool = True


@dataclass
class CpStepMeta:
    active_cp_size: int = 1
    padded_local_tokens: int = 0


@dataclass
class ExecutionPlan:
    step_id: int = 0
    rank: int = 0
    kind: ExecutionKind = ExecutionKind.PREFILL
    new_requests: list[NewRequestExec] = field(default_factory=list)
    cached_requests: list[CachedRequestExec] = field(default_factory=list)
    finished_request_ids: list[str] = field(default_factory=list)
    transfers: list[KVTransferOp] = field(default_factory=list)
    graph_meta: Optional[GraphStepMeta] = None
    ep_meta: Optional[EpStepMeta] = None
    cp_meta: Optional[CpStepMeta] = None


@dataclass
class WorkerItemOutput:
    request_id: str = ""
    confirmed_end: int = 0
    output_tokens: list[int] = field(default_factory=list)
    failed: bool = False


@dataclass
class TransferResult:
    transfer_id: int = 0
    success: bool = True


@dataclass
class WorkerOutput:
    step_id: Optional[int] = None
    rank: int = 0
    items: list[WorkerItemOutput] = field(default_factory=list)
    completed_transfers: list[TransferResult] = field(default_factory=list)


@dataclass(slots=True)
class TransferSliceOp:
    local_addr: int
    remote_addr: int
    num_bytes: int
    local_dev: int
    remote_dev: int
    local_tier: PoolTier
    remote_tier: PoolTier


class _Writer:
    def __init__(self, msg_type: MsgType) -> None:
        self._msg_type = msg_type
        self._chunks: list[bytes] = []

    def u8(self, v: int) -> None:
        self._chunks.append(struct.pack("<B", v))

    def flag(self, v: bool) -> None:
        self.u8(1 if v else 0)

    def u32(self, v: int) -> None:
        self._chunks.append(struct.pack("<I", v))

    def i32(self, v: int) -> None:
        self._chunks.append(struct.pack("<i", v))

    def u64(self, v: int) -> None:
        self._chunks.append(struct.pack("<Q", v))

    def s(self, v: str) -> None:
        raw = v.encode("utf-8")
        self.u32(len(raw))
        if raw:
            self._chunks.append(raw)

    def b(self, raw: bytes) -> None:
        self.u32(len(raw))
        if raw:
            self._chunks.append(raw)

    def i32_vec(self, vals: Sequence[int]) -> None:
        n = len(vals)
        self.u32(n)
        if n:
            self._chunks.append(struct.pack(f"<{n}i", *vals))

    def u32_vec(self, vals: Sequence[int]) -> None:
        n = len(vals)
        self.u32(n)
        if n:
            self._chunks.append(struct.pack(f"<{n}I", *vals))

    def finish(self) -> bytes:
        payload = b"".join(self._chunks)
        if len(payload) > MAX_FRAME_PAYLOAD_BYTES:
            raise ValueError("wire frame exceeds maximum payload size")
        return struct.pack("<IB", len(payload), int(self._msg_type)) + payload


class _Reader:
    def __init__(self, payload: bytes | memoryview) -> None:
        self._buf = memoryview(payload)
        self._pos = 0

    def _require(self, n: int) -> None:
        if n > len(self._buf) - self._pos:
            raise ValueError("truncated wire frame")

    def u8(self) -> int:
        self._require(1)
        val = self._buf[self._pos]
        self._pos += 1
        return val

    def flag(self) -> bool:
        val = self.u8()
        if val > 1:
            raise ValueError("invalid bool byte in wire frame")
        return val == 1

    def u32(self) -> int:
        self._require(4)
        (val,) = struct.unpack_from("<I", self._buf, self._pos)
        self._pos += 4
        return val

    def i32(self) -> int:
        self._require(4)
        (val,) = struct.unpack_from("<i", self._buf, self._pos)
        self._pos += 4
        return val

    def f32(self) -> float:
        self._require(4)
        (val,) = struct.unpack_from("<f", self._buf, self._pos)
        self._pos += 4
        return val

    def u64(self) -> int:
        self._require(8)
        (val,) = struct.unpack_from("<Q", self._buf, self._pos)
        self._pos += 8
        return val

    def i64(self) -> int:
        self._require(8)
        (val,) = struct.unpack_from("<q", self._buf, self._pos)
        self._pos += 8
        return val

    def opt_u64(self) -> Optional[int]:
        return self.u64() if self.flag() else None

    def opt_i64(self) -> Optional[int]:
        return self.i64() if self.flag() else None

    def b(self) -> bytes:
        n = self.u32()
        self._require(n)
        raw = bytes(self._buf[self._pos : self._pos + n])
        self._pos += n
        return raw

    def fixed_bytes(self, n: int) -> bytes:
        self._require(n)
        raw = bytes(self._buf[self._pos : self._pos + n])
        self._pos += n
        return raw

    def s(self) -> str:
        return self.b().decode("utf-8")

    def i32_vec(self) -> list[int]:
        n = self.u32()
        self._require(n * 4)
        vals = list(struct.unpack_from(f"<{n}i", self._buf, self._pos)) if n else []
        self._pos += n * 4
        return vals

    def u64_vec(self) -> list[int]:
        n = self.u32()
        self._require(n * 8)
        vals = list(struct.unpack_from(f"<{n}Q", self._buf, self._pos)) if n else []
        self._pos += n * 8
        return vals

    def expect_eof(self) -> None:
        if self._pos != len(self._buf):
            raise ValueError("trailing bytes in wire frame")


def _read_slot_deltas(r: _Reader) -> list[GroupSlotDelta]:
    n = r.u32()
    out: list[GroupSlotDelta] = []
    for _ in range(n):
        local_group_id = r.u32()
        local_pool_id = r.u32()
        tag = r.u8()
        if tag == 0:
            payload: SlotDeltaPayload = FullSlotDelta(r.u64_vec())
        elif tag == 1:
            payload = SwaSlotDelta(r.u64(), r.u64_vec())
        elif tag == 2:
            payload = LinearStateDelta(r.opt_u64(), r.opt_u64(), r.flag(), r.u64(), r.opt_u64())
        else:
            raise ValueError(f"invalid GroupSlotDelta payload tag: {tag}")
        out.append(GroupSlotDelta(local_group_id, local_pool_id, payload))
    return out


def encode_worker_spec(spec: WorkerSpec) -> bytes:
    w = _Writer(MsgType.HANDSHAKE_PROBE)
    w.u32(spec.rank)
    w.u32(spec.page_size)
    w.u32(len(spec.groups))
    for g in spec.groups:
        w.u8(int(g.kind))
        w.u64(g.window_tokens)
        w.u64(g.checkpoint_interval)
    w.u32(len(spec.pools))
    for p in spec.pools:
        w.u32(p.local_pool_id)
        w.u64(p.available_blocks)
        w.u32_vec(p.group_indices)
        w.u8(int(p.tier))
        w.flag(p.tp_shared)
        w.u64(p.bytes_per_block)
        w.u32(p.shard_size)
    w.i32(spec.numa_node)
    return w.finish()


def encode_init_ack(ack: InitAck) -> bytes:
    w = _Writer(MsgType.INIT_ACK)
    w.flag(ack.ok)
    w.s(ack.error)
    w.flag(ack.transfer_meta is not None)
    if ack.transfer_meta is not None:
        tm = ack.transfer_meta
        w.s(tm.agent_name)
        w.b(tm.agent_metadata)
        w.u32(len(tm.pools))
        for p in tm.pools:
            w.u32(p.local_pool_id)
            w.u8(int(p.tier))
            w.u64(p.base_addr)
            w.u64(p.num_layers)
            w.u64(p.page_bytes_per_layer)
            w.u64(p.page_offset)
            w.u64(p.layer_stride_bytes)
            w.u32(p.device_id)
            w.u32(p.rkey)
    return w.finish()


def encode_worker_output(output: WorkerOutput) -> bytes:
    w = _Writer(MsgType.EXEC_OUTPUT)
    w.flag(output.step_id is not None)
    if output.step_id is not None:
        w.u64(output.step_id)
    w.u32(output.rank)
    w.u32(len(output.items))
    for item in output.items:
        w.s(item.request_id)
        w.u64(item.confirmed_end)
        w.i32_vec(item.output_tokens)
        w.flag(item.failed)
    w.u32(len(output.completed_transfers))
    for done in output.completed_transfers:
        w.u64(done.transfer_id)
        w.flag(done.success)
    return w.finish()


def decode_kv_init_plan(payload: bytes | memoryview) -> KVInitPlan:
    r = _Reader(payload)
    rank = r.u32()
    cache_namespace = r.s()
    page_size = r.u32()
    n = r.u32()
    pools = [LocalPoolAllocation(r.u32(), r.u64(), PoolTier(r.u8()), r.u64(), r.i32()) for _ in range(n)]
    r.expect_eof()
    return KVInitPlan(rank, cache_namespace, page_size, pools)


def decode_execution_plan(payload: bytes | memoryview) -> ExecutionPlan:
    r = _Reader(payload)
    step_id = r.u64()
    rank = r.u32()
    kind = ExecutionKind(r.u8())

    n_new = r.u32()
    new_requests: list[NewRequestExec] = []
    for _ in range(n_new):
        new_requests.append(
            NewRequestExec(
                request_id=r.s(),
                prompt_token_ids=r.i32_vec(),
                max_new_tokens=r.u64(),
                eos_token_ids=r.i32_vec(),
                begin=r.u64(),
                end=r.u64(),
                sample=r.flag(),
                slots=_read_slot_deltas(r),
                initial_decode_token=r.i32() if r.flag() else None,
                sampling=SamplingParams(
                    temperature=r.f32(),
                    top_p=r.f32(),
                    top_k=r.i32(),
                    seed=r.opt_i64(),
                ),
                multimodal_items=[
                    MultimodalItem(
                        mm_hash=r.fixed_bytes(32),
                        offset=r.u64(),
                        length=r.u64(),
                        payload=r.b(),
                    )
                    for _ in range(r.u32())
                ],
            )
        )

    n_cached = r.u32()
    cached_requests: list[CachedRequestExec] = []
    for _ in range(n_cached):
        cached_requests.append(
            CachedRequestExec(
                request_id=r.s(),
                begin=r.u64(),
                end=r.u64(),
                sample=r.flag(),
                slot_deltas=_read_slot_deltas(r),
            )
        )

    n_fin = r.u32()
    finished_ids = [r.s() for _ in range(n_fin)]
    n_xfers = r.u32()
    transfers = [
        KVTransferOp(
            transfer_id=r.u64(),
            src_local_pool_id=r.u32(),
            src_page_id=r.u64(),
            dst_local_pool_id=r.u32(),
            dst_page_id=r.u64(),
        )
        for _ in range(n_xfers)
    ]
    graph_meta: Optional[GraphStepMeta] = None
    if r.flag():
        graph_meta = GraphStepMeta(
            mode=GraphMode(r.u8()),
            padded_tokens=r.u64(),
            padded_bs=r.u64(),
        )
    ep_meta: Optional[EpStepMeta] = (
        EpStepMeta(padded_tokens=r.u64(), is_decode=r.flag()) if r.flag() else None
    )
    cp_meta: Optional[CpStepMeta] = (
        CpStepMeta(active_cp_size=r.u32(), padded_local_tokens=r.u64()) if r.flag() else None
    )
    r.expect_eof()
    return ExecutionPlan(
        step_id, rank, kind, new_requests, cached_requests, finished_ids, transfers, graph_meta, ep_meta, cp_meta
    )


def encode_transfer_batch_ack(sub_batch_id: int, ok: bool, error: str) -> bytes:
    w = _Writer(MsgType.TRANSFER_BATCH_ACK)
    w.u64(sub_batch_id)
    w.flag(ok)
    w.s(error)
    return w.finish()


def decode_load_peer_agent(payload: bytes | memoryview) -> tuple[str, bytes]:
    r = _Reader(payload)
    agent_name = r.s()
    metadata = r.b()
    r.expect_eof()
    return agent_name, metadata


def decode_transfer_batch(payload: bytes | memoryview) -> tuple[int, bool, str, list[TransferSliceOp]]:
    r = _Reader(payload)
    sub_batch_id = r.u64()
    is_write = r.flag()
    remote_agent = r.s()
    n_ops = r.u32()
    ops = [
        TransferSliceOp(
            local_addr=r.u64(),
            remote_addr=r.u64(),
            num_bytes=r.u64(),
            local_dev=r.u32(),
            remote_dev=r.u32(),
            local_tier=PoolTier(r.u8()),
            remote_tier=PoolTier(r.u8()),
        )
        for _ in range(n_ops)
    ]
    r.expect_eof()
    return sub_batch_id, is_write, remote_agent, ops


class IpcSocket:
    """Thin framed socket wrapper over the inherited AF_UNIX socketpair fd."""

    def __init__(self, fd: int) -> None:
        self._sock = socket.socket(fileno=fd)

    def fileno(self) -> int:
        return self._sock.fileno()

    def send_frame(self, frame: bytes) -> None:
        self._sock.sendall(frame)

    def _recv_exact(self, n: int) -> Optional[bytes]:
        if n == 0:
            return b""
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            chunk = self._sock.recv_into(view[got:])
            if chunk == 0:
                if got == 0:
                    return None
                raise EOFError("unexpected EOF mid-frame")
            got += chunk
        return bytes(buf)

    def recv_frame(self) -> Optional[tuple[MsgType, bytes]]:
        hdr = self._recv_exact(FRAME_HEADER_BYTES)
        if hdr is None:
            return None
        payload_len, msg_type_raw = struct.unpack("<IB", hdr)
        if payload_len > MAX_FRAME_PAYLOAD_BYTES:
            raise ValueError(f"frame payload exceeds limit: {payload_len}")
        payload = self._recv_exact(payload_len)
        if payload is None:
            raise EOFError("unexpected EOF reading frame payload")
        return MsgType(msg_type_raw), payload

    def recv_frame_with_fds(self, max_fds: int = 64) -> Optional[tuple[MsgType, bytes, list[int]]]:
        """Receive one binary frame plus any SCM_RIGHTS file descriptors attached to the stream."""
        fds: list[int] = []
        hdr = bytearray()
        cmsg_space = socket.CMSG_SPACE(max_fds * array.array("i").itemsize)
        msg_flags = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
        try:
            while len(hdr) < FRAME_HEADER_BYTES:
                need = FRAME_HEADER_BYTES - len(hdr)
                chunk, ancdata, flags, _ = self._sock.recvmsg(need, cmsg_space, msg_flags)
                for cmsg_level, cmsg_type, cmsg_data in ancdata:
                    if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                        arr = array.array("i")
                        arr.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % arr.itemsize)])
                        fds.extend(arr)
                if flags & getattr(socket, "MSG_CTRUNC", 0):
                    raise RuntimeError("SCM_RIGHTS control message truncated during recv_frame_with_fds")
                if not chunk:
                    if not hdr:
                        for fd in fds:
                            os.close(fd)
                        return None
                    raise EOFError("unexpected EOF mid-frame header")
                hdr.extend(chunk)
            payload_len, msg_type_raw = struct.unpack("<IB", hdr)
            if payload_len > MAX_FRAME_PAYLOAD_BYTES:
                raise ValueError(f"frame payload exceeds limit: {payload_len}")
            payload = self._recv_exact(payload_len)
            if payload is None:
                raise EOFError("unexpected EOF reading frame payload")
            return MsgType(msg_type_raw), payload, fds
        except Exception:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

    def shutdown(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self) -> None:
        self._sock.close()
