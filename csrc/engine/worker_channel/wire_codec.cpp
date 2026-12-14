#include "engine/worker_channel/wire_codec.h"

#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace laoyao::infer::wire {
namespace {

class Writer {
public:
    explicit Writer(MsgType type) {
        buf_.resize(kFrameHeaderBytes, 0);
        buf_[4] = static_cast<std::uint8_t>(type);
    }

    void u8(std::uint8_t v) { buf_.push_back(v); }
    void flag(bool v) { u8(v ? 1u : 0u); }

    void u32(std::uint32_t v) {
        const auto pos = buf_.size();
        buf_.resize(pos + 4);
        buf_[pos + 0] = static_cast<std::uint8_t>(v & 0xFFu);
        buf_[pos + 1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
        buf_[pos + 2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
        buf_[pos + 3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
    }

    void i32(std::int32_t v) { u32(static_cast<std::uint32_t>(v)); }
    void f32(float v) { u32(std::bit_cast<std::uint32_t>(v)); }

    void u64(std::uint64_t v) {
        const auto pos = buf_.size();
        buf_.resize(pos + 8);
        for (int i = 0; i < 8; ++i) buf_[pos + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
    }

    void i64(std::int64_t v) { u64(static_cast<std::uint64_t>(v)); }

    void count(std::size_t n) {
        if (n > std::numeric_limits<std::uint32_t>::max()) throw std::runtime_error("wire vector exceeds u32");
        u32(static_cast<std::uint32_t>(n));
    }

    void str(const std::string& s) {
        count(s.size());
        const auto pos = buf_.size();
        buf_.resize(pos + s.size());
        if (!s.empty()) std::memcpy(buf_.data() + pos, s.data(), s.size());
    }

    void raw(std::span<const std::uint8_t> bytes) {
        const auto pos = buf_.size();
        buf_.resize(pos + bytes.size());
        if (!bytes.empty()) std::memcpy(buf_.data() + pos, bytes.data(), bytes.size());
    }

    void opt_u64(const std::optional<std::uint64_t>& v) {
        flag(v.has_value());
        if (v) u64(*v);
    }

    void opt_i64(const std::optional<std::int64_t>& v) {
        flag(v.has_value());
        if (v) i64(*v);
    }

    void i32_vec(const std::vector<std::int32_t>& vec) {
        count(vec.size());
        for (const auto x : vec) i32(x);
    }

    void u64_vec(const std::vector<std::uint64_t>& vec) {
        count(vec.size());
        for (const auto x : vec) u64(x);
    }

    [[nodiscard]] std::vector<std::uint8_t> finish() {
        const auto payload_size = buf_.size() - kFrameHeaderBytes;
        if (payload_size > kMaxFramePayloadBytes) throw std::runtime_error("wire frame exceeds maximum payload size");
        const auto len = static_cast<std::uint32_t>(payload_size);
        buf_[0] = static_cast<std::uint8_t>(len & 0xFFu);
        buf_[1] = static_cast<std::uint8_t>((len >> 8) & 0xFFu);
        buf_[2] = static_cast<std::uint8_t>((len >> 16) & 0xFFu);
        buf_[3] = static_cast<std::uint8_t>((len >> 24) & 0xFFu);
        return std::move(buf_);
    }

private:
    std::vector<std::uint8_t> buf_;
};

class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> data) : data_(data) {}

    [[nodiscard]] std::uint8_t u8() {
        require(1);
        return data_[pos_++];
    }

    [[nodiscard]] bool flag() {
        const auto v = u8();
        if (v > 1) throw std::runtime_error("invalid bool byte in wire frame");
        return v == 1;
    }

    [[nodiscard]] std::uint32_t u32() {
        require(4);
        const std::uint32_t v = static_cast<std::uint32_t>(data_[pos_]) |
                                (static_cast<std::uint32_t>(data_[pos_ + 1]) << 8) |
                                (static_cast<std::uint32_t>(data_[pos_ + 2]) << 16) |
                                (static_cast<std::uint32_t>(data_[pos_ + 3]) << 24);
        pos_ += 4;
        return v;
    }

    [[nodiscard]] std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
    [[nodiscard]] float f32() { return std::bit_cast<float>(u32()); }

    [[nodiscard]] std::uint64_t u64() {
        require(8);
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(data_[pos_ + static_cast<std::size_t>(i)]) << (8 * i);
        }
        pos_ += 8;
        return v;
    }

    [[nodiscard]] std::int64_t i64() { return static_cast<std::int64_t>(u64()); }

    [[nodiscard]] std::string str() {
        const auto len = static_cast<std::size_t>(u32());
        require(len);
        std::string s(reinterpret_cast<const char*>(data_.data() + pos_), len);
        pos_ += len;
        return s;
    }

    void raw(std::span<std::uint8_t> dst) {
        require(dst.size());
        if (!dst.empty()) std::memcpy(dst.data(), data_.data() + pos_, dst.size());
        pos_ += dst.size();
    }

    [[nodiscard]] std::optional<std::uint64_t> opt_u64() {
        if (!flag()) return std::nullopt;
        return u64();
    }

    [[nodiscard]] std::optional<std::int64_t> opt_i64() {
        if (!flag()) return std::nullopt;
        return i64();
    }

    [[nodiscard]] std::vector<std::int32_t> i32_vec() {
        const auto n = static_cast<std::size_t>(u32());
        require(n * 4);
        std::vector<std::int32_t> out(n);
        for (auto& x : out) x = i32();
        return out;
    }

    [[nodiscard]] std::vector<std::uint64_t> u64_vec() {
        const auto n = static_cast<std::size_t>(u32());
        require(n * 8);
        std::vector<std::uint64_t> out(n);
        for (auto& x : out) x = u64();
        return out;
    }

    void expect_eof() const {
        if (pos_ != data_.size()) throw std::runtime_error("trailing bytes in wire frame");
    }

private:
    void require(std::size_t n) const {
        if (n > data_.size() - pos_) throw std::runtime_error("truncated wire frame");
    }

    std::span<const std::uint8_t> data_;
    std::size_t pos_ = 0;
};

void write_slot_deltas(Writer& w, const std::vector<GroupSlotDelta>& deltas) {
    w.count(deltas.size());
    for (const auto& d : deltas) {
        w.u32(static_cast<std::uint32_t>(d.local_group_id));
        w.u32(static_cast<std::uint32_t>(d.local_pool_id));
        std::visit(
            [&](const auto& payload) {
                using T = std::decay_t<decltype(payload)>;
                if constexpr (std::is_same_v<T, FullSlotDelta>) {
                    w.u8(0);
                    w.u64_vec(payload.appended_pages);
                } else if constexpr (std::is_same_v<T, SwaSlotDelta>) {
                    w.u8(1);
                    w.u64(payload.slot_base);
                    w.u64_vec(payload.appended_pages);
                } else if constexpr (std::is_same_v<T, LinearStateDelta>) {
                    w.u8(2);
                    w.opt_u64(payload.working_slot);
                    w.opt_u64(payload.restore_from);
                    w.flag(payload.clear_restore_from);
                    w.u64(payload.checkpoint_pos);
                    w.opt_u64(payload.checkpoint_slot);
                }
            },
            d.payload);
    }
}

std::vector<GroupSlotDelta> read_slot_deltas(Reader& r) {
    const auto n = static_cast<std::size_t>(r.u32());
    std::vector<GroupSlotDelta> deltas;
    deltas.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        GroupSlotDelta d;
        d.local_group_id = r.u32();
        d.local_pool_id = r.u32();
        switch (r.u8()) {
        case 0:
            d.payload = FullSlotDelta{r.u64_vec()};
            break;
        case 1: {
            const auto base = static_cast<std::size_t>(r.u64());
            d.payload = SwaSlotDelta{base, r.u64_vec()};
            break;
        }
        case 2: {
            const auto working = r.opt_u64();
            const auto restore = r.opt_u64();
            const auto clear = r.flag();
            const auto ckpt_offset = static_cast<std::size_t>(r.u64());
            const auto ckpt_slot = r.opt_u64();
            d.payload = LinearStateDelta{working, restore, clear, ckpt_offset, ckpt_slot};
            break;
        }
        default:
            throw std::runtime_error("invalid GroupSlotDelta payload tag");
        }
        deltas.push_back(std::move(d));
    }
    return deltas;
}

}  // namespace

std::vector<std::uint8_t> encode_worker_spec(const WorkerSpec& spec) {
    Writer w(MsgType::HandshakeProbe);
    w.u32(static_cast<std::uint32_t>(spec.rank));
    w.u32(static_cast<std::uint32_t>(spec.page_size));
    w.count(spec.groups.size());
    for (const auto& g : spec.groups) {
        w.u8(static_cast<std::uint8_t>(g.kind));
        w.u64(g.window_tokens);
        w.u64(g.checkpoint_interval);
    }
    w.count(spec.pools.size());
    for (const auto& p : spec.pools) {
        w.u32(static_cast<std::uint32_t>(p.local_pool_id));
        w.u64(p.available_blocks);
        w.count(p.group_indices.size());
        for (const auto gi : p.group_indices) w.u32(static_cast<std::uint32_t>(gi));
        w.u8(static_cast<std::uint8_t>(p.tier));
        w.flag(p.tp_shared);
        w.u64(p.bytes_per_block);
        w.u32(static_cast<std::uint32_t>(p.shard_size));
    }
    w.i32(spec.numa_node);
    return w.finish();
}

std::vector<std::uint8_t> encode_kv_init_plan(const KVInitPlan& plan) {
    Writer w(MsgType::InitKV);
    w.u32(static_cast<std::uint32_t>(plan.rank));
    w.str(plan.cache_namespace);
    w.u32(static_cast<std::uint32_t>(plan.page_size));
    w.count(plan.pools.size());
    for (const auto& p : plan.pools) {
        w.u32(static_cast<std::uint32_t>(p.local_pool_id));
        w.u64(p.num_blocks);
        w.u8(static_cast<std::uint8_t>(p.tier));
        w.u64(p.bytes_per_block);
        w.i32(p.shm_fd_index);
    }
    return w.finish();
}

std::vector<std::uint8_t> encode_init_ack(const InitAck& ack) {
    Writer w(MsgType::InitAck);
    w.flag(ack.ok);
    w.str(ack.error);
    w.flag(ack.transfer_meta.has_value());
    if (ack.transfer_meta) {
        const auto& tm = *ack.transfer_meta;
        w.str(tm.agent_name);
        w.str(tm.agent_metadata);
        w.count(tm.pools.size());
        for (const auto& p : tm.pools) {
            w.u32(static_cast<std::uint32_t>(p.local_pool_id));
            w.u8(static_cast<std::uint8_t>(p.tier));
            w.u64(p.base_addr);
            w.u64(p.num_layers);
            w.u64(p.page_bytes_per_layer);
            w.u64(p.page_offset);
            w.u64(p.layer_stride_bytes);
            w.u32(p.device_id);
            w.u32(p.rkey);
        }
    }
    return w.finish();
}

std::vector<std::uint8_t> encode_execution_plan(const ExecutionPlan& plan) {
    Writer w(MsgType::ExecPlan);
    w.u64(plan.step_id);
    w.u32(static_cast<std::uint32_t>(plan.rank));
    w.u8(static_cast<std::uint8_t>(plan.kind));
    w.count(plan.new_requests.size());
    for (const auto& req : plan.new_requests) {
        w.str(req.request_id);
        w.i32_vec(req.prompt_token_ids);
        w.u64(req.max_new_tokens);
        w.i32_vec(req.eos_token_ids);
        w.u64(req.begin);
        w.u64(req.end);
        w.flag(req.sample);
        write_slot_deltas(w, req.slots);
        w.flag(req.initial_decode_token.has_value());
        if (req.initial_decode_token) w.i32(*req.initial_decode_token);
        w.f32(req.sampling.temperature);
        w.f32(req.sampling.top_p);
        w.i32(req.sampling.top_k);
        w.opt_i64(req.sampling.seed);
        w.count(req.multimodal_items.size());
        for (const auto& mm : req.multimodal_items) {
            w.raw(mm.span.mm_hash);
            w.u64(mm.span.offset);
            w.u64(mm.span.length);
            w.str(mm.payload);
        }
    }
    w.count(plan.cached_requests.size());
    for (const auto& req : plan.cached_requests) {
        w.str(req.request_id);
        w.u64(req.begin);
        w.u64(req.end);
        w.flag(req.sample);
        write_slot_deltas(w, req.slot_deltas);
    }
    w.count(plan.finished_request_ids.size());
    for (const auto& id : plan.finished_request_ids) w.str(id);
    w.count(plan.transfers.size());
    for (const auto& xfer : plan.transfers) {
        w.u64(xfer.transfer_id);
        w.u32(static_cast<std::uint32_t>(xfer.src_local_pool_id));
        w.u64(xfer.src_page_id);
        w.u32(static_cast<std::uint32_t>(xfer.dst_local_pool_id));
        w.u64(xfer.dst_page_id);
    }
    w.flag(plan.graph_meta.has_value());
    if (plan.graph_meta) {
        w.u8(static_cast<std::uint8_t>(plan.graph_meta->mode));
        w.u64(plan.graph_meta->padded_tokens);
        w.u64(plan.graph_meta->padded_bs);
    }
    w.flag(plan.ep_meta.has_value());
    if (plan.ep_meta) {
        w.u64(plan.ep_meta->padded_tokens);
        w.flag(plan.ep_meta->is_decode);
    }
    w.flag(plan.cp_meta.has_value());
    if (plan.cp_meta) {
        w.u32(static_cast<std::uint32_t>(plan.cp_meta->active_cp_size));
        w.u64(plan.cp_meta->padded_local_tokens);
    }
    return w.finish();
}

std::vector<std::uint8_t> encode_worker_output(const WorkerOutput& output) {
    Writer w(MsgType::ExecOutput);
    w.flag(output.step_id.has_value());
    if (output.step_id) w.u64(*output.step_id);
    w.u32(static_cast<std::uint32_t>(output.rank));
    w.count(output.items.size());
    for (const auto& item : output.items) {
        w.str(item.request_id);
        w.u64(item.confirmed_end);
        w.i32_vec(item.output_tokens);
        w.flag(item.failed);
    }
    w.count(output.completed_transfers.size());
    for (const auto& done : output.completed_transfers) {
        w.u64(done.transfer_id);
        w.flag(done.success);
    }
    return w.finish();
}

std::vector<std::uint8_t> encode_shutdown() { return Writer(MsgType::Shutdown).finish(); }

std::vector<std::uint8_t> encode_load_peer_agent(const LoadPeerAgentMsg& msg) {
    Writer w(MsgType::LoadPeerAgent);
    w.str(msg.agent_name);
    w.str(msg.agent_metadata);
    return w.finish();
}

std::vector<std::uint8_t> encode_transfer_batch(const TransferBatchMsg& msg) {
    Writer w(MsgType::SubmitTransferBatch);
    w.u64(msg.sub_batch_id);
    w.flag(msg.is_write);
    w.str(msg.remote_agent);
    w.count(msg.ops.size());
    for (const auto& op : msg.ops) {
        w.u64(op.local_addr);
        w.u64(op.remote_addr);
        w.u64(op.num_bytes);
        w.u32(op.local_device_id);
        w.u32(op.remote_device_id);
        w.u8(static_cast<std::uint8_t>(op.local_tier));
        w.u8(static_cast<std::uint8_t>(op.remote_tier));
    }
    return w.finish();
}

std::vector<std::uint8_t> encode_transfer_batch_ack(const TransferBatchAckMsg& ack) {
    Writer w(MsgType::TransferBatchAck);
    w.u64(ack.sub_batch_id);
    w.flag(ack.ok);
    w.str(ack.error);
    return w.finish();
}

WorkerSpec decode_worker_spec(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    WorkerSpec spec;
    spec.rank = r.u32();
    spec.page_size = r.u32();
    const auto num_groups = static_cast<std::size_t>(r.u32());
    spec.groups.reserve(num_groups);
    for (std::size_t i = 0; i < num_groups; ++i) {
        const auto kind_raw = r.u8();
        if (kind_raw > static_cast<std::uint8_t>(CacheGroupKind::LinearState)) {
            throw std::runtime_error("invalid CacheGroupKind in wire frame");
        }
        CacheGroupSpec g;
        g.kind = static_cast<CacheGroupKind>(kind_raw);
        g.window_tokens = static_cast<std::size_t>(r.u64());
        g.checkpoint_interval = static_cast<std::size_t>(r.u64());
        spec.groups.push_back(g);
    }
    const auto num_pools = static_cast<std::size_t>(r.u32());
    spec.pools.reserve(num_pools);
    for (std::size_t i = 0; i < num_pools; ++i) {
        LocalPoolSpec p;
        p.local_pool_id = r.u32();
        p.available_blocks = static_cast<std::size_t>(r.u64());
        const auto num_idx = static_cast<std::size_t>(r.u32());
        p.group_indices.reserve(num_idx);
        for (std::size_t j = 0; j < num_idx; ++j) p.group_indices.push_back(r.u32());
        const auto tier_raw = r.u8();
        if (tier_raw > static_cast<std::uint8_t>(PoolTier::HostDRAM)) {
            throw std::runtime_error("invalid PoolTier in WorkerSpec wire frame");
        }
        p.tier = static_cast<PoolTier>(tier_raw);
        p.tp_shared = r.flag();
        p.bytes_per_block = static_cast<std::size_t>(r.u64());
        p.shard_size = static_cast<std::size_t>(r.u32());
        spec.pools.push_back(std::move(p));
    }
    spec.numa_node = r.i32();
    r.expect_eof();
    return spec;
}

KVInitPlan decode_kv_init_plan(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    KVInitPlan plan;
    plan.rank = r.u32();
    plan.cache_namespace = r.str();
    plan.page_size = r.u32();
    const auto num_pools = static_cast<std::size_t>(r.u32());
    plan.pools.reserve(num_pools);
    for (std::size_t i = 0; i < num_pools; ++i) {
        const auto local_id = r.u32();
        const auto blocks = static_cast<std::size_t>(r.u64());
        const auto tier_raw = r.u8();
        if (tier_raw > static_cast<std::uint8_t>(PoolTier::HostDRAM)) {
            throw std::runtime_error("invalid PoolTier in KVInitPlan wire frame");
        }
        const auto bytes_per_block = static_cast<std::size_t>(r.u64());
        const auto shm_fd_index = r.i32();
        plan.pools.push_back({local_id, blocks, static_cast<PoolTier>(tier_raw), bytes_per_block, shm_fd_index});
    }
    r.expect_eof();
    return plan;
}

InitAck decode_init_ack(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    InitAck ack{r.flag(), r.str()};
    if (r.flag()) {
        WorkerTransferMeta tm;
        tm.agent_name = r.str();
        tm.agent_metadata = r.str();
        const auto num_pools = static_cast<std::size_t>(r.u32());
        tm.pools.reserve(num_pools);
        for (std::size_t i = 0; i < num_pools; ++i) {
            RegisteredPoolInfo p;
            p.local_pool_id = r.u32();
            const auto tier_raw = r.u8();
            if (tier_raw > static_cast<std::uint8_t>(PoolTier::HostDRAM)) {
                throw std::runtime_error("invalid PoolTier in InitAck wire frame");
            }
            p.tier = static_cast<PoolTier>(tier_raw);
            p.base_addr = r.u64();
            p.num_layers = static_cast<std::size_t>(r.u64());
            p.page_bytes_per_layer = static_cast<std::size_t>(r.u64());
            p.page_offset = static_cast<std::size_t>(r.u64());
            p.layer_stride_bytes = static_cast<std::size_t>(r.u64());
            p.device_id = r.u32();
            p.rkey = r.u32();
            tm.pools.push_back(p);
        }
        ack.transfer_meta = std::move(tm);
    }
    r.expect_eof();
    return ack;
}

ExecutionPlan decode_execution_plan(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    ExecutionPlan plan;
    plan.step_id = r.u64();
    plan.rank = r.u32();
    const auto kind_raw = r.u8();
    if (kind_raw > static_cast<std::uint8_t>(ExecutionKind::Dummy)) {
        throw std::runtime_error("invalid ExecutionKind in wire frame");
    }
    plan.kind = static_cast<ExecutionKind>(kind_raw);

    const auto num_new = static_cast<std::size_t>(r.u32());
    plan.new_requests.reserve(num_new);
    for (std::size_t i = 0; i < num_new; ++i) {
        NewRequestExec req;
        req.request_id = r.str();
        req.prompt_token_ids = r.i32_vec();
        req.max_new_tokens = static_cast<std::size_t>(r.u64());
        req.eos_token_ids = r.i32_vec();
        req.begin = static_cast<std::size_t>(r.u64());
        req.end = static_cast<std::size_t>(r.u64());
        req.sample = r.flag();
        req.slots = read_slot_deltas(r);
        if (r.flag()) req.initial_decode_token = r.i32();
        req.sampling.temperature = r.f32();
        req.sampling.top_p = r.f32();
        req.sampling.top_k = r.i32();
        req.sampling.seed = r.opt_i64();
        const auto num_mm = static_cast<std::size_t>(r.u32());
        req.multimodal_items.reserve(num_mm);
        for (std::size_t j = 0; j < num_mm; ++j) {
            MultimodalItem mm;
            r.raw(mm.span.mm_hash);
            mm.span.offset = static_cast<std::size_t>(r.u64());
            mm.span.length = static_cast<std::size_t>(r.u64());
            mm.payload = r.str();
            req.multimodal_items.push_back(std::move(mm));
        }
        plan.new_requests.push_back(std::move(req));
    }

    const auto num_cached = static_cast<std::size_t>(r.u32());
    plan.cached_requests.reserve(num_cached);
    for (std::size_t i = 0; i < num_cached; ++i) {
        CachedRequestExec req;
        req.request_id = r.str();
        req.begin = static_cast<std::size_t>(r.u64());
        req.end = static_cast<std::size_t>(r.u64());
        req.sample = r.flag();
        req.slot_deltas = read_slot_deltas(r);
        plan.cached_requests.push_back(std::move(req));
    }

    const auto num_fin = static_cast<std::size_t>(r.u32());
    plan.finished_request_ids.reserve(num_fin);
    for (std::size_t i = 0; i < num_fin; ++i) plan.finished_request_ids.push_back(r.str());

    const auto num_xfers = static_cast<std::size_t>(r.u32());
    plan.transfers.reserve(num_xfers);
    for (std::size_t i = 0; i < num_xfers; ++i) {
        KVTransferOp xfer;
        xfer.transfer_id = r.u64();
        xfer.src_local_pool_id = r.u32();
        xfer.src_page_id = r.u64();
        xfer.dst_local_pool_id = r.u32();
        xfer.dst_page_id = r.u64();
        plan.transfers.push_back(xfer);
    }
    if (r.flag()) {
        const auto mode_raw = r.u8();
        if (mode_raw > static_cast<std::uint8_t>(GraphMode::Full)) {
            throw std::runtime_error("invalid GraphMode in wire frame");
        }
        plan.graph_meta = GraphStepMeta{
            .mode = static_cast<GraphMode>(mode_raw),
            .padded_tokens = static_cast<std::size_t>(r.u64()),
            .padded_bs = static_cast<std::size_t>(r.u64()),
        };
    }
    if (r.flag()) {
        const auto padded_tokens = static_cast<std::size_t>(r.u64());
        const auto is_decode = r.flag();
        plan.ep_meta = EpStepMeta{.padded_tokens = padded_tokens, .is_decode = is_decode};
    }
    if (r.flag()) {
        const auto active_cp_size = r.u32();
        const auto padded_local_tokens = static_cast<std::size_t>(r.u64());
        plan.cp_meta = CpStepMeta{.active_cp_size = active_cp_size, .padded_local_tokens = padded_local_tokens};
    }
    r.expect_eof();
    return plan;
}

WorkerOutput decode_worker_output(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    WorkerOutput output;
    if (r.flag()) output.step_id = r.u64();
    output.rank = r.u32();
    const auto num_items = static_cast<std::size_t>(r.u32());
    output.items.reserve(num_items);
    for (std::size_t i = 0; i < num_items; ++i) {
        WorkerItemOutput item;
        item.request_id = r.str();
        item.confirmed_end = static_cast<std::size_t>(r.u64());
        item.output_tokens = r.i32_vec();
        item.failed = r.flag();
        output.items.push_back(std::move(item));
    }
    const auto num_done = static_cast<std::size_t>(r.u32());
    output.completed_transfers.reserve(num_done);
    for (std::size_t i = 0; i < num_done; ++i) {
        TransferResult done;
        done.transfer_id = r.u64();
        done.success = r.flag();
        output.completed_transfers.push_back(done);
    }
    r.expect_eof();
    return output;
}

LoadPeerAgentMsg decode_load_peer_agent(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    LoadPeerAgentMsg msg{r.str(), r.str()};
    r.expect_eof();
    return msg;
}

TransferBatchMsg decode_transfer_batch(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    TransferBatchMsg msg;
    msg.sub_batch_id = r.u64();
    msg.is_write = r.flag();
    msg.remote_agent = r.str();
    const auto n = static_cast<std::size_t>(r.u32());
    msg.ops.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        TransferSliceOp op;
        op.local_addr = r.u64();
        op.remote_addr = r.u64();
        op.num_bytes = r.u64();
        op.local_device_id = r.u32();
        op.remote_device_id = r.u32();
        const auto lt = r.u8();
        const auto rt = r.u8();
        if (lt > static_cast<std::uint8_t>(PoolTier::HostDRAM) || rt > static_cast<std::uint8_t>(PoolTier::HostDRAM)) {
            throw std::runtime_error("invalid PoolTier in TransferBatch wire frame");
        }
        op.local_tier = static_cast<PoolTier>(lt);
        op.remote_tier = static_cast<PoolTier>(rt);
        msg.ops.push_back(op);
    }
    r.expect_eof();
    return msg;
}

TransferBatchAckMsg decode_transfer_batch_ack(std::span<const std::uint8_t> payload) {
    Reader r(payload);
    TransferBatchAckMsg ack{r.u64(), r.flag(), r.str()};
    r.expect_eof();
    return ack;
}

}  // namespace laoyao::infer::wire
