#include "kv_transfer/wire_convert.h"

#include <stdexcept>

namespace laoyao::infer::detail {
namespace {

namespace wire = transfer::v1;

wire::TransferDirectionProto to_wire_dir(TransferDirection d) {
    return d == TransferDirection::RdmaWrite ? wire::TRANSFER_DIRECTION_RDMA_WRITE
                                             : wire::TRANSFER_DIRECTION_RDMA_READ;
}

TransferDirection from_wire_dir(wire::TransferDirectionProto d) {
    return d == wire::TRANSFER_DIRECTION_RDMA_WRITE ? TransferDirection::RdmaWrite
                                                    : TransferDirection::RdmaRead;
}

wire::CacheGroupKindProto to_wire_kind(CacheGroupKind k) {
    switch (k) {
    case CacheGroupKind::Full:        return wire::CACHE_GROUP_FULL;
    case CacheGroupKind::Swa:         return wire::CACHE_GROUP_SWA;
    case CacheGroupKind::LinearState: return wire::CACHE_GROUP_LINEAR_STATE;
    }
    throw std::invalid_argument("unhandled CacheGroupKind");
}

CacheGroupKind from_wire_kind(wire::CacheGroupKindProto k) {
    switch (k) {
    case wire::CACHE_GROUP_FULL:         return CacheGroupKind::Full;
    case wire::CACHE_GROUP_SWA:          return CacheGroupKind::Swa;
    case wire::CACHE_GROUP_LINEAR_STATE: return CacheGroupKind::LinearState;
    default:                             throw std::invalid_argument("unknown CacheGroupKindProto");
    }
}

wire::PoolTierProto to_wire_tier(PoolTier t) {
    return t == PoolTier::HostDRAM ? wire::POOL_TIER_HOST_DRAM : wire::POOL_TIER_DEVICE_HBM;
}

PoolTier from_wire_tier(wire::PoolTierProto t) {
    return t == wire::POOL_TIER_HOST_DRAM ? PoolTier::HostDRAM : PoolTier::DeviceHBM;
}

void encode_slot(const ExportSlot& src, wire::ExportSlotProto* dst) {
    dst->set_group_id(src.group_id);
    dst->set_logical_idx(src.logical_idx);
    dst->set_end_tokens(src.end_tokens);
    for (const auto& page : src.pages) {
        auto* p = dst->add_pages();
        p->set_pool_id(page.pool_id);
        p->set_page_id(page.page_id);
    }
}

ExportSlot decode_slot(const wire::ExportSlotProto& src) {
    ExportSlot dst;
    dst.group_id = static_cast<std::size_t>(src.group_id());
    dst.logical_idx = static_cast<std::size_t>(src.logical_idx());
    dst.end_tokens = static_cast<std::size_t>(src.end_tokens());
    dst.pages.reserve(static_cast<std::size_t>(src.pages_size()));
    for (const auto& p : src.pages()) {
        dst.pages.push_back(PhysicalPage{static_cast<PoolId>(p.pool_id()), static_cast<PageId>(p.page_id())});
    }
    return dst;
}

}  // namespace

wire::PeerTransportInfoProto to_proto(const PeerTransportInfo& info) {
    wire::PeerTransportInfoProto out;
    out.set_instance_id(info.instance_id);
    out.set_cache_namespace(info.cache_namespace);
    out.set_page_size(info.page_size);
    out.set_dp_size(info.dp_size);
    out.set_tp_size(info.tp_size);
    out.set_pp_size(info.pp_size);
    out.set_cp_size(info.cp_size);
    out.set_preferred_direction(to_wire_dir(info.preferred_direction));
    for (const auto& g : info.groups) {
        auto* pg = out.add_groups();
        pg->set_kind(to_wire_kind(g.kind));
        pg->set_window_tokens(g.window_tokens);
        pg->set_checkpoint_interval(g.checkpoint_interval);
    }
    for (const auto& r : info.pools) {
        auto* pr = out.add_pools();
        pr->set_rank(r.rank);
        pr->set_dp_rank(r.dp_rank);
        pr->set_pp_rank(r.pp_rank);
        pr->set_cp_rank(r.cp_rank);
        pr->set_tp_rank(r.tp_rank);
        pr->set_global_pool_id(r.global_pool_id);
        pr->set_local_pool_id(r.local_pool_id);
        pr->set_tier(to_wire_tier(r.tier));
        pr->set_tp_shared(r.tp_shared);
        pr->set_bytes_per_block(r.bytes_per_block);
        pr->set_num_blocks(r.num_blocks);
        pr->set_base_addr(r.base_addr);
        pr->set_rkey(r.rkey);
        pr->set_transport_endpoint(r.transport_endpoint);
        pr->set_num_layers(r.num_layers);
        pr->set_page_bytes_per_layer(r.page_bytes_per_layer);
        pr->set_page_offset(r.page_offset);
        pr->set_layer_stride_bytes(r.layer_stride_bytes);
        pr->set_device_id(r.device_id);
        pr->set_shard_rank(r.shard_rank);
        pr->set_shard_size(r.shard_size);
    }
    for (const auto& a : info.agent_metadatas) {
        auto* pa = out.add_agent_metadatas();
        pa->set_agent_name(a.agent_name);
        pa->set_metadata(a.metadata);
    }
    return out;
}

PeerTransportInfo from_proto(const wire::PeerTransportInfoProto& proto) {
    PeerTransportInfo info;
    info.instance_id = proto.instance_id();
    info.cache_namespace = proto.cache_namespace();
    info.page_size = static_cast<std::size_t>(proto.page_size());
    info.dp_size = static_cast<std::size_t>(proto.dp_size());
    info.tp_size = static_cast<std::size_t>(proto.tp_size());
    info.pp_size = static_cast<std::size_t>(proto.pp_size());
    info.cp_size = static_cast<std::size_t>(proto.cp_size());
    info.preferred_direction = from_wire_dir(proto.preferred_direction());
    info.groups.reserve(static_cast<std::size_t>(proto.groups_size()));
    for (const auto& pg : proto.groups()) {
        info.groups.push_back(CacheGroupSpec{
            .kind = from_wire_kind(pg.kind()),
            .window_tokens = static_cast<std::size_t>(pg.window_tokens()),
            .checkpoint_interval = static_cast<std::size_t>(pg.checkpoint_interval()),
        });
    }
    info.pools.reserve(static_cast<std::size_t>(proto.pools_size()));
    for (const auto& pr : proto.pools()) {
        info.pools.push_back(PoolRegionInfo{
            .rank = static_cast<std::size_t>(pr.rank()),
            .dp_rank = static_cast<std::size_t>(pr.dp_rank()),
            .pp_rank = static_cast<std::size_t>(pr.pp_rank()),
            .cp_rank = static_cast<std::size_t>(pr.cp_rank()),
            .tp_rank = static_cast<std::size_t>(pr.tp_rank()),
            .shard_rank = static_cast<std::size_t>(pr.shard_rank()),
            .shard_size = static_cast<std::size_t>(pr.shard_size()),
            .global_pool_id = static_cast<PoolId>(pr.global_pool_id()),
            .local_pool_id = static_cast<PoolId>(pr.local_pool_id()),
            .tier = from_wire_tier(pr.tier()),
            .tp_shared = pr.tp_shared(),
            .bytes_per_block = static_cast<std::size_t>(pr.bytes_per_block()),
            .num_blocks = static_cast<std::size_t>(pr.num_blocks()),
            .num_layers = static_cast<std::size_t>(pr.num_layers()),
            .page_bytes_per_layer = static_cast<std::size_t>(pr.page_bytes_per_layer()),
            .page_offset = static_cast<std::size_t>(pr.page_offset()),
            .layer_stride_bytes = static_cast<std::size_t>(pr.layer_stride_bytes()),
            .device_id = pr.device_id(),
            .base_addr = pr.base_addr(),
            .rkey = pr.rkey(),
            .transport_endpoint = pr.transport_endpoint(),
        });
    }
    info.agent_metadatas.reserve(static_cast<std::size_t>(proto.agent_metadatas_size()));
    for (const auto& pa : proto.agent_metadatas()) {
        info.agent_metadatas.push_back({pa.agent_name(), pa.metadata()});
    }
    return info;
}

wire::SourceDescriptorProto to_proto(const SourceDescriptor& desc) {
    wire::SourceDescriptorProto out;
    out.set_lease_id(desc.lease_id);
    out.set_valid_tokens(desc.valid_tokens);
    for (const auto& s : desc.full_slots) encode_slot(s, out.add_full_slots());
    for (const auto& s : desc.tail_slots) encode_slot(s, out.add_tail_slots());
    out.mutable_handoff_tokens()->Add(desc.handoff_tokens.begin(), desc.handoff_tokens.end());
    return out;
}

SourceDescriptor from_proto(const wire::SourceDescriptorProto& proto) {
    SourceDescriptor desc;
    desc.lease_id = proto.lease_id();
    desc.valid_tokens = static_cast<std::size_t>(proto.valid_tokens());
    desc.full_slots.reserve(static_cast<std::size_t>(proto.full_slots_size()));
    for (const auto& s : proto.full_slots()) desc.full_slots.push_back(decode_slot(s));
    desc.tail_slots.reserve(static_cast<std::size_t>(proto.tail_slots_size()));
    for (const auto& s : proto.tail_slots()) desc.tail_slots.push_back(decode_slot(s));
    desc.handoff_tokens.assign(proto.handoff_tokens().begin(), proto.handoff_tokens().end());
    return desc;
}

wire::RemoteCopyOpProto to_proto(const RemoteCopyOp& op) {
    wire::RemoteCopyOpProto out;
    out.set_direction(to_wire_dir(op.direction));
    out.set_src_endpoint(op.src_endpoint);
    out.set_src_rank(op.src_rank);
    out.set_src_local_pool_id(op.src_local_pool_id);
    out.set_src_base_addr(op.src_base_addr);
    out.set_src_rkey(op.src_rkey);
    out.set_src_offset(op.src_offset);
    out.set_dst_endpoint(op.dst_endpoint);
    out.set_dst_rank(op.dst_rank);
    out.set_dst_local_pool_id(op.dst_local_pool_id);
    out.set_dst_base_addr(op.dst_base_addr);
    out.set_dst_rkey(op.dst_rkey);
    out.set_dst_offset(op.dst_offset);
    out.set_num_bytes(op.num_bytes);
    out.set_src_tier(to_wire_tier(op.src_tier));
    out.set_src_device_id(op.src_device_id);
    out.set_dst_tier(to_wire_tier(op.dst_tier));
    out.set_dst_device_id(op.dst_device_id);
    return out;
}

RemoteCopyOp from_proto(const wire::RemoteCopyOpProto& proto) {
    return RemoteCopyOp{
        .direction = from_wire_dir(proto.direction()),
        .src_endpoint = proto.src_endpoint(),
        .src_rank = static_cast<std::size_t>(proto.src_rank()),
        .src_local_pool_id = static_cast<PoolId>(proto.src_local_pool_id()),
        .src_tier = from_wire_tier(proto.src_tier()),
        .src_device_id = proto.src_device_id(),
        .src_base_addr = proto.src_base_addr(),
        .src_rkey = proto.src_rkey(),
        .src_offset = static_cast<std::size_t>(proto.src_offset()),
        .dst_endpoint = proto.dst_endpoint(),
        .dst_rank = static_cast<std::size_t>(proto.dst_rank()),
        .dst_local_pool_id = static_cast<PoolId>(proto.dst_local_pool_id()),
        .dst_tier = from_wire_tier(proto.dst_tier()),
        .dst_device_id = proto.dst_device_id(),
        .dst_base_addr = proto.dst_base_addr(),
        .dst_rkey = proto.dst_rkey(),
        .dst_offset = static_cast<std::size_t>(proto.dst_offset()),
        .num_bytes = static_cast<std::size_t>(proto.num_bytes()),
    };
}

}  // namespace laoyao::infer::detail
