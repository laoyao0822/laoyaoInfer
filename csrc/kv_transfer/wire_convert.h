#pragma once

#include "kv_transfer/transfer_types.h"
#include "kv_transfer_service.pb.h"

namespace laoyao::infer::detail {

transfer::v1::PeerTransportInfoProto to_proto(const PeerTransportInfo& info);
PeerTransportInfo from_proto(const transfer::v1::PeerTransportInfoProto& proto);

transfer::v1::SourceDescriptorProto to_proto(const SourceDescriptor& desc);
SourceDescriptor from_proto(const transfer::v1::SourceDescriptorProto& proto);

transfer::v1::RemoteCopyOpProto to_proto(const RemoteCopyOp& op);
RemoteCopyOp from_proto(const transfer::v1::RemoteCopyOpProto& proto);

}  // namespace laoyao::infer::detail
