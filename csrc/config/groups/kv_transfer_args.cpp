#include "config/groups/kv_transfer_args.h"
#include "config/options.h"

namespace laoyao::infer {

void register_kv_transfer_args(Options& options, KVTransferArgs& args) {
    options.add_arg("kv_transfer", "kv_transfer_backend", args.backend);
    options.add_arg("kv_transfer", "kv_transfer_direction", args.direction);
    options.add_arg("kv_transfer", "kv_transfer_export_ttl_ms", args.export_ttl_ms);
    options.add_arg("kv_transfer", "kv_transfer_rpc_timeout_ms", args.rpc_timeout_ms);
    options.add_arg("kv_transfer", "kv_transfer_advertise_address", args.advertise_address);
    options.add_arg("kv_transfer", "kv_transfer_instance_id", args.instance_id);
}

}  // namespace laoyao::infer
