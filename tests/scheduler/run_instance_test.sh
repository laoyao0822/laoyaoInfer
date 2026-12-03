#!/bin/sh
set -eu

socket_dir=$(mktemp -d /tmp/laoyao-infer-XXXXXX)
address="unix:$socket_dir/request.sock"
"$1" --listen "$address" &
instance_pid=$!
cleanup() {
    kill "$instance_pid" 2>/dev/null || true
    wait "$instance_pid" 2>/dev/null || true
    rm -f "$socket_dir/request.sock"
    rmdir "$socket_dir"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
"$2" "$address"
