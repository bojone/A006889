#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# -ne 2 ]]; then
    printf 'usage: %s CHECKPOINT END\n' "$0" >&2
    exit 2
fi
build_dir=${BUILD_DIR:-"$root/build"}
if [[ ! -x "$build_dir/twozeros_gpu" ]]; then
    args=(-DENABLE_CUDA=ON)
    if [[ -n ${CUDACXX:-} ]]; then
        args+=("-DCMAKE_CUDA_COMPILER=$CUDACXX")
    fi
    "$root/scripts/build.sh" "${args[@]}"
fi
args=(scan "$1" --end "$2" --threads "${THREADS:-12}" --checkpoint-interval "${CHECKPOINT_INTERVAL:-1200000}" --devices "${DEVICES:-8}")
if [[ -n ${SECONDS:-} ]]; then
    args+=(--seconds "$SECONDS")
fi
exec "$build_dir/twozeros_gpu" "${args[@]}"
