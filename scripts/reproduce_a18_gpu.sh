#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# -ne 1 ]]; then
    printf 'usage: %s A18_CHECKPOINT\n' "$0" >&2
    exit 2
fi
build_dir=${BUILD_DIR:-"$root/build"}
if [[ ! -x "$build_dir/twozeros_a18" ]]; then
    args=(-DENABLE_CUDA=ON)
    if [[ -n ${CUDACXX:-} ]]; then
        args+=("-DCMAKE_CUDA_COMPILER=$CUDACXX")
    fi
    "$root/scripts/build.sh" "${args[@]}"
fi
exec "$build_dir/twozeros_a18" scan "$1" --end 4627233992 --threads "${THREADS:-4}" --checkpoint-interval 100000 --devices "${DEVICES:-2}"
