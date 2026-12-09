#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build_dir=${BUILD_DIR:-"$root/build"}
cmake -S "$root" -B "$build_dir" "$@"
cmake --build "$build_dir" --parallel "${BUILD_JOBS:-4}"
