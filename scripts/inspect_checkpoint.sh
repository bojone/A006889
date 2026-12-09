#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'usage: %s CHECKPOINT [TARGET]\n' "$0" >&2
    exit 2
fi
binary=${BUILD_DIR:-"$root/build"}/twozeros
if [[ ! -x "$binary" ]]; then
    "$root/scripts/build.sh"
fi
exec "$binary" inspect "$1" "${2:-21}"
