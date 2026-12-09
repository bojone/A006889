#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
binary=${BUILD_DIR:-"$root/build"}/twozeros_direct
if [[ ! -x "$binary" ]]; then
    "$root/scripts/build.sh"
fi
output=$("$binary" certificate 113074005823 24190120868 21)
printf '%s\n' "$output"
[[ "$output" == true ]]
