#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
verify_args=()
if [[ ${1:-} == --with-a18 ]]; then
    verify_args=(--with-a18)
    shift
fi
"$root/scripts/build.sh" "$@"
python3 "$root/scripts/verify_build.py" "${verify_args[@]}"
