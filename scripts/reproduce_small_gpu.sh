#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ $# -ne 0 ]]; then
    printf 'usage: %s\n' "$0" >&2
    exit 2
fi
build_dir=${BUILD_DIR:-"$root/build"}
args=(-DENABLE_CUDA=ON)
if [[ -n ${CUDACXX:-} ]]; then
    args+=("-DCMAKE_CUDA_COMPILER=$CUDACXX")
fi
"$root/scripts/build.sh" "${args[@]}"
work=${WORK_DIR:-"$build_dir/small-gpu"}
mkdir -p "$work"
"$build_dir/twozeros" convert 0 "$work/input.chk"
TWOZEROS_TEST_BATCH_BACKTRACK=1 "$build_dir/twozeros_gpu" scan "$work/input.chk" \
    --end 1000 --threads "${THREADS:-2}" --checkpoint-interval 16 --devices 1 \
    2>&1 | tee "$work/scan.log"
"$build_dir/twozeros" inspect "$work/input.chk" 21
python3 - "$work" <<'PY'
from pathlib import Path
import re
import struct
import sys
work = Path(sys.argv[1])
with (work / 'input.chk').open('rb') as stream:
    magic, exponent, limbs = struct.unpack('<8sQQ', stream.read(24))
if magic != b'A0068891' or exponent != 1344 or limbs != 45:
    raise SystemExit(f'unexpected final checkpoint: {magic!r} {exponent} {limbs}')
for n in range(exponent + 1):
    if '0' * 21 in str(1 << n):
        raise SystemExit(f'unexpected 21-zero run in the exact small reference: {n}')
log = (work / 'scan.log').read_text()
if 'FOUND exponent=' in log or 'GPU modular verification' not in log:
    raise SystemExit('small GPU run lacks a clean modular verification')
counts = [int(value) for value in re.findall(r'iterations, (\d+) backtracks', log)]
if not counts or counts[-1] == 0:
    raise SystemExit('forced backtracking was not exercised')
print(f'small_gpu_verification_passed exponent={exponent} backtracks={counts[-1]} exact_exponents={exponent + 1}')
PY
