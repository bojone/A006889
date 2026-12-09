#!/usr/bin/env python3
import json
from pathlib import Path
import subprocess

from intervals import checkpoint

ROOT = Path(__file__).resolve().parent


def audit_in_progress():
    if (ROOT / 'warpcarry-audit.chk.found').exists():
        raise SystemExit(2)
    state_path = ROOT / 'warpcarry-audit-state.json'
    stop_path = ROOT / 'warpcarryAudit-production-stop.json'
    result_path = ROOT / 'warpcarryAudit-validation.json'
    if not state_path.exists() or not stop_path.exists() or result_path.exists():
        return False
    state = json.loads(state_path.read_text())
    stopped = json.loads(stop_path.read_text())
    if state.get('state') != 'scanning' or \
            stopped.get('state') != 'stopped_for_warpcarryAudit_validation':
        return False
    process = subprocess.run(['pgrep', '-f', '^python3 -u -B warpcarry_audit.py --apply$'],
                             text=True, capture_output=True)
    if process.returncode != 0 or len(process.stdout.split()) != 1:
        return False
    for name, saved in stopped['checkpoints'].items():
        if checkpoint(ROOT / name) != (saved['exponent'], saved['limbs']):
            raise RuntimeError(f'production checkpoint changed during audit: {name}')
    return True
