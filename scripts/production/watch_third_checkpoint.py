#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path
import sys
import time

from batch24_candidate_probe import command
from intervals import checkpoint
from switch_stride_current import inspect

MANAGER = 'python3 shared_work_conserving.py interval-audit-plan.json'


def poll(last, dry_run=False):
    production = json.loads(Path('shared600-production.json').read_text())
    proof = json.loads(Path('verified-status.json').read_text())
    if command(production['manager_pid']) != MANAGER or production.get('first_checkpoint_pending'):
        raise RuntimeError('production is not in a stable running state')
    if not proof.get('verified') or proof.get('independent_inspections_per_checkpoint') != 2:
        raise RuntimeError('checkpoint double inspection is incomplete')
    if proof.get('inspection_scope') != 'checkpoint_only' or proof.get('covered_through') != proof.get('exponent'):
        raise RuntimeError('checkpoint inspection scope differs')
    if proof.get('boundary_audit', {}).get('binary_sha256') != production['binary_sha256']:
        raise RuntimeError('production and verification binary identities differ')
    name = proof['checkpoint']
    if Path(name + '.found').exists():
        raise SystemExit(2)
    actual = checkpoint(Path(name))
    if actual != (proof['exponent'], proof['limbs']):
        raise RuntimeError('verified record is not aligned with its checkpoint')
    key = (name, *actual)
    if dry_run:
        return key, False
    if key == last:
        return key, False
    if hashlib.sha256(Path(production['binary']).read_bytes()).hexdigest() != production['binary_sha256']:
        raise RuntimeError('production binary contents changed')
    viewed = inspect(name)
    if viewed != actual or checkpoint(Path(name)) != actual:
        raise RuntimeError('checkpoint changed during the third inspection')
    if Path(name + '.found').exists():
        raise SystemExit(2)
    print(json.dumps({'state': 'checkpoint_independently_reconfirmed', 'checkpoint': name,
                      'exponent': actual[0], 'limbs': actual[1],
                      'previous_independent_inspections': 2,
                      'additional_independent_inspection': True,
                      'no_candidate_found': True,
                      'binary_sha256': production['binary_sha256'],
                      'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}), flush=True)
    return key, True


def main():
    if sys.argv[1:] not in ([], ['--dry-run']):
        raise SystemExit('usage: watch_third_checkpoint.py [--dry-run]')
    if '--dry-run' in sys.argv:
        key, _ = poll(None, True)
        print(json.dumps({'state': 'ready', 'checkpoint': key[0], 'exponent': key[1],
                          'limbs': key[2], 'would_only_inspect_new_verified_checkpoints': True,
                          'would_modify_gpu_streams': False}, indent=2), flush=True)
        return
    last = None
    unavailable_since = None
    while True:
        try:
            key, changed = poll(last)
            if changed:
                last = key
            unavailable_since = None
        except (OSError, RuntimeError) as error:
            now = time.monotonic()
            if unavailable_since is None:
                unavailable_since = now
                print(f'waiting for a stable verified checkpoint: {error}', flush=True)
            elif now - unavailable_since >= 3600:
                raise
        time.sleep(5)


if __name__ == '__main__':
    main()
