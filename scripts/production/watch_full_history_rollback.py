#!/usr/bin/env python3
import json
from pathlib import Path
import sys
import time

from plan_updates import locked_plan
from shared16_benchmark import command
from switch_rebalance600 import atomic_document

PRODUCTION = Path('shared600-production.json')
PRIMARY = Path('verified-status.json')
SECOND = Path('rescan3-verified-status.json')
RESULT = Path('full-history-rollback.json')
EXPECTED = '10e46c7d909d23c154f2aa2d18c2bc2c98924c347809b377712d4d4137e949a5'
MANAGER = 'python3 shared_work_conserving.py interval-audit-plan.json'


def read_json(path, missing_ok=False):
    for attempt in range(12):
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            if missing_ok:
                return {}
            if attempt == 11:
                raise
        except (OSError, json.JSONDecodeError):
            if attempt == 11:
                raise
        time.sleep(min(0.05 * (attempt + 1), 0.25))


def main():
    if sys.argv[1:] not in ([], ['--dry-run']):
        raise SystemExit('usage: watch_full_history_rollback.py [--dry-run]')
    while True:
        production = read_json(PRODUCTION)
        if production.get('full_history_first_checkpoints_verified'):
            raise RuntimeError('full-history first checkpoints were already verified')
        if production.get('binary_sha256') != EXPECTED or production.get('current_history') or \
                not production.get('full_history'):
            raise RuntimeError('full-history production identity differs')
        try:
            manager = command(production['manager_pid'])
        except FileNotFoundError:
            manager = ''
        if manager != MANAGER:
            raise RuntimeError('full-history manager is not running')
        targets = production['first_checkpoint_targets']
        primary = read_json(PRIMARY, missing_ok=True)
        second = read_json(SECOND, missing_ok=True)
        primary_ready = primary.get('verified') and primary.get('checkpoint') == 'audit28.chk' and \
            primary.get('exponent', 0) >= targets['audit28.chk'] and \
            primary.get('inspection_scope') == 'checkpoint_only' and \
            primary.get('covered_through') == primary.get('exponent') and \
            primary.get('boundary_audit', {}).get('binary_sha256') == EXPECTED
        second_ready = second.get('verified') and second.get('checkpoint') == 'rescan3.chk' and \
            second.get('no_candidate_found') and second.get('independent_inspections_per_checkpoint') == 2 and \
            second.get('exponent', 0) >= targets['rescan3.chk'] and \
            second.get('inspection_scope') == 'checkpoint_only' and \
            second.get('covered_through') == second.get('exponent') and \
            second.get('binary_sha256') == EXPECTED
        if '--dry-run' in sys.argv:
            print(json.dumps({'targets': targets, 'primary_exponent': primary.get('exponent'),
                              'second_exponent': second.get('exponent'),
                              'primary_ready': bool(primary_ready), 'second_ready': bool(second_ready),
                              'manager_alive': bool(manager),
                              'would_modify_production': False}, indent=2), flush=True)
            return
        if Path('audit28.chk.found').exists() or Path('rescan3.chk.found').exists():
            raise SystemExit(2)
        if primary_ready and second_ready:
            pair = {'audit28.chk': [primary['exponent'], primary['limbs']],
                    'rescan3.chk': [second['exponent'], second['limbs']]}
            timestamp = max(primary['timestamp'], second['timestamp'])
            with locked_plan(PRODUCTION):
                current = read_json(PRODUCTION)
                if current.get('binary_sha256') != EXPECTED or current.get('current_history'):
                    raise RuntimeError('production changed before full-history confirmation')
                current.update(state='two_streams_verified', full_history_first_checkpoints_verified=True,
                               full_history_verified_pair=pair, full_history_verified_at=timestamp)
                atomic_document(PRODUCTION, current)
            result = read_json(RESULT)
            result.update(state='verified', first_checkpoint_pending=False,
                          verified_pair=pair, verified_at=timestamp)
            atomic_document(RESULT, result)
            print(json.dumps(result, indent=2), flush=True)
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
