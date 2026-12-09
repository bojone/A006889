#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
import time

from audit_pause import audit_in_progress
from intervals import checkpoint
from shared16_benchmark import command
from switch_rebalance600 import atomic_document
from watch_full_history_rollback import read_json
from watch_two_restore import inspect

STATUS = Path('shared-interval-status.json')
PRODUCTION = Path('shared600-production.json')
RECORD = Path('future-checkpoints-verified-status.json')
MANAGER = 'python3 shared_work_conserving.py interval-audit-plan.json'
LEGACY_SECOND = ('rescan3.chk', 60186857504)


def tracked_states(document, production):
    if document.get('candidate'):
        raise SystemExit(2)
    if production.get('manager_pid') is None or command(production['manager_pid']) != MANAGER:
        raise RuntimeError('production manager identity differs')
    states = document.get('streams', [])
    active = [state for state in states if state.get('state') != 'completed']
    primary = min(active, key=lambda state: (state['order'], state['saved_exponent'])) if active else None
    tracked = []
    for state in states:
        name = state['checkpoint']
        if Path(name + '.found').exists():
            raise SystemExit(2)
        if state.get('state') not in ('running', 'completed') or state is primary or \
                (name, state['end']) == LEGACY_SECOND:
            continue
        if state['state'] == 'running':
            expected = (production['binary'] + f' scan {name} --end {state["end"]} '
                        f'--threads {production.get("threads", 12)} '
                        f'--checkpoint-interval {production.get("checkpoint_interval", 1200000)} '
                        f'--devices {len(state["devices"])}')
            if command(state['pid']) != expected:
                raise RuntimeError(f'future scanner identity differs: {name}')
        tracked.append(state)
    return tracked


def saved_records():
    if not RECORD.exists():
        return {}
    document = read_json(RECORD)
    if not isinstance(document.get('records'), dict):
        raise RuntimeError('invalid future-checkpoint verification record')
    return document['records']


def poll(dry_run=False):
    if audit_in_progress():
        return []
    production = read_json(PRODUCTION)
    states = tracked_states(read_json(STATUS), production)
    records = saved_records()
    current = []
    changed = False
    latest_timestamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    for state in states:
        name = state['checkpoint']
        key = f"{name}:{state['end']}:{state['coverage_start']}"
        exponent, limbs = checkpoint(Path(name))
        previous = records.get(key)
        current.append({'key': key, 'checkpoint': name, 'exponent': exponent, 'limbs': limbs,
                        'previous_verified_exponent': previous and previous.get('exponent')})
        if dry_run or previous and previous.get('exponent') == exponent and \
                previous.get('limbs') == limbs and \
                previous.get('binary_sha256') == production['binary_sha256']:
            continue
        if previous and exponent < previous['exponent']:
            raise RuntimeError(f'future checkpoint moved backwards within one interval: {name}')
        verified = inspect(name)
        if verified != (exponent, limbs) or checkpoint(Path(name)) != verified:
            raise RuntimeError(f'future checkpoint changed during inspection: {name}')
        records[key] = {
            'checkpoint': name, 'interval_end': state['end'],
            'coverage_start': state['coverage_start'], 'exponent': exponent,
            'inspected_exponent': exponent, 'covered_through': exponent,
            'inspection_scope': 'checkpoint_only', 'limbs': limbs,
            'verified': True, 'independent_inspections_per_checkpoint': 2,
            'no_candidate_found': True, 'binary_sha256': production['binary_sha256'],
            'scanner_pid': state['pid'], 'timestamp': latest_timestamp,
        }
        print(json.dumps(records[key], indent=2), flush=True)
        changed = True
    if changed and not dry_run:
        atomic_document(RECORD, {'state': 'watching', 'watcher_pid': os.getpid(),
                                 'timestamp': latest_timestamp, 'records': records})
    return current


def main():
    if sys.argv[1:] not in ([], ['--dry-run'], ['--once']):
        raise SystemExit('usage: watch_future_checkpoints.py [--dry-run | --once]')
    dry_run = '--dry-run' in sys.argv
    current = poll(dry_run)
    if dry_run or '--once' in sys.argv:
        print(json.dumps({'state': 'ready' if dry_run else 'polled', 'tracked': current,
                          'would_only_record_checkpoint_inspections': True,
                          'would_modify_gpu_streams': False}, indent=2), flush=True)
        return
    unavailable_since = None
    while True:
        try:
            poll()
            unavailable_since = None
        except (FileNotFoundError, RuntimeError) as error:
            if isinstance(error, RuntimeError) and 'identity differs' not in str(error):
                raise
            if unavailable_since is None:
                unavailable_since = time.monotonic()
            elif time.monotonic() - unavailable_since >= 3600:
                raise
        time.sleep(15)


if __name__ == '__main__':
    main()
