#!/usr/bin/env python3
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from intervals import checkpoint
from shared16_benchmark import command, start_time
from switch_rebalance600 import atomic_document

EXPECTED = {'audit28.chk': 41082149170, 'rescan3.chk': 51619006528}
RESULT = Path('two-stream-restore-validation.json')


def inspect(name):
    before = checkpoint(Path(name))
    for attempt in range(2):
        result = subprocess.run(['./twozeros', 'inspect', name, '21'], text=True, capture_output=True)
        print(result.stdout, end='', flush=True)
        print(result.stderr, end='', flush=True)
        text = result.stdout + result.stderr
        if 'FOUND exponent=' in text:
            raise SystemExit(2)
        match = re.search(r'exponent=(\d+) limbs=(\d+)', text)
        if result.returncode or not match or tuple(map(int, match.groups())) != before:
            raise RuntimeError(f'independent inspection failed for {name}')
    if checkpoint(Path(name)) != before:
        raise RuntimeError(f'checkpoint changed during inspection: {name}')
    return before


def latest_rate(index):
    text = Path(f'shared-interval-{index}.log').read_text()
    matches = re.findall(r'iterations=(\d+) backtracks=\d+ graph_updates=\d+ '
                         r'iter/s=[0-9.]+ elapsed_s=(\d+)', text)
    if len(matches) < 2:
        raise RuntimeError(f'missing restored throughput samples: {index}')
    previous, current = (tuple(map(int, match)) for match in matches[-2:])
    elapsed = current[1] - previous[1]
    if elapsed <= 0:
        raise RuntimeError(f'invalid restored throughput timing: {index}')
    return (current[0] - previous[0]) / elapsed


def main():
    dry_run = sys.argv[1:] == ['--dry-run']
    if not dry_run and sys.argv[1:]:
        raise SystemExit('usage: watch_two_restore.py [--dry-run]')
    production_path = Path('shared600-production.json')
    production = json.loads(production_path.read_text())
    manager = production['manager_pid']
    if command(manager) != 'python3 shared_pair.py interval-audit-plan.json':
        raise RuntimeError('restored production manager identity differs')
    status = json.loads(Path('shared-interval-status.json').read_text())
    states = {state['checkpoint']: state for state in status['streams']}
    if set(states) != set(EXPECTED):
        raise RuntimeError('restored scanner set differs')
    starts = {}
    for index, (name, target) in enumerate(EXPECTED.items()):
        state = states[name]
        end = 50088376672 if name == 'audit28.chk' else 60186857504
        expected = (production['binary'] + f' scan {name} --end {end} '
                    '--threads 12 --checkpoint-interval 1200000 --devices 8')
        if state['state'] != 'running' or command(state['pid']) != expected:
            raise RuntimeError(f'restored scanner identity differs: {name}')
        starts[name] = start_time(state['pid'])
        if Path(name + '.found').exists():
            raise SystemExit(2)
        if checkpoint(Path(name))[0] > target:
            raise RuntimeError(f'restored checkpoint passed the first-save target: {name}')
    if RESULT.exists():
        raise RuntimeError('restore validation output already exists')
    if dry_run:
        print(json.dumps({'manager_pid': manager, 'targets': EXPECTED,
                          'current': {name: checkpoint(Path(name)) for name in EXPECTED},
                          'scanner_start_times': starts, 'independent_inspections_per_checkpoint': 2,
                          'would_modify_production': False}, indent=2))
        return
    verified = {}
    while len(verified) < len(EXPECTED):
        for name, target in EXPECTED.items():
            if Path(name + '.found').exists():
                raise SystemExit(2)
            state = next(state for state in json.loads(Path('shared-interval-status.json').read_text())['streams']
                         if state['checkpoint'] == name)
            if state['state'] == 'running' and start_time(state['pid']) != starts[name]:
                raise RuntimeError(f'restored scanner PID was reused: {name}')
            if name not in verified and checkpoint(Path(name))[0] >= target:
                verified[name] = inspect(name)
                print(f'first restored checkpoint verified twice: {name} {verified[name]}', flush=True)
            if name not in verified and state['state'] != 'running':
                raise RuntimeError(f'restored scanner ended before its first checkpoint: {name}')
        time.sleep(10)
    rates = {name: latest_rate(index) for index, name in enumerate(EXPECTED)}
    aggregate = sum(rates.values())
    baseline = json.loads(Path('third60-sustained-validation.json').read_text())['two_stream_total']
    if aggregate < baseline * 0.97:
        raise RuntimeError(f'restored two-stream throughput did not recover: {aggregate} < {baseline * 0.97}')
    timestamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    document = {'state': 'passed', 'manager_pid': manager, 'first_checkpoints': verified,
                'scanner_start_times': starts, 'independent_inspections_per_checkpoint': 2,
                'instantaneous_rates': rates, 'aggregate_iterations_per_second': aggregate,
                'sustained_two_stream_baseline': baseline,
                'aggregate_ratio_to_baseline': aggregate / baseline,
                'no_candidate_found': True, 'timestamp': timestamp}
    atomic_document(RESULT, document)
    production = json.loads(production_path.read_text())
    production.update(state='two_streams_verified', manager_pid=manager, max_active_streams=2,
                      post_rollback_first_checkpoints=verified,
                      latest_checkpoint_pair=verified,
                      latest_second_checkpoint=verified['rescan3.chk'],
                      latest_second_checkpoint_independently_verified=True,
                      latest_verified_primary_checkpoint={
                          'exponent': verified['audit28.chk'][0],
                          'inspected_exponent': verified['audit28.chk'][0],
                          'covered_through': verified['audit28.chk'][0],
                          'inspection_scope': 'checkpoint_only',
                          'limbs': verified['audit28.chk'][1], 'timestamp': timestamp},
                      latest_checkpoint_verified_at=timestamp,
                      post_rollback_validation=str(RESULT))
    atomic_document(production_path, production)
    print(json.dumps(document, indent=2), flush=True)


if __name__ == '__main__':
    main()
