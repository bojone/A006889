#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from intervals import checkpoint
from shared16_benchmark import EXPECTED, command, start_time

MANAGER_PID = 470355
CHILD_PID = 470356
BINARY = Path('twozeros_single16_rebalance600_compact')
EXPECTED_HASH = 'abc6096bb045b0eca64b9d3ba31f44fad512402b44b10d796aa5fa585d84e3c4'
PLAN = Path('interval-audit-plan.json')
BOUNDARY = Path('boundary-audit-status.json')
PLAN_BACKUP = Path('interval-audit-plan-pre-rebalance600.json')
BOUNDARY_BACKUP = Path('boundary-audit-status-pre-rebalance600.json')


def validate_evidence():
    evidence = []
    for name in ('compact-rebalance-validation.json', 'compact-crossing-validation.json'):
        document = json.loads(Path(name).read_text())
        if not document.get('byte_identical') or document.get('independent_inspections_per_checkpoint') != 2:
            raise RuntimeError(f'incomplete compact rebalance evidence: {name}')
        if document.get('candidate_binary_sha256') != EXPECTED_HASH:
            raise RuntimeError(f'candidate hash differs: {name}')
        evidence.append(document)
    crossing = evidence[-1]
    if len(crossing.get('results', [])) != 2 or \
            any(result.get('iterations') != 640000 for result in crossing['results']):
        raise RuntimeError('the compact candidate has not crossed 600000 iterations')
    if hashlib.sha256(BINARY.read_bytes()).hexdigest() != EXPECTED_HASH or not os.access(BINARY, os.X_OK):
        raise RuntimeError('compact production binary differs from the validated binary')
    if Path('audit28.chk.found').exists():
        raise SystemExit('candidate requires certificate verification before changing binaries')
    if command(MANAGER_PID) != 'python3 intervals_future.py interval-audit-plan.json' or command(CHILD_PID) != EXPECTED:
        raise RuntimeError('production process identity differs')
    return evidence


def atomic_document(path, document):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(document, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    apply = sys.argv[1:] == ['--apply']
    if not apply and sys.argv[1:] != ['--dry-run']:
        raise SystemExit('usage: switch_rebalance600.py --dry-run | --apply')
    evidence = validate_evidence()
    production_checkpoint = checkpoint(Path('audit28.chk'))
    if not apply:
        print(json.dumps({'ready': True, 'checkpoint': production_checkpoint,
                          'binary': str(BINARY.resolve()), 'sha256': EXPECTED_HASH,
                          'would_stop_manager': MANAGER_PID, 'would_preserve_single_stream': True,
                          'evidence_files': ['compact-rebalance-validation.json',
                                             'compact-crossing-validation.json']}, indent=2))
        return
    for path, source in ((PLAN_BACKUP, PLAN), (BOUNDARY_BACKUP, BOUNDARY)):
        with path.open('x') as output:
            output.write(source.read_text())
    child_start = start_time(CHILD_PID)
    os.kill(MANAGER_PID, signal.SIGTERM)
    deadline = time.monotonic() + 180
    while Path(f'/proc/{MANAGER_PID}').exists():
        if Path('audit28.chk.found').exists():
            raise SystemExit('candidate reported during the controlled stop')
        if time.monotonic() > deadline:
            raise RuntimeError('original manager did not stop; do not start a duplicate')
        time.sleep(1)
    if Path(f'/proc/{CHILD_PID}').exists():
        if start_time(CHILD_PID) == child_start:
            raise RuntimeError('original scanner did not stop cleanly')
        raise RuntimeError('original scanner PID was reused')
    saved = checkpoint(Path('audit28.chk'))
    if saved[0] < production_checkpoint[0]:
        raise RuntimeError('production checkpoint moved backwards')
    candidate_found = False
    try:
        for attempt in range(2):
            result = subprocess.run(['./twozeros', 'inspect', 'audit28.chk', '21'],
                                    text=True, capture_output=True)
            print(result.stdout, end='', flush=True)
            print(result.stderr, end='', flush=True)
            if 'FOUND exponent=' in result.stdout + result.stderr:
                candidate_found = True
                raise RuntimeError('candidate requires certificate verification')
            if result.returncode:
                raise RuntimeError('handoff checkpoint inspection failed')
        plan = json.loads(PLAN.read_text())
        plan['binary'] = str(BINARY.resolve())
        subprocess.run(['python3', 'intervals_future.py', str(PLAN), '--dry-run'],
                       check=True, capture_output=True)
        atomic_document(PLAN, plan)
        boundary = json.loads(BOUNDARY.read_text())
        boundary.update(binary=str(BINARY.resolve()), rebalance_interval=600000,
                        capacity_policy='two_new_limbs_per_iteration_with_margin',
                        binary_sha256=EXPECTED_HASH,
                        validation=['compact-rebalance-validation.json',
                                    'compact-crossing-validation.json'])
        atomic_document(BOUNDARY, boundary)
        record = {'state': 'starting', 'previous_manager_pid': MANAGER_PID,
                  'previous_checkpoint': saved, 'binary': str(BINARY.resolve()),
                  'binary_sha256': EXPECTED_HASH, 'rebalance_interval': 600000,
                  'controlled_stop': True,
                  'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        atomic_document(Path('rebalance600-production.json'), record)
        print(f'starting compact rebalance production from exponent {saved[0]}', flush=True)
        os.execvp('python3', ['python3', 'intervals_future.py', str(PLAN)])
    except BaseException:
        atomic_document(PLAN, json.loads(PLAN_BACKUP.read_text()))
        atomic_document(BOUNDARY, json.loads(BOUNDARY_BACKUP.read_text()))
        if candidate_found or Path('audit28.chk.found').exists():
            print('candidate requires verification; production remains stopped', flush=True)
            raise
        print('switch failed; restored the original plan and binary', flush=True)
        os.execvp('python3', ['python3', 'intervals_future.py', str(PLAN)])


if __name__ == '__main__':
    main()
