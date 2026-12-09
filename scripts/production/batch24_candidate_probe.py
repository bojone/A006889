#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from intervals import checkpoint
from shared16_benchmark import command as process_command


def command(pid):
    try:
        return process_command(pid)
    except FileNotFoundError:
        return ''


SOURCE = 'shared-soak-a.chk'
SOURCE_EXPONENT = 39006181906
ITERATIONS = 320016
END = SOURCE_EXPONENT + ITERATIONS * 42
REFERENCE_BINARY = 'twozeros_odd_graphfilter42'
CANDIDATE_BINARY = 'twozeros_odd_batch24_graphfilter42'
REFERENCE = 'batch24-reference.chk'
CANDIDATE = 'batch24-candidate.chk'
REFERENCE_LOG = 'batch24-reference.log'
CANDIDATE_LOG = 'batch24-candidate.log'
RESULT = Path('batch24-candidate-validation.json')
PROBE_NAME = '24-step'
USAGE = 'batch24_candidate_probe.py'
PROBE_CHECKPOINT_INTERVAL = 0
MANAGER_COMMAND = 'python3 shared_work_conserving.py interval-audit-plan.json'
PROBE_ORDER = ('reference', 'candidate')
active_process = None
candidate_found = False


def inspect(path):
    for attempt in range(2):
        result = subprocess.run(['./twozeros', 'inspect', path, '21'], text=True, capture_output=True)
        print(result.stdout, end='', flush=True)
        print(result.stderr, end='', flush=True)
        text = result.stdout + result.stderr
        if result.returncode or 'FOUND exponent=' in text or f'exponent={END} ' not in text:
            raise RuntimeError(f'independent inspection failed: {path}')


def validate():
    production = json.loads(Path('shared600-production.json').read_text())
    status = json.loads(Path('shared-interval-status.json').read_text())
    manager = production['manager_pid']
    if command(manager) != MANAGER_COMMAND or status.get('phase') != 'running' or \
            production.get('scheduler') not in ('work_conserving', 'work_conserving_active_gap_filling'):
        raise RuntimeError('work-conserving manager identity differs')
    children = {state['checkpoint']: state['pid'] for state in status['streams'] if state['state'] == 'running'}
    if set(children) != {'audit28.chk', 'rescan3.chk'}:
        raise RuntimeError('expected two running production streams')
    for name, pid in children.items():
        state = next(state for state in status['streams'] if state['checkpoint'] == name)
        expected = (f'{Path(REFERENCE_BINARY).resolve()} scan {name} --end {state["end"]} '
                    f'--threads 12 --checkpoint-interval 1200000 --devices {len(state.get("devices", range(8)))}')
        if command(pid) != expected:
            raise RuntimeError(f'shared scanner identity differs: {name}')
    if checkpoint(Path(SOURCE))[0] != SOURCE_EXPONENT or END != SOURCE_EXPONENT + ITERATIONS * 42:
        raise RuntimeError('paired source or endpoint differs')
    reference_hash = hashlib.sha256(Path(REFERENCE_BINARY).read_bytes()).hexdigest()
    if reference_hash != production['binary_sha256'] or production['binary'] != str(Path(REFERENCE_BINARY).resolve()):
        raise RuntimeError('reference binary differs from production')
    for name in (REFERENCE, CANDIDATE, REFERENCE_LOG, CANDIDATE_LOG,
                 REFERENCE + '.found', CANDIDATE + '.found', str(RESULT)):
        if Path(name).exists():
            raise RuntimeError(f'batch-24 probe output already exists: {name}')
    return manager, children


def wait_for_verified_pair(children):
    started = time.monotonic()
    last_report = 0
    while True:
        actual = {name: checkpoint(Path(name)) for name in children}
        main = json.loads(Path('verified-status.json').read_text())
        second = json.loads(Path('rescan3-verified-status.json').read_text())
        main_saved = (main.get('checkpoint'), main.get('exponent'), main.get('limbs'))
        second_saved = (second.get('checkpoint'), second.get('exponent'), second.get('limbs'))
        if main.get('verified') and second.get('verified') and \
                second.get('independent_inspections_per_checkpoint') == 2 and \
                main_saved == ('audit28.chk', *actual['audit28.chk']) and \
                second_saved == ('rescan3.chk', *actual['rescan3.chk']):
            print(json.dumps({'verified_stop_pair': actual, 'main_verified_at': main['timestamp'],
                              'second_verified_at': second['timestamp']}, indent=2), flush=True)
            return actual
        if time.monotonic() - started > 1500:
            raise RuntimeError('no newly verified checkpoint pair arrived; production was not stopped')
        if time.monotonic() - last_report >= 60:
            print('waiting for a verified pair before the paired GPU probe', flush=True)
            last_report = time.monotonic()
        time.sleep(5)


def run_probe(binary, path, log):
    global active_process, candidate_found
    subprocess.run(['cp', '--reflink=auto', SOURCE, path], check=True)
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5,6,7'
    environment['TWOZEROS_VERIFY_BACKTRACK'] = '1'
    for name in ('TWOZEROS_BENCHMARK', 'TWOZEROS_TEST_BATCH_BACKTRACK', 'TWOZEROS_BATCH_TIMING'):
        environment.pop(name, None)
    if os.environ.get('TWOZEROS_BATCH_TIMING') == '1':
        environment['TWOZEROS_BATCH_TIMING'] = '1'
    with Path(log).open('x') as output:
        active_process = subprocess.Popen(['./' + binary, 'scan', path, '--end', str(END),
                                          '--threads', '12', '--checkpoint-interval',
                                          str(PROBE_CHECKPOINT_INTERVAL), '--devices', '8'],
                                         stdout=output, stderr=subprocess.STDOUT, env=environment)
        code = active_process.wait(timeout=900)
    if Path(path + '.found').exists():
        candidate_found = True
        raise SystemExit(2)
    if code:
        raise RuntimeError(f'paired GPU probe failed: {log}')
    if checkpoint(Path(path))[0] != END:
        raise RuntimeError(f'paired GPU probe ended at the wrong exponent: {path}')
    inspect(path)
    match = re.search(r'after (\d+) iterations, (\d+) backtracks, (\d+) graph updates and '
                      r'([0-9.]+) search seconds', Path(log).read_text())
    if not match:
        raise RuntimeError(f'missing paired GPU timing: {log}')
    return {'iterations': int(match.group(1)), 'backtracks': int(match.group(2)),
            'graph_updates': int(match.group(3)), 'search_seconds': float(match.group(4))}


def main():
    global active_process, candidate_found
    if sys.argv[1:] not in ([], ['--dry-run']):
        raise SystemExit(f'usage: {USAGE} [--dry-run]')
    manager, children = validate()
    if '--dry-run' in sys.argv:
        print(json.dumps({'manager_pid': manager, 'children': children, 'source': SOURCE,
                          'end': END, 'iterations_per_probe': ITERATIONS,
                          'would_wait_for_verified_pair': True,
                          'would_restore_same_production_binary': True,
                          'production_adopted': False}, indent=2), flush=True)
        return
    stopped = False
    original_pair = None
    try:
        original_pair = wait_for_verified_pair(children)
        os.kill(manager, signal.SIGTERM)
        stopped = True
        deadline = time.monotonic() + 300
        while command(manager) != '' or any(command(pid) != '' for pid in children.values()):
            if time.monotonic() > deadline:
                raise RuntimeError('shared manager or scanner did not stop')
            time.sleep(1)
        stopped_pair = {name: checkpoint(Path(name)) for name in children}
        for name in children:
            if stopped_pair[name][0] < original_pair[name][0] or \
                    (stopped_pair[name][0] - original_pair[name][0]) % 42:
                raise RuntimeError(f'production checkpoint moved backwards or off-stride: {name}')
        original_pair = stopped_pair
        print(json.dumps({'graceful_stop_pair': original_pair}, indent=2), flush=True)
        measurements = {}
        for label in PROBE_ORDER:
            if label == 'reference':
                measurements[label] = run_probe(REFERENCE_BINARY, REFERENCE, REFERENCE_LOG)
            elif label == 'candidate':
                measurements[label] = run_probe(CANDIDATE_BINARY, CANDIDATE, CANDIDATE_LOG)
            else:
                raise RuntimeError('unknown probe order label')
        reference = measurements['reference']
        candidate = measurements['candidate']
        subprocess.run(['cmp', REFERENCE, CANDIDATE], check=True)
        if reference['iterations'] != ITERATIONS or candidate['iterations'] != ITERATIONS:
            raise RuntimeError('paired iteration counts differ')
        document = {'state': 'measured', 'source_exponent': SOURCE_EXPONENT, 'end_exponent': END,
                    'iterations': ITERATIONS, 'byte_identical': True,
                    'probe_order': list(PROBE_ORDER),
                    'reference': reference, 'candidate': candidate,
                    'speedup': reference['search_seconds'] / candidate['search_seconds'],
                    'reference_binary_sha256': hashlib.sha256(Path(REFERENCE_BINARY).read_bytes()).hexdigest(),
                    'candidate_binary_sha256': hashlib.sha256(Path(CANDIDATE_BINARY).read_bytes()).hexdigest(),
                    'independent_inspections_per_checkpoint': 2,
                    'production_checkpoint_preserved_during_probe':
                        {name: checkpoint(Path(name)) for name in children} == original_pair,
                    'graceful_stop_pair': original_pair,
                    'production_adopted': False, 'screening_only': True,
                    'recommendation': 'repeat_in_reverse_order_if_above_threshold'
                        if reference['search_seconds'] > candidate['search_seconds'] * 1.005 else 'do_not_adopt'}
        temporary = RESULT.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(document, indent=2) + '\n')
        os.replace(temporary, RESULT)
        print(json.dumps(document, indent=2), flush=True)
    finally:
        probe_error = sys.exc_info()[1]
        if probe_error is not None:
            print(f'{PROBE_NAME} probe failed before production restoration: {probe_error}', flush=True)
        if active_process is not None and active_process.poll() is None:
            active_process.terminate()
            try:
                active_process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                active_process.kill()
                active_process.wait()
        for name in (*children, REFERENCE, CANDIDATE):
            if Path(name + '.found').exists():
                candidate_found = True
        if stopped and not candidate_found:
            if command(manager):
                raise RuntimeError('original manager is still active; refusing to start a duplicate')
            for name, pid in children.items():
                actual = command(pid)
                if actual:
                    if not actual.startswith(f'{Path(REFERENCE_BINARY).resolve()} scan {name} --end '):
                        raise RuntimeError(f'production scanner identity changed during cleanup: {name}')
                    os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 120
            while any(command(pid) for pid in children.values()):
                if time.monotonic() > deadline:
                    raise RuntimeError('production scanner did not exit during probe cleanup')
                time.sleep(1)
            subprocess.run(['python3', 'shared_work_conserving.py', 'interval-audit-plan.json', '--dry-run'],
                           check=True, capture_output=True)
            os.environ.pop('TWOZEROS_BATCH_TIMING', None)
            record_path = Path('shared600-production.json')
            record = json.loads(record_path.read_text())
            record.update(manager_pid=os.getpid(),
                          restart_reason=(f'{PROBE_NAME} paired diagnostic failed; resumed original 16-step production'
                                          if probe_error else
                                          f'{PROBE_NAME} paired diagnostic completed; resumed original 16-step production'),
                          diagnostic_probe_error=str(probe_error) if probe_error else None,
                          restarted_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            temporary = record_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(record, indent=2) + '\n')
            os.replace(temporary, record_path)
            os.execvp('python3', ['python3', 'shared_work_conserving.py', 'interval-audit-plan.json'])
        elif stopped:
            print('production remains stopped for candidate certificate verification', flush=True)


if __name__ == '__main__':
    main()
