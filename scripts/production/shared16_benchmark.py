#!/usr/bin/env python3
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from intervals import checkpoint

PID = 470356
EXPECTED = ('/mnt/moonfs/sujianlin-m4/sci/2power/twozeros_fused16_boundaryfix '
            'scan audit28.chk --end 50088376672 --threads 12 '
            '--checkpoint-interval 1200000 --devices 8')
BINARY = './twozeros_fused16_boundaryfix'
SOURCES = {'a': ('audit28.chk', 50088376672), 'b': ('rescan3.chk', 60186857504)}
RESULT = Path('shared16-benchmark.json')


def command(pid):
    actual = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode().strip()
    if actual == 'python3 -u shared_work_conserving.py interval-audit-plan.json':
        return 'python3 shared_work_conserving.py interval-audit-plan.json'
    return actual


def state(pid):
    return Path(f'/proc/{pid}/stat').read_text().rpartition(') ')[2].split()[0]


def start_time(pid):
    return int(Path(f'/proc/{pid}/stat').read_text().rpartition(') ')[2].split()[19])


def run(label, checkpoint_name, end, seconds):
    environment = os.environ.copy()
    environment['TWOZEROS_BENCHMARK'] = '1'
    environment['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5,6,7'
    for name in ('TWOZEROS_TEST_BATCH_BACKTRACK', 'TWOZEROS_VERIFY_BACKTRACK'):
        environment.pop(name, None)
    log = Path('shared16-' + label + '.log')
    if log.exists():
        raise RuntimeError(f'benchmark log already exists: {log}')
    with log.open('x') as output:
        process = subprocess.Popen([BINARY, 'scan', checkpoint_name, '--end', str(end),
                                    '--threads', '12', '--checkpoint-interval', '0',
                                    '--seconds', str(seconds), '--devices', '8'],
                                   stdout=output, stderr=subprocess.STDOUT, env=environment)
        try:
            code = process.wait(timeout=seconds + 240)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if code:
        raise RuntimeError(f'benchmark {label} exited with status {code}; inspect {log}')
    text = log.read_text()
    match = re.search(r'after (\d+) iterations, (\d+) backtracks, \d+ graph updates and '
                      r'([0-9.]+) search seconds', text)
    if not match:
        raise RuntimeError(f'missing timing in {log}')
    iterations, backtracks, elapsed = match.groups()
    return {'label': label, 'iterations': int(iterations), 'backtracks': int(backtracks),
            'search_seconds': float(elapsed), 'iterations_per_second': int(iterations) / float(elapsed)}


def main():
    seconds = 20
    dry_run = sys.argv[1:] == ['--dry-run']
    if not dry_run and sys.argv[1:]:
        raise SystemExit('usage: shared16_benchmark.py [--dry-run]')
    if command(PID) != EXPECTED:
        raise RuntimeError('production scanner identity differs')
    production_start = start_time(PID)
    for name, (source, end) in SOURCES.items():
        destination = Path(f'shared16-{name}.chk')
        for path in (destination, Path(str(destination) + '.found')):
            if path.exists():
                raise RuntimeError(f'benchmark output already exists: {path}')
        if dry_run:
            print(json.dumps({'would_copy': source, 'destination': str(destination), 'end': end,
                              'checkpoint': checkpoint(Path(source)),
                              'seconds_per_single_and_shared_run': seconds,
                              'production_pid': PID, 'production_start_time': production_start}, indent=2))
    if dry_run:
        return
    paused = False
    candidate_found = False
    processes = []
    records = []
    try:
        for name, (source, end) in SOURCES.items():
            destination = Path(f'shared16-{name}.chk')
            subprocess.run(['cp', '--reflink=auto', source, str(destination)], check=True)
            assert checkpoint(destination) == checkpoint(Path(source))
        os.kill(PID, signal.SIGSTOP)
        deadline = time.monotonic() + 10
        while state(PID) != 'T':
            if time.monotonic() > deadline:
                raise RuntimeError('production scanner did not pause')
            time.sleep(0.1)
        paused = True
        print(f'production scanner {PID} paused with its GPU state intact', flush=True)
        for name in SOURCES:
            records.append(run(name + '-single', f'shared16-{name}.chk', SOURCES[name][1], seconds))
        for name in SOURCES:
            label = name + '-shared'
            log = Path('shared16-' + label + '.log')
            if log.exists():
                raise RuntimeError(f'benchmark log already exists: {log}')
            environment = os.environ.copy()
            environment['TWOZEROS_BENCHMARK'] = '1'
            environment['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5,6,7'
            output = log.open('x')
            process = subprocess.Popen([BINARY, 'scan', f'shared16-{name}.chk',
                                        '--end', str(SOURCES[name][1]), '--threads', '12',
                                        '--checkpoint-interval', '0', '--seconds', str(seconds),
                                        '--devices', '8'], stdout=output, stderr=subprocess.STDOUT,
                                       env=environment)
            processes.append((label, process, output))
        for label, process, output in processes:
            code = process.wait(timeout=seconds + 240)
            output.close()
            if code:
                raise RuntimeError(f'benchmark {label} exited with status {code}')
        for label, process, output in processes:
            text = Path('shared16-' + label + '.log').read_text()
            match = re.search(r'after (\d+) iterations, (\d+) backtracks, \d+ graph updates and '
                              r'([0-9.]+) search seconds', text)
            if not match:
                raise RuntimeError(f'missing timing for {label}')
            iterations, backtracks, elapsed = match.groups()
            records.append({'label': label, 'iterations': int(iterations), 'backtracks': int(backtracks),
                            'search_seconds': float(elapsed),
                            'iterations_per_second': int(iterations) / float(elapsed)})
        found = [str(path) for name in SOURCES if (path := Path(f'shared16-{name}.chk.found')).exists()]
        if found:
            candidate_found = True
            raise RuntimeError(f'candidate requires certificate verification before production resumes: {found}')
        if checkpoint(Path('audit28.chk')) != checkpoint(Path('shared16-a.chk')):
            raise RuntimeError('production checkpoint changed during the benchmark')
        single = sum(record['iterations_per_second'] for record in records if record['label'].endswith('single'))
        shared = sum(record['iterations_per_second'] for record in records if record['label'].endswith('shared'))
        document = {'state': 'measured', 'production_pid': PID, 'production_start_time': production_start,
                    'seconds_per_run': seconds, 'results': records,
                    'single_aggregate_iterations_per_second': single,
                    'shared_aggregate_iterations_per_second': shared,
                    'shared_over_single_ratio': shared / single,
                    'production_checkpoint_unchanged': True}
        temporary = RESULT.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(document, indent=2) + '\n')
        os.replace(temporary, RESULT)
        print(json.dumps(document, indent=2), flush=True)
    finally:
        for label, process, output in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if not output.closed:
                output.close()
        if paused and not candidate_found:
            if command(PID) != EXPECTED or start_time(PID) != production_start:
                raise RuntimeError('production scanner identity changed before resume')
            os.kill(PID, signal.SIGCONT)
            print(f'production scanner {PID} resumed', flush=True)
        elif paused:
            print('production scanner remains paused for candidate certificate verification', flush=True)


if __name__ == '__main__':
    main()
