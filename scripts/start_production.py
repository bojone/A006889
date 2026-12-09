#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def atomic_json(path, document):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(document, indent=2) + '\n')
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def terminate(processes):
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
    for process in processes:
        process.wait()


def main():
    parser = argparse.ArgumentParser(description='Start one production manager and its verification watchers.')
    parser.add_argument('work', type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    plan = read_json(work / 'interval-audit-plan.json')
    status_path = work / 'shared-interval-status.json'
    if read_json(status_path).get('phase') == 'running':
        raise SystemExit('production is already marked as running; refusing a duplicate manager')

    binary = Path(plan['binary'])
    if not binary.is_file():
        raise SystemExit(f'missing scanner binary: {binary}')
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    audit_path = work / 'boundary-audit-status.json'
    audit = read_json(audit_path)
    if audit:
        if audit.get('binary_sha256') != binary_hash:
            raise SystemExit('boundary audit binary differs from the current scanner')
    else:
        atomic_json(audit_path, {
            'state': 'validated',
            'pending': False,
            'binary': str(binary),
            'binary_sha256': binary_hash,
        })

    manager = None
    watchers = []
    handles = []
    interrupted = False
    production_path = work / 'shared600-production.json'
    try:
        manager = subprocess.Popen(
            ['python3', 'shared_work_conserving.py', 'interval-audit-plan.json'],
            cwd=work,
            stdout=(work / 'shared-interval-manager.log').open('a'),
            stderr=subprocess.STDOUT,
        )
        production = read_json(production_path)
        production.update({
            'state': 'running',
            'manager_pid': manager.pid,
            'binary': str(binary),
            'binary_sha256': binary_hash,
            'threads': int(plan.get('threads', 12)),
            'checkpoint_interval': int(plan.get('checkpoint_interval', 1200000)),
        })
        for key, value in (
            ('rebalance_interval', 300000),
            ('max_active_streams', 2),
            ('pair_completion_required', False),
            ('first_checkpoint_pending', False),
            ('latest_checkpoint_pair', {}),
            ('scheduler', 'work_conserving_active_gap_filling'),
        ):
            production.setdefault(key, value)
        atomic_json(production_path, production)

        for script, log in (
            ('verify_checkpoints.py', 'verify_checkpoints.log'),
            ('watch_third_checkpoint.py', 'watch_third_checkpoint.log'),
            ('watch_future_checkpoints.py', 'watch_future_checkpoints.log'),
            ('watch_verified_sync.py', 'watch_verified_sync.log'),
        ):
            handle = (work / log).open('a')
            handles.append(handle)
            watchers.append(subprocess.Popen(
                ['python3', '-u', '-B', script], cwd=work,
                stdout=handle, stderr=subprocess.STDOUT,
            ))
        while manager.poll() is None:
            found = next((state['checkpoint'] for state in read_json(work / 'interval-audit-plan.json')['streams']
                          if (work / (state['checkpoint'] + '.found')).exists()), None)
            if found:
                print(f'candidate: {found}.found', flush=True)
                break
            time.sleep(1)
        code = manager.wait()
        if code:
            raise SystemExit(code)
        status = read_json(status_path)
        if status.get('phase') not in ('completed', 'candidate'):
            raise RuntimeError(f"unexpected production phase: {status.get('phase')}")
    except KeyboardInterrupt:
        interrupted = True
    finally:
        terminate(watchers)
        for handle in handles:
            handle.close()
        if manager is not None and manager.poll() is None:
            terminate([manager])
        if production_path.exists():
            production = read_json(production_path)
            phase = read_json(status_path).get('phase', 'stopped')
            if interrupted:
                production['state'] = 'stopped'
                production['stop_reason'] = 'keyboard_interrupt'
            else:
                production['state'] = 'stopped' if phase == 'running' else phase
                production.pop('stop_reason', None)
            production['manager_exit_code'] = manager.returncode if manager is not None else None
            production['stopped_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            atomic_json(production_path, production)


if __name__ == '__main__':
    main()
