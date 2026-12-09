#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parent.parent
    build = Path(os.environ.get('BUILD_DIR', root / 'build'))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / 'scripts/production'))
    import watch_future_checkpoints as watcher

    production = {
        'manager_pid': 100,
        'binary': '/example/twozeros_gpu',
        'threads': 7,
        'checkpoint_interval': 99,
        'binary_sha256': 'example',
    }
    state = {
        'checkpoint': 'future.chk', 'state': 'running', 'order': 1,
        'saved_exponent': 0, 'coverage_start': 0, 'end': 1000,
        'pid': 101, 'devices': [0, 1],
    }
    expected = ('/example/twozeros_gpu scan future.chk --end 1000 '
                '--threads 7 --checkpoint-interval 99 --devices 2')

    def command(pid):
        if pid == production['manager_pid']:
            return watcher.MANAGER
        if pid == state['pid']:
            return expected
        raise RuntimeError(f'unexpected PID: {pid}')

    watcher.command = command
    previous = Path.cwd()
    temporary = tempfile.TemporaryDirectory(prefix='workflow-', dir=build)
    try:
        os.chdir(temporary.name)
        primary = {'checkpoint': 'primary.chk', 'state': 'running', 'order': 0,
                   'saved_exponent': 0, 'end': 500, 'devices': [0], 'pid': 102}
        tracked = watcher.tracked_states({'streams': [primary, state]}, production)
        if tracked != [state]:
            raise RuntimeError('custom scanner configuration was not preserved')
    finally:
        os.chdir(previous)
        temporary.cleanup()
    print('workflow_custom_configuration_passed', 7, 99)

    with tempfile.TemporaryDirectory(prefix='workflow-init-', dir=build) as directory:
        work = Path(directory)
        source = work / 'input.chk'
        subprocess.run([str(build / 'twozeros'), 'convert', '20', str(source)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        destination = work / 'new-workdir'
        result = subprocess.run([
            sys.executable, str(root / 'scripts/make_production_plan.py'),
            '--work', str(destination), '--checkpoint', str(source), '--end', '1000',
            '--build-dir', str(work / 'missing-binaries'),
        ], text=True, capture_output=True)
        if result.returncode == 0 or destination.exists():
            raise RuntimeError('missing binaries created a partial work directory')
    print('workflow_initialization_guard_passed')


if __name__ == '__main__':
    main()
