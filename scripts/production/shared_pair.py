#!/usr/bin/env python3
import copy
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from intervals import IntervalManager, checkpoint, report
from plan_updates import locked_plan


class SharedPairManager(IntervalManager):
    def __init__(self, plan, plan_path):
        self.plan = copy.deepcopy(plan)
        self.plan_path = Path(plan_path)
        self.work = Path(plan['work'])
        self.binary = Path(plan['binary'])
        self.threads = int(plan.get('threads', 12))
        self.checkpoint_interval = int(plan.get('checkpoint_interval', 1200000))
        self.poll_interval = float(plan.get('poll_interval', 1))
        self.benchmark_seconds = int(plan.get('benchmark_seconds', 0))
        self.log_prefix = plan.get('log_prefix', 'shared-interval')
        self.status_path = self.work / plan.get('status', 'shared-interval-status.json')
        self.legacy_status = bool(plan.get('legacy_status'))
        self.adopt_checkpoints = bool(plan.get('adopt_checkpoints'))
        self.update_plan = bool(plan.get('update_plan'))
        self.states = []
        self.processes = {}
        self.completed_pairs = []
        self.candidate = None
        self.next_index = 0
        if not self.binary.is_file():
            raise RuntimeError(f'missing binary: {self.binary}')
        if not plan.get('sequential') or len(plan.get('streams', [])) != 1:
            raise RuntimeError('shared pairs require the sequential one-stream plan')
        if self.benchmark_seconds < 0:
            raise RuntimeError('invalid benchmark duration')
        self.current = self.plan['streams'][0]
        self.futures = list(self.plan.get('future', []))
        self.validate_chain()

    def validate_chain(self):
        coverage_end = int(self.current['end'])
        for future in self.futures:
            future['exponent'] = int(future['exponent'])
            future['end'] = int(future['end'])
            if future['exponent'] != coverage_end:
                raise RuntimeError(f"coverage gap or overlap: {coverage_end} -> {future['exponent']}")
            if future['end'] <= future['exponent']:
                raise RuntimeError('invalid future interval')
            coverage_end = future['end']

    def make_state(self, item):
        path = self.work / item['checkpoint']
        exponent, limbs = checkpoint(path)
        end = int(item['end'])
        coverage_start = int(item.get('coverage_start', exponent))
        if not int(item.get('exponent', exponent)) <= coverage_start <= exponent:
            raise RuntimeError('invalid recorded scan origin')
        devices = list(item.get('devices', self.current.get('devices', range(8))))
        if not devices or len(devices) != len(set(devices)) or \
                any(device not in range(8) for device in devices):
            raise RuntimeError('invalid shared-stream devices')
        if Path(str(path) + '.found').exists():
            raise RuntimeError(f'candidate already exists: {path}.found')
        state = {'index': self.next_index, 'checkpoint': str(path.relative_to(self.work)), 'end': end,
                 'devices': devices, 'pid': None,
                 'state': 'pending' if exponent < end else 'completed',
                 'saved_exponent': exponent, 'limbs': limbs, 'order': exponent,
                 'coverage_start': coverage_start}
        self.next_index += 1
        return state

    def prepare_pair(self):
        self.states = [self.make_state(self.current)]
        if self.futures:
            self.states.append(self.make_state(self.futures[0]))
        for state in self.states:
            if state['state'] == 'pending':
                self.start(state)

    def write_status(self, phase):
        for state in self.states:
            path = self.work / state['checkpoint']
            if path.exists():
                state['saved_exponent'], state['limbs'] = checkpoint(path)
        document = {'phase': phase, 'streams': self.states,
                    'completed_pairs': self.completed_pairs, 'future': self.futures,
                    'max_active_streams': 2, 'pair_completion_required': True,
                    'benchmark_seconds': self.benchmark_seconds}
        if self.candidate:
            document['candidate'] = self.candidate
        temporary = self.status_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(document, indent=2) + '\n')
        os.replace(temporary, self.status_path)
        if self.legacy_status:
            legacy = {'phase': phase, 'streams': self.states, 'future': self.futures}
            if self.candidate:
                legacy['candidate'] = self.candidate
            temporary = self.work / 'interval-status.json.tmp'
            temporary.write_text(json.dumps(legacy, indent=2) + '\n')
            os.replace(temporary, self.work / 'interval-status.json')

    def start(self, state):
        index = state['index']
        log = self.work / f'{self.log_prefix}-{index}.log'
        environment = os.environ.copy()
        for name in ('TWOZEROS_BENCHMARK', 'TWOZEROS_TEST_BATCH_BACKTRACK',
                     'TWOZEROS_VERIFY_BACKTRACK', 'TWOZEROS_BATCH_TIMING'):
            environment.pop(name, None)
        environment['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, state['devices']))
        command = [str(self.binary), 'scan', state['checkpoint'], '--end', str(state['end']),
                   '--threads', str(self.threads), '--checkpoint-interval', str(self.checkpoint_interval),
                   '--devices', str(len(state['devices']))]
        if self.benchmark_seconds:
            command += ['--seconds', str(self.benchmark_seconds)]
        with log.open('a') as output:
            process = subprocess.Popen(command, cwd=self.work, env=environment,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        state['pid'] = process.pid
        state['state'] = 'running'
        self.processes[index] = process
        report(f"shared stream {index} started pid={process.pid} gpus={state['devices']} "
               f"checkpoint={state['checkpoint']} end={state['end']}")

    def stop(self, index):
        process = self.processes.get(index)
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'shared stream did not stop: {process.pid}')
        state = next(state for state in self.states if state['index'] == index)
        state['state'] = 'stopped'
        report(f'shared stream {index} stopped')

    def stop_all(self):
        running = [state for state in self.states if state['state'] == 'running']
        for state in running:
            process = self.processes.get(state['index'])
            if process is not None and process.poll() is None:
                process.terminate()
        for state in running:
            self.stop(state['index'])

    def found(self, state):
        log = self.work / f"{self.log_prefix}-{state['index']}.log"
        text = log.read_text(errors='replace') if log.exists() else ''
        return 'FOUND exponent=' in text or Path(str(self.work / state['checkpoint']) + '.found').exists()

    def inspect(self, state):
        path = self.work / state['checkpoint']
        for attempt in range(2):
            result = subprocess.run(['./twozeros', 'inspect', str(path), '21'],
                                    cwd=self.work, text=True, capture_output=True)
            print(result.stdout, end='', flush=True)
            print(result.stderr, end='', flush=True)
            text = result.stdout + result.stderr
            if 'FOUND exponent=' in text:
                raise SystemExit(2)
            if result.returncode:
                raise RuntimeError(f"independent inspection failed for {path}: attempt {attempt + 1}")
        state['independent_inspections'] = 2

    def benchmark_results(self):
        results = []
        for state in self.states:
            path = self.work / f"{self.log_prefix}-{state['index']}.log"
            matches = list(re.finditer(r'after (\d+) iterations, (\d+) backtracks, '
                                       r'(\d+) graph updates and ([0-9.]+) search seconds', path.read_text()))
            if not matches:
                raise RuntimeError(f'missing shared benchmark timing: {path}')
            iterations, backtracks, updates, elapsed = matches[-1].groups()
            results.append({'checkpoint': state['checkpoint'], 'iterations': int(iterations),
                            'backtracks': int(backtracks), 'graph_updates': int(updates),
                            'search_seconds': float(elapsed),
                            'iterations_per_second': int(iterations) / float(elapsed)})
        return results

    def merge_external_futures(self):
        disk = json.loads(self.plan_path.read_text())
        if disk.get('streams') != self.plan['streams']:
            raise RuntimeError('interval plan streams changed outside the shared manager')
        disk_futures = disk.get('future', [])
        shared = 0
        while (shared < len(disk_futures) and shared < len(self.futures) and
               disk_futures[shared] == self.futures[shared]):
            shared += 1
        if shared < len(disk_futures) and shared < len(self.futures):
            raise RuntimeError('interval plan future prefix changed outside the shared manager')
        coverage_end = self.futures[-1]['end'] if self.futures else int(self.current['end'])
        for item in disk_futures[shared:]:
            item = copy.deepcopy(item)
            item['exponent'] = int(item['exponent'])
            item['end'] = int(item['end'])
            if item['exponent'] != coverage_end or item['end'] <= item['exponent']:
                raise RuntimeError('external future interval is not contiguous')
            if not (self.work / item['checkpoint']).exists():
                raise RuntimeError(f"external future checkpoint is missing: {item['checkpoint']}")
            self.futures.append(item)
            coverage_end = item['end']
        self.validate_chain()

    def advance_pair(self):
        if self.update_plan:
            with locked_plan(self.plan_path):
                self.merge_external_futures()
                return self.advance_pair_unlocked()
        return self.advance_pair_unlocked()

    def advance_pair_unlocked(self):
        for state in self.states:
            self.inspect(state)
        self.completed_pairs.append([dict(state) for state in self.states])
        if self.adopt_checkpoints:
            self.adopt(self.states[-1])
        if len(self.futures) < 2:
            self.current = None
            self.futures = []
            self.states = []
            if self.update_plan:
                self.plan['streams'] = []
                self.plan['future'] = []
                temporary = self.plan_path.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(self.plan, indent=2) + '\n')
                os.replace(temporary, self.plan_path)
            self.write_status('completed')
            report('all shared intervals completed and independently inspected')
            return False
        completed_second = self.futures[0]
        self.current = self.futures[1]
        self.futures = self.futures[2:]
        devices = self.states[0]['devices']
        self.current['devices'] = devices
        self.validate_chain()
        if self.update_plan:
            self.plan['streams'] = [self.current]
            self.plan['future'] = self.futures
            temporary = self.plan_path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(self.plan, indent=2) + '\n')
            os.replace(temporary, self.plan_path)
        report(f"shared pair completed; next checkpoint is {self.current['checkpoint']}")
        self.prepare_pair()
        self.write_status('running')
        return True

    def run(self):
        self.prepare_pair()
        self.write_status('running')
        while True:
            pending = [state for state in self.states if state['state'] != 'completed']
            if not pending:
                if not self.advance_pair():
                    return
                continue
            for state in pending:
                process = self.processes[state['index']]
                code = process.poll()
                if code is None:
                    continue
                if self.found(state):
                    self.candidate = {'stream': state['index'], 'checkpoint': state['checkpoint'],
                                      'found_file': state['checkpoint'] + '.found',
                                      'log': f"{self.log_prefix}-{state['index']}.log"}
                    self.stop_all()
                    self.write_status('candidate')
                    report('candidate found; all shared streams stopped')
                    return
                if code:
                    raise RuntimeError(f"shared stream {state['index']} exited with status {code}")
                if self.benchmark_seconds:
                    state['state'] = 'stopped'
                else:
                    self.finish(state)
                self.write_status('running')
            if self.benchmark_seconds and all(state['state'] == 'stopped' for state in pending):
                for state in self.states:
                    self.inspect(state)
                self.write_status('benchmark_completed')
                results = self.benchmark_results()
                print(json.dumps({'state': 'benchmark_completed', 'results': results}, indent=2), flush=True)
                return
            time.sleep(self.poll_interval)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit('usage: shared_pair.py PLAN [--dry-run]')
    plan_path = Path(sys.argv[1])
    manager = SharedPairManager(json.loads(plan_path.read_text()), plan_path)
    if '--dry-run' in sys.argv:
        print(json.dumps({'work': str(manager.work), 'binary': str(manager.binary),
                          'current': manager.current, 'future': manager.futures,
                          'benchmark_seconds': manager.benchmark_seconds,
                          'legacy_status': manager.legacy_status,
                          'adopt_checkpoints': manager.adopt_checkpoints,
                          'update_plan': manager.update_plan}, indent=2))
        return
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        manager.run()
    except BaseException as error:
        try:
            manager.stop_all()
            manager.write_status('error')
        except Exception as cleanup_error:
            report(f'shared cleanup failed: {cleanup_error}')
        report(f'shared manager failed: {error}')
        raise


if __name__ == '__main__':
    main()
