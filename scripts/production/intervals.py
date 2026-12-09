#!/usr/bin/env python3
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time


def report(message):
    print(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {message}', flush=True)


def checkpoint(path):
    for attempt in range(12):
        try:
            with path.open('rb') as stream:
                magic, exponent, limbs = struct.unpack('<8sQQ', stream.read(24))
                size = os.fstat(stream.fileno()).st_size
            if magic != b'A0068891' or size != 24 + limbs * 4:
                raise RuntimeError(f'invalid checkpoint: {path}')
            return exponent, limbs
        except (OSError, struct.error):
            if attempt == 11:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.25))


class IntervalManager:
    def __init__(self, plan):
        self.work = Path(plan['work'])
        self.binary = Path(plan['binary'])
        self.threads = int(plan.get('threads', 24))
        self.checkpoint_interval = int(plan.get('checkpoint_interval', 300000))
        self.poll_interval = float(plan.get('poll_interval', 1))
        self.states = []
        self.processes = {}
        self.candidate = None
        self.next_cascade = 0
        self.status_path = self.work / 'interval-status.json'
        if not self.binary.is_file():
            raise RuntimeError(f'missing binary: {self.binary}')
        stream_count = len(plan['streams'])
        if stream_count not in (1, 4, 8):
            raise RuntimeError('initial streams must use one, four, or eight groups')
        if plan.get('sequential'):
            required_devices = 8
            if stream_count != 1:
                raise RuntimeError('sequential mode requires one initial stream')
        else:
            required_devices = 2 if stream_count == 4 else 1
        used = set()
        for index, item in enumerate(plan['streams']):
            path = self.work / item['checkpoint']
            exponent, limbs = checkpoint(path)
            end = int(item['end'])
            if end <= exponent:
                raise RuntimeError(f'invalid interval end for {path}: {exponent} -> {end}')
            devices = list(item['devices'])
            if len(devices) != required_devices or len(set(devices)) != required_devices or set(devices) & used:
                raise RuntimeError(f'invalid initial GPU allocation for stream {index}')
            if any(device < 0 or device >= 8 for device in devices):
                raise RuntimeError(f'invalid GPU index for stream {index}')
            used.update(devices)
            found = Path(str(path) + '.found')
            if found.exists():
                raise RuntimeError(f'found file already exists: {found}')
            self.states.append({
                'index': index,
                'checkpoint': path.name,
                'end': end,
                'devices': devices,
                'pid': None,
                'state': 'pending',
                'saved_exponent': exponent,
                'limbs': limbs,
            })
        if used != set(range(8)):
            raise RuntimeError('initial streams must cover all eight GPUs exactly once')

    def write_status(self, phase):
        for state in self.states:
            path = self.work / state['checkpoint']
            if path.exists():
                state['saved_exponent'], state['limbs'] = checkpoint(path)
        document = {'phase': phase, 'streams': self.states}
        if self.candidate:
            document['candidate'] = self.candidate
        temporary = self.work / 'interval-status.json.tmp'
        temporary.write_text(json.dumps(document, indent=2) + '\n')
        os.replace(temporary, self.status_path)

    def start(self, state):
        index = state['index']
        log = self.work / f'interval-{index}.log'
        env = os.environ.copy()
        env.pop('TWOZEROS_BENCHMARK', None)
        env.pop('TWOZEROS_TEST_BATCH_BACKTRACK', None)
        env.pop('TWOZEROS_VERIFY_BACKTRACK', None)
        env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, state['devices']))
        with log.open('a') as output:
            process = subprocess.Popen([
                str(self.binary), 'scan', state['checkpoint'], '--end', str(state['end']),
                '--threads', str(self.threads), '--checkpoint-interval', str(self.checkpoint_interval),
                '--devices', str(len(state['devices'])),
            ], cwd=self.work, env=env, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True)
        state['pid'] = process.pid
        state['state'] = 'running'
        self.processes[index] = process
        report(f"stream {index} started pid={process.pid} gpus={state['devices']} "
               f"checkpoint={state['checkpoint']} end={state['end']}")

    def stop(self, index):
        process = self.processes.get(index)
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f'interval process did not stop: {process.pid}')
        self.states[index]['state'] = 'stopped'
        report(f'stream {index} stopped for checkpoint handoff')

    def stop_all(self):
        for index in range(len(self.states)):
            if self.states[index]['state'] == 'running':
                self.stop(index)

    def adopt(self, state):
        def link_checkpoint(source, destination):
            if destination.exists():
                destination.unlink()
            try:
                os.link(source, destination)
            except OSError:
                subprocess.run(['cp', '--reflink=auto', str(source), str(destination)], check=True)

        source = self.work / state['checkpoint']
        state['saved_exponent'], state['limbs'] = checkpoint(source)
        link_checkpoint(self.work / 'a21.chk', self.work / 'a21-backup.chk.new')
        os.replace(self.work / 'a21-backup.chk.new', self.work / 'a21-backup.chk')
        link_checkpoint(source, self.work / 'a21-next.chk')
        checkpoint(self.work / 'a21-next.chk')
        os.replace(self.work / 'a21-next.chk', self.work / 'a21.chk')
        report(f"contiguous checkpoint adopted from stream {state['index']}: "
               f"exponent={state['saved_exponent']}")

    def found(self, state):
        log = self.work / f"interval-{state['index']}.log"
        text = log.read_text(errors='replace') if log.exists() else ''
        if 'FOUND exponent=' in text:
            return True
        return Path(str(self.work / state['checkpoint']) + '.found').exists()

    def finish(self, state):
        path = self.work / state['checkpoint']
        exponent, _ = checkpoint(path)
        if exponent < state['end']:
            raise RuntimeError(f"stream {state['index']} exited before its interval end: "
                               f"{exponent} < {state['end']}")
        state['state'] = 'completed'
        state['saved_exponent'] = exponent
        report(f"stream {state['index']} completed at {exponent}")

    def cascade(self):
        incomplete = [state for state in self.states if state['state'] != 'completed']
        if not incomplete:
            if self.next_cascade == len(self.states):
                self.adopt(self.states[-1])
                self.write_status('completed')
            return
        first = incomplete[0]
        index = first['index']
        if first['state'] == 'running':
            self.stop(index)
        self.adopt(first)
        free = set(range(8))
        for state in incomplete[1:]:
            if state['state'] == 'running':
                free.difference_update(state['devices'])
        first['devices'] = sorted(free)
        if not first['devices']:
            raise RuntimeError('no GPUs available for the next interval')
        self.start(first)
        self.write_status('running')

    def run(self):
        self.write_status('starting')
        for state in self.states:
            self.start(state)
        self.write_status('running')
        last_status = time.monotonic()
        while True:
            changed = False
            for state in self.states:
                if state['state'] != 'running':
                    continue
                process = self.processes[state['index']]
                code = process.poll()
                if code is None:
                    continue
                if self.found(state):
                    state['state'] = 'candidate'
                    self.candidate = {
                        'stream': state['index'],
                        'checkpoint': state['checkpoint'],
                        'found_file': state['checkpoint'] + '.found',
                        'log': f"interval-{state['index']}.log",
                    }
                    self.stop_all()
                    self.write_status('candidate')
                    report(f"candidate found in stream {state['index']}; all streams stopped")
                    return
                if code != 0:
                    raise RuntimeError(f"stream {state['index']} exited with status {code}")
                self.finish(state)
                changed = True
            cascade_needed = False
            while (self.next_cascade < len(self.states) and
                   self.states[self.next_cascade]['state'] == 'completed'):
                self.next_cascade += 1
                cascade_needed = True
            if cascade_needed:
                self.cascade()
                changed = True
            if all(state['state'] == 'completed' for state in self.states):
                self.write_status('completed')
                report('all intervals completed')
                return
            now = time.monotonic()
            if changed or now - last_status >= 10:
                self.write_status('running')
                last_status = now
            time.sleep(self.poll_interval)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit('usage: intervals.py PLAN [--dry-run]')
    plan_path = Path(sys.argv[1])
    plan = json.loads(plan_path.read_text())
    manager = IntervalManager(plan)
    if '--dry-run' in sys.argv:
        print(json.dumps({'work': str(manager.work), 'binary': str(manager.binary),
                          'streams': manager.states}, indent=2))
        return
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        manager.run()
    except BaseException as error:
        try:
            manager.stop_all()
            manager.write_status('error')
        except Exception as cleanup_error:
            report(f'cleanup failed: {cleanup_error}')
        report(f'interval manager failed: {error}')
        raise


if __name__ == '__main__':
    main()
