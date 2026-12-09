#!/usr/bin/env python3
import json
import os
from pathlib import Path
import signal
import sys
import time

from intervals import checkpoint, report
from plan_updates import locked_plan
from shared_pair import SharedPairManager


class WorkConservingPairManager(SharedPairManager):
    def adopt_completed(self, state):
        exponent, _ = checkpoint(self.work / state['checkpoint'])
        canonical, _ = checkpoint(self.work / 'a21.chk')
        if exponent < canonical:
            raise RuntimeError(f'refusing to move a21.chk backwards: {exponent} < {canonical}')
        self.adopt(state)

    def write_status(self, phase):
        for state in self.states:
            path = self.work / state['checkpoint']
            if path.exists():
                state['saved_exponent'], state['limbs'] = checkpoint(path)
        document = {'phase': phase, 'streams': self.states,
                    'completed_pairs': self.completed_pairs, 'future': self.futures,
                    'max_active_streams': 2, 'pair_completion_required': False,
                    'work_conserving': True, 'current': self.current,
                    'benchmark_seconds': self.benchmark_seconds}
        if self.candidate:
            document['candidate'] = self.candidate
        temporary = self.status_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(document, indent=2) + '\n')
        os.replace(temporary, self.status_path)
        if self.legacy_status:
            legacy = {'phase': phase, 'streams': self.states, 'future': self.futures,
                      'work_conserving': True, 'pair_completion_required': False}
            if self.candidate:
                legacy['candidate'] = self.candidate
            temporary = self.work / 'interval-status.json.tmp'
            temporary.write_text(json.dumps(legacy, indent=2) + '\n')
            os.replace(temporary, self.work / 'interval-status.json')

    def write_plan(self):
        if not self.update_plan:
            return
        self.plan['streams'] = [] if self.current is None else [self.current]
        self.plan['future'] = self.futures
        temporary = self.plan_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(self.plan, indent=2) + '\n')
        os.replace(temporary, self.plan_path)

    def prepare_pair(self):
        self.states = [self.make_state(self.current)]
        if self.states[0]['state'] == 'pending':
            self.start(self.states[0])
        self.start_ready()
        self.write_plan()

    def busy_count(self):
        return sum(state['state'] != 'completed' for state in self.states)

    def overlap_enabled(self, item):
        return bool(self.benchmark_seconds and self.plan.get('allow_device_overlap') and
                    item.get('allow_device_overlap'))

    def start_ready(self, released=None):
        changed = False
        for item in self.futures:
            if self.busy_count() >= 2:
                break
            existing = [state for state in self.states
                        if state['checkpoint'] == item['checkpoint'] and state['end'] == item['end']]
            if existing:
                if any(state['coverage_start'] > item['exponent'] for state in existing):
                    break
                continue
            following = self.make_state(item)
            ahead = following['coverage_start'] > item['exponent']
            if following['state'] == 'pending':
                used = {device for state in self.states if state['state'] != 'completed'
                        for device in state['devices']}
                requested = list(item.get('devices', self.current.get('devices', range(8))))
                devices = list(following['devices'])
                if used.intersection(devices) and not self.overlap_enabled(item):
                    free = sorted({device for state in self.states if state['state'] == 'completed'
                                   for device in state['devices'] if device not in used}.union(
                                       device for device in (released or []) if device not in used))
                    if len(free) < len(requested):
                        break
                    devices = free[:len(requested)]
                following['devices'] = devices
                item['devices'] = list(devices)
            item['coverage_start'] = following['coverage_start']
            self.states.append(following)
            if following['state'] == 'pending':
                self.start(following)
            changed = True
            if ahead:
                break
        self.states.sort(key=lambda state: state['order'])
        if self.busy_count() > 2:
            raise RuntimeError('work-conserving scheduler exceeded two active streams')
        return changed

    def split_ahead_interval(self, completed):
        if not self.futures:
            return False
        if not self.states:
            self.states.append(self.make_state(self.futures[0]))
        following = self.futures[0]
        active = self.states[0]
        if active['checkpoint'] != following['checkpoint'] or active['end'] != following['end']:
            raise RuntimeError('active interval order differs from the future chain')
        exponent, _ = checkpoint(self.work / completed['checkpoint'])
        if following['exponent'] == completed['end'] and exponent >= following['exponent']:
            following['exponent'] = exponent
        start = active['coverage_start']
        if start <= exponent:
            return False
        if not exponent <= following['exponent'] <= start < following['end']:
            raise RuntimeError('ahead checkpoint does not define a valid missing prefix')
        prefix = {'checkpoint': completed['checkpoint'], 'exponent': exponent, 'end': start,
                  'devices': completed['devices']}
        following['exponent'] = start
        following['coverage_start'] = start
        self.futures.insert(0, prefix)
        return True

    def advance_pair_unlocked(self):
        if not self.states or self.states[0]['state'] != 'completed':
            raise RuntimeError('only the earliest active interval can be advanced')
        state = self.states[0]
        self.inspect(state)
        if self.adopt_checkpoints:
            self.adopt_completed(state)
        self.completed_pairs.append([dict(state)])
        self.states.pop(0)
        self.processes.pop(state['index'], None)
        if not self.futures:
            if self.states:
                raise RuntimeError('active interval state is inconsistent with the future chain')
            self.current = None
            self.write_plan()
            self.write_status('completed')
            report('all intervals completed, adopted in order, and independently inspected')
            return False
        split = self.split_ahead_interval(state)
        self.current = self.futures.pop(0)
        if split:
            if self.current['checkpoint'] != state['checkpoint'] or \
                    self.current['exponent'] != state['saved_exponent']:
                raise RuntimeError('missing prefix does not continue the completed checkpoint')
            self.current['devices'] = state['devices']
            following = self.make_state(self.current)
            self.states.append(following)
            if following['state'] == 'pending':
                used = {device for active in self.states if active['state'] != 'completed'
                        for device in active['devices']}
                requested = list(following['devices'])
                if used.intersection(requested) and not self.overlap_enabled(self.current):
                    free = sorted(set(range(8)) - used)
                    if len(free) < len(requested):
                        raise RuntimeError('insufficient free GPUs for missing-prefix stream')
                    following['devices'] = free[:len(requested)]
                self.current['devices'] = list(following['devices'])
                self.start(following)
        else:
            if not self.states or self.states[0]['checkpoint'] != self.current['checkpoint'] or \
                    self.states[0]['end'] != self.current['end']:
                raise RuntimeError('active interval order differs from the future chain')
            self.current['devices'] = self.states[0]['devices']
            if self.states[0]['state'] == 'pending':
                self.start(self.states[0])
        self.states.sort(key=lambda state: state['order'])
        if self.states[0]['checkpoint'] != self.current['checkpoint'] or \
                self.states[0]['end'] != self.current['end']:
            raise RuntimeError('missing prefix is not the earliest active interval')
        if self.busy_count() > 2:
            raise RuntimeError('work-conserving scheduler exceeded two active streams')
        self.validate_chain()
        self.start_ready(state['devices'])
        self.write_plan()
        self.write_status('running')
        report(f"interval adopted; continuing with {self.current['checkpoint']} and at most two streams")
        return True

    def run(self):
        self.prepare_pair()
        self.write_status('running')
        while True:
            while self.states and self.states[0]['state'] == 'completed':
                if not self.advance_pair():
                    return
            pending = [state for state in self.states if state['state'] != 'completed' and
                       state['index'] in self.processes]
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
            if not self.benchmark_seconds and self.states and self.states[0]['state'] != 'completed':
                if self.update_plan:
                    with locked_plan(self.plan_path):
                        self.merge_external_futures()
                        if self.start_ready():
                            self.write_plan()
                            self.write_status('running')
                elif self.start_ready():
                    self.write_status('running')
            time.sleep(self.poll_interval)


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit('usage: shared_work_conserving.py PLAN [--dry-run]')
    plan_path = Path(sys.argv[1])
    manager = WorkConservingPairManager(json.loads(plan_path.read_text()), plan_path)
    if '--dry-run' in sys.argv:
        initial_states = [manager.make_state(manager.current)]
        if manager.futures:
            initial_states.append(manager.make_state(manager.futures[0]))
        print(json.dumps({'work': str(manager.work), 'binary': str(manager.binary),
                          'current': manager.current, 'future': manager.futures,
                          'benchmark_seconds': manager.benchmark_seconds,
                          'legacy_status': manager.legacy_status,
                          'adopt_checkpoints': manager.adopt_checkpoints,
                          'update_plan': manager.update_plan,
                          'max_active_streams': 2,
                          'initial_checkpoint_states': initial_states,
                          'recorded_scan_origins_validated': True,
                          'pair_completion_required': False,
                          'work_conserving': True}, indent=2))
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
