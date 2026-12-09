#!/usr/bin/env python3
import json
import os
import re
import subprocess
import time
from pathlib import Path

from intervals import checkpoint

INTERVAL_STATUS = Path('shared-interval-status.json' if Path('shared-interval-status.json').exists()
                       else 'interval-status.json')
STATUS = Path('verified-status.json')


def read_status():
    deadline = time.monotonic() + 30
    reported = False
    while True:
        try:
            return json.loads(INTERVAL_STATUS.read_text())
        except (OSError, json.JSONDecodeError) as error:
            if time.monotonic() >= deadline:
                raise
            if not reported:
                print(f'transient interval-status read error; retrying: {error}', flush=True)
                reported = True
            time.sleep(0.2)


def active_checkpoint(document):
    if document.get('candidate'):
        print('candidate reported; certificate verification required', flush=True)
        raise SystemExit(2)
    active = [state for state in document['streams'] if state.get('state') != 'completed']
    if active:
        state = min(active, key=lambda state: (state['order'], state['saved_exponent']))
    elif document['streams']:
        state = max(document['streams'], key=lambda state: state['saved_exponent'])
    else:
        return None
    path = Path(state['checkpoint'])
    if Path(str(path) + '.found').exists():
        print('candidate reported; certificate verification required', flush=True)
        raise SystemExit(2)
    return path


def verified_exponent(path):
    expected = checkpoint(path)
    inspections = 0
    for attempt in range(3):
        before = checkpoint(path)
        result = subprocess.run(['./twozeros', 'inspect', str(path), '21'],
                                text=True, capture_output=True)
        print(result.stdout, end='', flush=True)
        print(result.stderr, end='', flush=True)
        text = result.stdout + result.stderr
        if 'FOUND exponent=' in text:
            print('candidate reported; certificate verification required', flush=True)
            raise SystemExit(2)
        match = re.search(r'exponent=(\d+) limbs=(\d+)', text)
        if result.returncode == 0 and match:
            inspected = tuple(map(int, match.groups()))
            if inspected != before or before != expected:
                print('checkpoint changed during inspection; retaining the last verified bound', flush=True)
                return None
            inspections += 1
            if inspections < 2:
                continue
            exponent, limbs = inspected
            document = {
                'checkpoint': str(path),
                'exponent': exponent,
                'inspected_exponent': exponent,
                'covered_through': exponent,
                'inspection_scope': 'checkpoint_only',
                'limbs': limbs,
                'verified': True,
                'independent_inspections_per_checkpoint': inspections,
                'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            }
            audit_path = Path('boundary-audit-status.json')
            if audit_path.exists():
                audit = json.loads(audit_path.read_text())
                document['boundary_audit'] = audit
                document['coverage_complete'] = not audit.get('pending', False)
            else:
                document['coverage_complete'] = True
            temporary = STATUS.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(document, indent=2) + '\n')
            os.replace(temporary, STATUS)
            print(f'independently inspected checkpoint exponent {exponent} twice; '
                  'no subsequent exponent claimed', flush=True)
            return exponent
        if attempt < 2:
            print('independent inspection did not complete; retrying', flush=True)
            time.sleep(0.25 * (attempt + 1))
    raise RuntimeError('independent checkpoint inspection failed three times')


def main():
    last = None
    current_path = None
    current_phase = None
    while True:
        document = read_status()
        phase = document.get('phase')
        if phase != current_phase:
            print(f'interval phase: {phase}', flush=True)
            current_phase = phase
        path = active_checkpoint(document)
        if path != current_path:
            print(f'tracking checkpoint: {path}', flush=True)
            current_path = path
        if path is not None:
            exponent, _ = checkpoint(path)
            key = (str(path), exponent)
            if key != last:
                verified = verified_exponent(path)
                if verified is not None:
                    last = (str(path), verified)
        time.sleep(5)


if __name__ == '__main__':
    main()
