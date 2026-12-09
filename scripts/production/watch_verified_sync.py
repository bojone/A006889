#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from audit_pause import audit_in_progress
from intervals import checkpoint
from plan_updates import locked_plan
from shared16_benchmark import command
from switch_rebalance600 import atomic_document
from verify_checkpoints import active_checkpoint

PRODUCTION = Path('shared600-production.json')
STATUS = Path('shared-interval-status.json')
PRIMARY = Path('verified-status.json')
SECOND = Path('rescan3-verified-status.json')
MANAGER = 'python3 shared_work_conserving.py interval-audit-plan.json'


def read_json(path):
    for attempt in range(12):
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            if attempt == 11:
                raise
            time.sleep(min(0.05 * (attempt + 1), 0.25))


def previous_audit_allowed(document, production, name):
    previous = production.get('previous_checkpoint_pair', {}).get(name, [0, 0])
    if isinstance(previous, dict):
        if 'exponent' not in previous or 'limbs' not in previous:
            return False
        previous = [previous['exponent'], previous['limbs']]
    if not isinstance(previous, (list, tuple)) or len(previous) != 2:
        return False
    return document['exponent'] <= previous[0] and \
        document.get('binary_sha256', document.get('boundary_audit', {}).get('binary_sha256')) == \
            production.get('previous_binary_sha256')


def valid_primary(primary, expected, production):
    if not primary.get('verified') or primary.get('checkpoint') != expected.name:
        return None
    if primary.get('inspection_scope') != 'checkpoint_only' or \
            primary.get('covered_through') != primary.get('exponent', 0):
        raise RuntimeError('primary inspection scope differs')
    saved, limbs = checkpoint(expected)
    if primary['exponent'] > saved or primary['limbs'] > limbs:
        raise RuntimeError('primary verification is ahead of its checkpoint')
    if primary.get('boundary_audit', {}).get('binary_sha256') != production['binary_sha256'] and \
            not previous_audit_allowed(primary, production, expected.name):
        raise RuntimeError('primary audit binary differs')
    return {'exponent': primary['exponent'], 'covered_through': primary['exponent'],
            'inspection_scope': 'checkpoint_only', 'limbs': primary['limbs'],
            'timestamp': primary['timestamp'],
            'independent_inspections': primary.get('independent_inspections_per_checkpoint', 1),
            'auditor': 'verify_checkpoints.py', 'no_candidate_found': True}


def valid_second(second, production, active_prefix=False):
    if not second.get('verified') or second.get('checkpoint') != 'rescan3.chk' or \
            not second.get('no_candidate_found') or \
            second.get('independent_inspections_per_checkpoint') != 2:
        return None
    completed_legacy = second.get('state') == 'completed' and \
        second.get('completed_pair_independently_inspected') is True
    if second.get('state') == 'completed' and not second.get('completed_pair_independently_inspected'):
        raise RuntimeError('second interval completed without its final inspection')
    saved, limbs = checkpoint(Path('rescan3.chk'))
    if completed_legacy and not active_prefix and (second['exponent'], second['limbs']) != (saved, limbs):
        proof = read_json(Path('rescan3-current-checkpoint-validation.json'))
        if proof.get('state') != 'passed' or proof.get('checkpoint') != 'rescan3.chk' or \
                (proof.get('exponent'), proof.get('limbs')) != (saved, limbs) or \
                proof.get('covered_through') != saved or proof.get('inspection_scope') != 'checkpoint_only' or \
                proof.get('independent_inspections_per_checkpoint') != 2 or not proof.get('no_candidate_found') or \
                proof.get('original_record') != str(SECOND) or \
                proof.get('original_record_sha256') != hashlib.sha256(SECOND.read_bytes()).hexdigest() or \
                proof.get('original_verified_exponent') != second['exponent'] or \
                not proof.get('no_active_writer_observed_before_and_after') or \
                not proof.get('advancing_writer_not_inferred') or \
                hashlib.sha256(Path(proof['inspector_binary']).read_bytes()).hexdigest() != \
                    proof.get('inspector_binary_sha256'):
            raise RuntimeError('completed legacy second checkpoint differs from its final inspection')
    if second.get('binary_sha256') != production['binary_sha256'] and \
            not previous_audit_allowed(second, production, 'rescan3.chk') and not completed_legacy:
        raise RuntimeError('second audit binary differs')
    if second['exponent'] > saved or second['limbs'] > limbs or \
            second.get('inspection_scope') != 'checkpoint_only' or \
            second.get('covered_through') != second['exponent']:
        raise RuntimeError('second inspection scope differs')
    return [second['exponent'], second['limbs']]


def sync_once(dry_run=False):
    document = read_json(STATUS)
    production = read_json(PRODUCTION)
    try:
        manager_command = command(production['manager_pid']) if production.get('manager_pid') is not None else ''
    except FileNotFoundError:
        manager_command = ''
    if manager_command != MANAGER:
        if dry_run:
            raise RuntimeError('work-conserving manager identity differs')
        return None
    expected = active_checkpoint(document)
    if expected is None:
        if document.get('phase') != 'completed':
            raise RuntimeError('no active checkpoint in an incomplete interval')
        return True
    primary = valid_primary(read_json(PRIMARY), expected, production)
    second = valid_second(read_json(SECOND), production,
                          active_prefix=document.get('phase') == 'running') if SECOND.exists() else None
    if dry_run:
        print(json.dumps({'active_checkpoint': expected.name,
                          'validated_primary': primary,
                          'validated_second_checkpoint': second,
                          'current_checkpoint': checkpoint(expected),
                          'would_only_synchronize_metadata': True}, indent=2))
        return False
    changed = False
    with locked_plan(PRODUCTION):
        current = read_json(PRODUCTION)
        pair = dict(current.get('latest_checkpoint_pair', {}))
        if primary and primary['exponent'] >= pair.get(expected.name, [0, 0])[0]:
            if pair.get(expected.name) != [primary['exponent'], primary['limbs']]:
                pair[expected.name] = [primary['exponent'], primary['limbs']]
                changed = True
        if second and second[0] >= pair.get('rescan3.chk', [0, 0])[0]:
            if pair.get('rescan3.chk') != second:
                pair['rescan3.chk'] = second
                changed = True
        current['latest_checkpoint_pair'] = pair
        if primary and primary['exponent'] >= current.get(
                'latest_verified_primary_checkpoint', {}).get('exponent', 0):
            if current.get('latest_verified_primary_checkpoint') != primary:
                current['latest_verified_primary_checkpoint'] = primary
                changed = True
        timestamps = [current.get('latest_checkpoint_verified_at', '')]
        if primary:
            timestamps.append(primary['timestamp'])
        if second:
            second_document = read_json(SECOND)
            timestamps.append(second_document['timestamp'])
        latest = max(timestamps)
        if latest != current.get('latest_checkpoint_verified_at'):
            current['latest_checkpoint_verified_at'] = latest
            changed = True
        metadata = (current.get('metadata_sync_watcher_pid'), current.get('metadata_sync_watcher_state'))
        if metadata != (os.getpid(), 'watching'):
            current['metadata_sync_watcher_pid'] = os.getpid()
            current['metadata_sync_watcher_state'] = 'watching'
            changed = True
        if changed:
            current['metadata_sync_watcher'] = 'watch_verified_sync.py'
            atomic_document(PRODUCTION, current)
    return changed


def main():
    if sys.argv[1:] not in ([], ['--dry-run']):
        raise SystemExit('usage: watch_verified_sync.py [--dry-run]')
    if '--dry-run' in sys.argv:
        sync_once(dry_run=True)
        return
    unavailable_since = None
    while True:
        if audit_in_progress():
            unavailable_since = None
            time.sleep(30)
            continue
        changed = sync_once()
        now = time.monotonic()
        if changed is None:
            if unavailable_since is None:
                unavailable_since = now
            elif now - unavailable_since >= 3600:
                raise RuntimeError('work-conserving manager has not returned within 3600 seconds')
        else:
            unavailable_since = None
            if changed:
                print('verified boundaries synchronized', flush=True)
        time.sleep(5 if changed is None else 15)


if __name__ == '__main__':
    main()
