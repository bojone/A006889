#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description='Prepare an isolated A006889 production work directory.')
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--end', type=int, required=True)
    parser.add_argument('--devices', type=int, default=8)
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--checkpoint-interval', type=int, default=1200000)
    parser.add_argument('--build-dir', type=Path)
    args = parser.parse_args()
    if args.devices < 1 or args.devices > 8 or args.threads < 1 or args.checkpoint_interval < 0:
        raise SystemExit('invalid devices, threads, or checkpoint interval')

    root = Path(__file__).resolve().parent.parent
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / 'scripts/production'))
    from intervals import checkpoint

    source = args.checkpoint.resolve()
    exponent, _ = checkpoint(source)
    if args.end <= exponent:
        raise SystemExit('END must be greater than the checkpoint exponent')
    work = args.work.resolve()
    if work.exists() and any(work.iterdir()):
        raise SystemExit('work directory must be empty')

    build_dir = (args.build_dir or root / 'build').resolve()
    binaries = {}
    for name in ('twozeros', 'twozeros_gpu'):
        binary = build_dir / name
        if not binary.is_file():
            raise SystemExit(f'missing built binary: {binary}; build the CPU and GPU tools first')
        binaries[name] = binary

    work.mkdir(parents=True, exist_ok=True)
    for module in (root / 'scripts/production').glob('*.py'):
        shutil.copyfile(module, work / module.name)
    for name, binary in binaries.items():
        os.symlink(binary, work / name)

    partial = work / 'scan.chk.partial'
    shutil.copyfile(source, partial)
    os.replace(partial, work / 'scan.chk')
    try:
        os.link(work / 'scan.chk', work / 'a21.chk')
    except OSError:
        shutil.copyfile(work / 'scan.chk', work / 'a21.chk')
    plan = {
        'work': str(work),
        'binary': str(work / 'twozeros_gpu'),
        'threads': args.threads,
        'checkpoint_interval': args.checkpoint_interval,
        'poll_interval': 1,
        'sequential': True,
        'streams': [{
            'checkpoint': 'scan.chk',
            'exponent': exponent,
            'end': args.end,
            'devices': list(range(args.devices)),
            'coverage_start': exponent,
        }],
        'future': [],
        'legacy_status': True,
        'adopt_checkpoints': True,
        'update_plan': True,
        'log_prefix': 'shared-interval',
        'status': 'shared-interval-status.json',
    }
    (work / 'interval-audit-plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(f'prepared {work}')
    print('next: cd to this directory and run python3 shared_work_conserving.py interval-audit-plan.json --dry-run')


if __name__ == '__main__':
    main()
