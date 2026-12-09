#!/usr/bin/env python3
import argparse
import hashlib
import os
from pathlib import Path


def entries(root):
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if 'build' in relative.parts or '.git' in relative.parts or '__pycache__' in relative.parts:
            continue
        if relative == Path('results/SHA256SUMS') or path.suffix == '.pyc':
            continue
        yield relative, path


def main():
    parser = argparse.ArgumentParser(description='Update or verify the project checksum manifest.')
    parser.add_argument('action', choices=('update', 'verify'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    manifest = root / 'results/SHA256SUMS'
    if args.action == 'update':
        lines = [f'{hashlib.sha256(path.read_bytes()).hexdigest()} {relative}'
                 for relative, path in entries(root)]
        temporary = manifest.with_suffix('.tmp')
        temporary.write_text('\n'.join(lines) + '\n')
        os.replace(temporary, manifest)
        print('checksums_updated', len(lines))
        return
    expected = {Path(relative): expected_hash for expected_hash, relative in
                (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    actual = {relative for relative, _ in entries(root)}
    if set(expected) != actual:
        raise RuntimeError(f'manifest entries differ: missing={sorted(actual - set(expected))}, stale={sorted(set(expected) - actual)}')
    for relative, expected_hash in expected.items():
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f'missing file: {relative}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError(f'checksum mismatch: {relative}')
    print('sha256_manifest_ok', len(expected))


if __name__ == '__main__':
    main()
