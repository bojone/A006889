#!/usr/bin/env python3
import argparse
from decimal import Decimal, getcontext
import hashlib
import json
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(16 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def certificate_log(root, record):
    path = root / record['log']
    text = path.read_text()
    require(sha256(path) == record['log_sha256'], f'certificate log hash differs: {path}')
    match = re.search(r'certificate evaluated in ([0-9.]+) s\s+true\s*$', text)
    require(match is not None, f'certificate log lacks a successful result: {path}')
    require(float(match.group(1)) == record['evaluated_seconds'],
            f'certificate duration differs: {path}')


def main():
    parser = argparse.ArgumentParser(description='Verify the compact A006889 result evidence.')
    parser.add_argument('--checkpoint', type=Path, help='optional original 15 GB candidate checkpoint')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    document = json.loads((root / 'results/a21-validation.json').read_text())
    require(document['state'] == 'validated', 'unexpected result state')
    require(document['a21_confirmed'] is True, 'candidate is not marked as confirmed')
    require(document['a21'] == 113074005823, 'unexpected exponent')
    candidate = document['candidate']
    require(candidate['exponent'] == document['a21'], 'candidate exponent differs')
    require(candidate['run_length'] == 21, 'candidate run length differs')
    certificate = document['direct_remainder_certificate']
    require(certificate['result'] == 'true' and certificate['exit_code'] == 0,
            'direct certificate did not succeed')
    require(document['previous_verified_checkpoint']['exponent'] < document['a21'],
            'previous checkpoint is not before the candidate')

    context = candidate['context_high_to_low']
    prefix, suffix, middle = context[:12], context[-12:], context[12:-12]
    require(prefix == '304109684485' and suffix == '243660648211', 'hit context differs')
    require(middle == '0' * 21 and prefix[-1] != '0' and suffix[0] != '0',
            'zero run or its nonzero neighbors differ')
    getcontext().prec = 70
    digits = int(Decimal(document['a21']) * Decimal(2).ln() / Decimal(10).ln()) + 1
    checkpoint_metadata = document['candidate_checkpoint']
    require(digits == checkpoint_metadata['digits'] == 34038667483, 'decimal length differs')
    require(candidate['zero_position'] + candidate['run_length'] <= digits,
            'zero run is outside the decimal representation')
    require(checkpoint_metadata['size_bytes'] == 24 + 4 * checkpoint_metadata['limbs'],
            'checkpoint size and limb count differ')
    require(checkpoint_metadata['limbs'] == (digits + 8) // 9, 'checkpoint limb count differs')

    found = (f"FOUND exponent={document['a21']} zero_position={candidate['zero_position']} "
             f"run_length=21 context_high_to_low={context}")
    hit_log = (root / 'results/a21-hit.log').read_text()
    require(found in hit_log, 'compact hit log lacks the exact hit')
    require('./twozeros certificate 113074005823 24190120868 21' in hit_log,
            'compact hit log lacks the certificate command')
    production_path = root / 'results/evidence/shared-interval-0.log'
    production = document['production']
    require(sha256(production_path) == production['log_sha256'], 'production log hash differs')
    production_lines = production_path.read_text().splitlines()
    found_lines = [index for index, line in enumerate(production_lines, 1) if 'FOUND exponent=' in line]
    require(production['found_records'] == len(found_lines) == 1,
            'production hit count is not exactly one')
    require(found in production_lines and production['found_log_lines'] == [len(production_lines) - 1,
                                                                              len(production_lines)],
            'the production hit is not the final reported candidate')
    status = json.loads((root / 'results/evidence/shared-interval-status.json').read_text())
    require(status['phase'] == production['phase'] == 'candidate', 'production did not stop at the candidate')
    require(status['candidate']['found_file'] == checkpoint_metadata['path'], 'candidate file identity differs')
    require(production['automatic_restart_allowed'] is False, 'automatic restart was not disabled')

    previous = document['previous_verified_checkpoint']
    verified = json.loads((root / 'results/evidence/verified-status.json').read_text())
    require(verified['inspection_scope'] == 'checkpoint_only', 'checkpoint inspection scope differs')
    require((verified['exponent'], verified['limbs']) == (previous['exponent'], previous['limbs']),
            'previous checkpoint identity differs')
    require(verified['independent_inspections_per_checkpoint'] == 2, 'double inspection is missing')
    third_records = []
    for line in (root / 'results/evidence/watch_third_checkpoint.log').read_text().splitlines():
        if line.startswith('{"state": "checkpoint_independently_reconfirmed"'):
            third_records.append(json.loads(line))
    require(third_records, 'no third-checkpoint inspection record')
    third = third_records[-1]
    require((third['exponent'], third['limbs']) == (previous['exponent'], previous['limbs']),
            'third inspection does not match the preceding checkpoint')
    require(third['timestamp'] == previous['third_inspection_timestamp'] and
            third['additional_independent_inspection'] is True and third['no_candidate_found'] is True,
            'third inspection metadata differs')
    require(verified['coverage_complete'] is False and
            document['evidence_scope']['certificate_alone_proves_minimality'] is False,
            'historical coverage limitations must remain explicit')

    inspection = document['post_packaging_inspection']
    inspection_path = root / inspection['log']
    inspection_log = inspection_path.read_text()
    require(sha256(inspection_path) == inspection['log_sha256'], 'CPU inspection log hash differs')
    require(found in inspection_log and inspection['exit_code'] == 0, 'CPU inspection did not reproduce the hit')
    require(f"exponent={document['a21']} limbs={checkpoint_metadata['limbs']} digits={digits}" in inspection_log,
            'CPU inspection header differs')
    certificate_log(root, certificate)

    rebuild = json.loads((root / 'results/reproduction-validation.json').read_text())
    require(rebuild['state'] == 'passed' and rebuild['result'] == 'true', 'rebuild certificate failed')
    source_hash = certificate['source_sha256']
    require(rebuild['packaged_source_sha256'] == source_hash, 'rebuild source identity differs')
    require(sha256(root / 'src/twozeros_direct.cpp') == source_hash, 'direct-certificate source changed')
    require(rebuild['packaged_source_matches_original'] is True, 'original certificate source is not preserved')
    certificate_log(root, rebuild)
    workflow = json.loads((root / 'results/workflow-validation.json').read_text())
    require(rebuild['packaged_production_gpu_binary_sha256'] == workflow['third_checkpoint']['binary_sha256'],
            'workflow and packaged GPU identities differ')

    regression = json.loads((root / 'results/a18-validation.json').read_text())
    expected18 = (f"FOUND exponent={regression['exponent']} zero_position={regression['zero_position']} "
                  f"run_length=18 context_high_to_low=953926361813000000000000000000538532502922")
    require((regression['exponent'], regression['zero_position'], regression['run_length']) ==
            (4627233991, 7346572, 18), '18-zero reference parameters differ')
    require(expected18 in (root / regression['log']).read_text(), 'original 18-zero log differs')
    final = regression['final_regression']
    final_log = root / final['log']
    require(sha256(final_log) == final['log_sha256'] and expected18 in final_log.read_text(),
            'final 18-zero regression log differs')
    require(final['hit_file_byte_identical_to_original'] is True, '18-zero hit file differs')
    manifest = json.loads((root / 'results/source-manifest.json').read_text())
    require(sha256(root / manifest['packaged_a18_regression']['source']) ==
            manifest['packaged_a18_regression']['source_sha256'], '18-zero source identity differs')
    original_production = manifest['original_production']
    comparison = original_production['source_comparison']
    source_files = original_production['source_files_sha256']
    require(comparison['files_compared'] == len(source_files) == 22 and comparison['byte_identical'] is True,
            'production source comparison is incomplete')
    for name, expected_hash in source_files.items():
        require(sha256(root / name) == expected_hash, f'production source identity differs: {name}')
    cpu = manifest['original_cpu_verifier']
    require(cpu['packaged_source_matches_original'] is True and
            sha256(root / cpu['packaged_source']) == cpu['packaged_source_sha256'],
            'CPU verifier source identity differs')

    small = json.loads((root / 'results/small-gpu-validation.json').read_text())
    require(small['state'] == 'passed' and small['final_exponent'] == 1344 and
            small['forced_backtracks'] == 32 and small['exact_reference_exponents_checked'] == 1345,
            'small GPU regression metadata differs')
    small_log = root / small['log']
    require(sha256(small_log) == small['log_sha256'], 'small GPU regression log hash differs')
    require('small_gpu_verification_passed exponent=1344 backtracks=32 exact_exponents=1345' in
            small_log.read_text(), 'small GPU regression did not complete')

    evidence = json.loads((root / 'results/evidence/manifest.json').read_text())
    require(evidence['copies_byte_identical'] is True, 'evidence copies are not byte-identical')
    recorded = evidence['files']
    require(len(recorded) == evidence['file_count'], 'evidence manifest count differs')
    for name, entry in recorded.items():
        path = root / 'results/evidence' / name
        require(path.stat().st_size == entry['size_bytes'], f'evidence size differs: {name}')
        require(sha256(path) == entry['sha256'], f'evidence hash differs: {name}')

    if args.checkpoint:
        require(args.checkpoint.stat().st_size == checkpoint_metadata['size_bytes'],
                'original checkpoint size differs')
        require(sha256(args.checkpoint) == checkpoint_metadata['sha256'], 'original checkpoint hash differs')
        print('result metadata and original checkpoint hash verified')
    else:
        print('compact result metadata verified; no large checkpoint was read')


if __name__ == '__main__':
    main()
