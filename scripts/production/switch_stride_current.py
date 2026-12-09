#!/usr/bin/env python3
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from intervals import checkpoint
from plan_updates import locked_plan
from shared16_benchmark import command, start_time
from switch_rebalance600 import atomic_document
from verify_checkpoints import active_checkpoint
from watch_two_restore import inspect

MANAGER = 'python3 shared_work_conserving.py interval-audit-plan.json'
PLAN = Path('interval-audit-plan.json')
BOUNDARY = Path('boundary-audit-status.json')
RECORD = Path('shared600-production.json')


def safe_command(pid):
    try:
        return command(pid)
    except FileNotFoundError:
        return ''


def link(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        subprocess.run(['cp', '--reflink=auto', source, destination], check=True)


def pingpong_proof(document):
    if not document.get('pingpong_history'):
        return False
    candidates = [measurement for key, measurement in document.get('measurements', {}).items()
                  if key.endswith('candidate')]
    return len(candidates) == 2 and all(
        measurement.get('graph_updates') == 2 and
        measurement.get('pingpong_swaps', 0) * 32 == measurement.get('iterations') and
        1 <= measurement.get('history_sync_copies', 0) <=
        1 + measurement.get('backtracks', 0) + measurement.get('iterations', 0) // (32 * 300000)
        for measurement in candidates)


def evidence(stride):
    gate = json.loads(Path('stride-main-natural-gate.json').read_text())
    pipefilter7 = stride == 64 and gate.get('best_variant') == 'pipefilter7'
    if pipefilter7:
        gate = dict(gate, best_variant='factored')
    manifest_name = 'stride64-pipefilter7-candidates.json' if pipefilter7 else \
                    'stride64-candidates.json' if stride == 64 else 'stride-candidates.json'
    manifest = json.loads(Path(manifest_name).read_text())[str(stride)]
    if stride == 64 and (gate.get('best_stride') != '64' or gate.get('best_variant') != 'factored'):
        raise RuntimeError('stride64 has not been selected by the completed natural gate')
    if stride == 64 and any(gate.get(name + '_followup_eligible')
                            for name in ('shfl', 'pipefilter6', 'pipefilter7')
                            if not pipefilter7 or name != 'pipefilter7'):
        raise RuntimeError('a faster stride64 followup requires full validation before any switch')
    if pipefilter7 and not gate.get('pipefilter7_followup_eligible'):
        raise RuntimeError('pipefilter7 did not beat pingpong in both screening orders')
    raw = stride in (56, 57) and gate.get('best_variant') == 'raw'
    bit = stride == 60 and gate.get('best_variant') == 'bitfilter'
    deferred = stride == 60 and gate.get('best_variant') == 'deferred'
    hybrid = stride == 60 and gate.get('best_variant') == 'hybrid'
    fused = stride in (56, 57, 60) and gate.get('best_variant') == 'fusedfilter'
    relaxed = stride == 60 and gate.get('best_variant') == 'relaxed8'
    fusedinitial = stride == 60 and gate.get('best_variant') == 'fusedinitial'
    fusedprogressive = stride == 60 and gate.get('best_variant') == 'fusedprogressive'
    thirdhistory = stride == 60 and gate.get('best_variant') == 'thirdhistory'
    fourthhistory = stride == 60 and gate.get('best_variant') == 'fourthhistory'
    endpointhistory = stride in (60, 64) and gate.get('best_variant') in ('endpointhistory', 'index32offset', 'batch32index32offset', 'factored')
    index32offset = stride in (60, 64) and gate.get('best_variant') in ('index32offset', 'batch32index32offset', 'factored')
    batch32index32offset = stride in (60, 64) and gate.get('best_variant') in ('batch32index32offset', 'factored')
    factored = stride in (60, 64) and gate.get('best_variant') == 'factored'
    sharedwarp = stride == 60 and gate.get('best_variant') in ('sharedwarp', 'sharedwarp16')
    sharedprefilter16 = stride == 60 and gate.get('best_variant') in ('sharedprefilter16', 'sharedwarp16')
    sharedprefilter = stride == 60 and gate.get('best_variant') in ('sharedprefilter', 'sharedprefilter16', 'sharedwarp', 'sharedwarp16')
    progressive = stride == 60 and gate.get('best_variant') == 'progressive'
    sparse = stride in (60, 64) and gate.get('best_variant') in ('sparsehistory', 'fusedinitial', 'progressive', 'thirdhistory', 'fourthhistory', 'endpointhistory', 'index32offset', 'batch32index32offset', 'factored', 'sharedprefilter', 'sharedprefilter16', 'sharedwarp', 'sharedwarp16', 'fusedprogressive')
    variant = 'raw' if raw else 'bitfilter' if bit else 'deferred' if deferred else 'hybrid' if hybrid else 'fusedfilter' if fused else 'relaxed8' if relaxed else 'fusedinitial' if fusedinitial else 'fusedprogressive' if fusedprogressive else gate.get('best_variant') if sharedprefilter else 'factored' if factored else 'batch32index32offset' if batch32index32offset else 'index32offset' if index32offset else 'endpointhistory' if endpointhistory else 'fourthhistory' if fourthhistory else 'thirdhistory' if thirdhistory else 'progressive' if progressive else 'sparsehistory' if sparse else 'compact'
    prefix = '' if variant == 'compact' else 'bit_' if variant == 'bitfilter' else 'fused_' if variant == 'fusedfilter' else variant + '_'
    binary = Path(manifest[prefix + 'binary']).resolve()
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    if digest != manifest[prefix + 'sha256'] or not os.access(binary, os.X_OK):
        raise RuntimeError('stride candidate binary differs')
    manifest = dict(manifest, candidate_capacity=manifest[prefix + 'candidate_capacity'])
    if gate.get('state') != 'completed_manager_resumed' or not gate.get('manager_resumed') or \
            gate.get('best_stride') != str(stride) or not gate.get('correctness_passed') or \
            not gate.get('real_hit_passed') or ((deferred or hybrid) and not gate.get('tail_correctness_passed')):
        raise RuntimeError('natural-gate evidence is incomplete or selects another stride')
    relaxed_speedup = gate.get('relaxed8_speedup_vs_fused', {})
    if relaxed and (not gate.get('relaxed8_eligible') or
                    any(relaxed_speedup.get(order, 0) <= 1.005 for order in ('forward', 'reverse'))):
        raise RuntimeError('relaxed8 must beat fusedfilter by more than 0.5 percent in both orders')
    fusedinitial_speedup = gate.get('fusedinitial_speedup_vs_boundary', {})
    if fusedinitial and (not gate.get('fusedinitial_eligible') or
                         any(fusedinitial_speedup.get(order, 0) <= 1.005
                             for order in ('forward', 'reverse'))):
        raise RuntimeError('fusedinitial must beat sparse boundary by more than 0.5 percent in both orders')
    progressive_speedup = gate.get('progressive_speedup_vs_boundary', {})
    if progressive and (not gate.get('progressive_eligible') or
                        any(progressive_speedup.get(order, 0) <= 1.005
                            for order in ('forward', 'reverse'))):
        raise RuntimeError('progressive must beat sparse boundary by more than 0.5 percent in both orders')
    sharedprefilter_speedup = gate.get(f'{variant}_speedup_vs_boundary', {})
    if sharedprefilter and (not gate.get(f'{variant}_eligible') or
                            any(sharedprefilter_speedup.get(order, 0) <= 1.005
                                for order in ('forward', 'reverse'))):
        raise RuntimeError('shared prefilter must beat the sparse boundary by more than 0.5 percent in both orders')
    fusedprogressive_speedup = gate.get('fusedprogressive_speedup_vs_boundary', {})
    if fusedprogressive and (not gate.get('fusedprogressive_eligible') or
                             any(fusedprogressive_speedup.get(order, 0) <= 1.005
                                 for order in ('forward', 'reverse'))):
        raise RuntimeError('fusedprogressive must beat the sparse boundary by more than 0.5 percent in both orders')
    thirdhistory_speedup = gate.get('thirdhistory_speedup_vs_boundary', {})
    if thirdhistory and (not gate.get('thirdhistory_eligible') or
                         any(thirdhistory_speedup.get(order, 0) <= 1.005
                             for order in ('forward', 'reverse'))):
        raise RuntimeError('thirdhistory must beat the sparse boundary by more than 0.5 percent in both orders')
    if fourthhistory or endpointhistory:
        key = 'stride64' if stride == 64 else variant
        history_speedup = gate.get(f'{key}_speedup_vs_boundary', {})
        history_selected_speedup = gate.get(f'{key}_speedup_vs_selected_best', {})
        if not gate.get(f'{key}_eligible') or \
                any(history_speedup.get(order, 0) <= 1.005 for order in ('forward', 'reverse')) or \
                any(history_selected_speedup.get(order, 0) <= 1.005 for order in ('forward', 'reverse')):
            raise RuntimeError(f'{variant} must beat the sparse boundary and selected best in both orders')
    if index32offset and not gate.get(f'{variant}_range_validated'):
        raise RuntimeError(f'{variant} index range validation is incomplete')
    if factored and not gate.get('factored_filter_validated'):
        raise RuntimeError('factored filter validation is incomplete')
    if sparse and not gate.get('sparse_model_passed'):
        raise RuntimeError('sparse history model validation is incomplete')
    suffix = '-pipefilter7' if pipefilter7 else '' if variant == 'compact' else '-' + variant
    benchmark_path = Path(f'stride{stride}-benchmark{suffix}/validation.json')
    small_path = Path(f'stride{stride}-test-data{suffix}/validation.json')
    special = 'pipefilter7' if pipefilter7 else 'deferred' if deferred else 'hybrid' if hybrid else 'fusedinitial' if fusedinitial else 'fusedprogressive' if fusedprogressive else variant if sharedprefilter else 'factored' if factored else 'batch32index32offset' if batch32index32offset else 'index32offset' if index32offset else 'endpointhistory' if endpointhistory else 'fourthhistory' if fourthhistory else 'thirdhistory' if thirdhistory else 'progressive' if progressive else 'sparsehistory' if sparse else ''
    build_variant = 'fusedprogressive' if fusedprogressive else variant if sharedprefilter else 'factored' if factored else 'batch32index32offset' if batch32index32offset else 'index32offset' if index32offset else 'endpointhistory' if endpointhistory else 'fourthhistory' if fourthhistory else 'thirdhistory' if thirdhistory else 'progressive' if progressive else 'sparsebatch24' if sparse and not fusedinitial else special
    hit_path = Path(f'stride{stride}-step-test-data{"-" + special if special else ""}/validation.json')
    build_path = Path('stride64-pipefilter7-a18-test-build.json' if pipefilter7 else
                      'stride64-a18-test-build.json' if stride == 64 else
                      f'stride{stride}{"-" + build_variant if build_variant else ""}-a18-test-build.json')
    benchmark = json.loads(benchmark_path.read_text())
    small = json.loads(small_path.read_text())
    hit = json.loads(hit_path.read_text())
    build = json.loads(build_path.read_text())
    production = json.loads(RECORD.read_text())
    if benchmark.get('state') != 'measured' or benchmark.get('normalized_exponent_speedup', 0) <= 1.005 or \
            any(value <= 1.005 for value in benchmark.get('speedup_by_order', {}).values()) or \
            benchmark.get('candidate_binary_sha256') != digest or \
            benchmark.get('reference_binary_sha256') != production['binary_sha256'] or \
            benchmark.get('candidate_capacity') != manifest['candidate_capacity'] or \
            benchmark.get('independent_inspections_per_checkpoint') != 2 or \
            not benchmark.get('benchmark_source_preserved'):
        raise RuntimeError('stride benchmark evidence is incomplete')
    if small.get('state') != 'passed' or not small.get('cpu_checkpoint_byte_identical') or \
            not small.get('forced_backtrack_byte_identical') or \
            small.get('independent_inspections_per_checkpoint') != 2 or \
            small.get('candidate_binary_sha256') != digest or small.get('stride') != stride or \
            (manifest.get('pingpong_history') and
             (small.get('delay_test_binary_sha256') != manifest['factored_delay_sha256'] or
              small.get('rebalance_interval') != manifest['factored_delay_rebalance_interval'] or
              len(small.get('cases', [])) != 6 or
              any(not case['candidate'].get('pingpong_protocol_checked') or
                  case['candidate'].get('graph_updates') != 2 or
                  case['candidate'].get('pingpong_swaps', 0) * 32 !=
                      case['candidate'].get('iterations') or
                  not 1 <= case['candidate'].get('history_sync_copies', 0) <=
                      1 + case['candidate'].get('backtracks', 0) +
                      case['candidate'].get('iterations', 0) // small['rebalance_interval']
                  for case in small['cases']))):
        raise RuntimeError('stride small-scale correctness evidence is incomplete')
    if hit.get('state') != 'passed' or hit.get('target') != 18 or hit.get('stride') != stride or \
            hit.get('batch_step_count', 16) != build.get('batch_steps', 16) or \
            not hit.get(f"all_{build.get('batch_steps', 16)}_batch_steps_found") or \
            not hit.get('all_hit_files_byte_identical') or \
            not hit.get('cpu_certificate') or hit.get('candidate_capacity') != 1 << 28 or \
            hit.get('candidate_binary_sha256') != build['candidate_binary_sha256'] or \
            (sparse and not build.get('final_full_store_fix')) or \
            (sparse and (not build.get('filtered_candidates_enabled') or
                         not build.get('sparse_history_active') or
                         not build.get('boundary_only_history') or
                         not hit.get('sparse_history_active') or
                         not hit.get('boundary_only_history')) or
            ((fusedinitial or fusedprogressive or sharedprefilter16) and
                               (not build.get('fused_initial_history') or
                                not hit.get('fused_initial_history'))) or \
            ((progressive or thirdhistory or fourthhistory or endpointhistory or fusedprogressive or sharedprefilter) and
                              (not build.get('progressive_filter') or
                               not hit.get('progressive_filter'))) or \
            (thirdhistory and (not build.get('third_history') or
                               not hit.get('third_history'))) or \
            (fourthhistory and (not build.get('fourth_history') or
                                not hit.get('fourth_history'))) or \
            (endpointhistory and (not build.get('endpoint_history') or
                                  not hit.get('endpoint_history'))) or \
            (index32offset and (not build.get('candidate_index32') or
                                not build.get('offset_relative_indices') or
                                not hit.get('candidate_index32') or
                                not hit.get('offset_relative_indices'))) or \
            (factored and ((stride != 64 and (not build.get('factored_filter') or
                                               not build.get('precomputed_factor_tables') or
                                               not build.get('synchronous_factor_copies'))) or
                           not hit.get('factored_filter') or
                           not hit.get('precomputed_factor_tables') or
                           not hit.get('synchronous_factor_copies'))) or \
            (sharedprefilter and (not build.get('shared_group_prefilter') or
                                  not hit.get('shared_group_prefilter'))) or \
            (sharedwarp and (not build.get('warp_local_prefilter') or
                             not hit.get('warp_local_prefilter'))) or \
            (pipefilter7 and (not build.get('pipelined_filter') or
                              not hit.get('pipelined_filter')))):
        raise RuntimeError('stride real-hit evidence is incomplete')
    current_path = Path(f'stride{stride}-benchmark{suffix}-current-scale/validation.json')
    current = json.loads(current_path.read_text())
    final = gate.get('final_checkpoint')
    if current.get('state') != 'measured' or current.get('stride') != stride or \
            not final or len(final) != 2 or current.get('source') != gate.get('scanner_checkpoint') or \
            current.get('source_exponent') != final[0] or \
            current.get('source_size_bytes') != 24 + 4 * final[1] or \
            current.get('normalized_exponent_speedup', 0) <= 1.005 or \
            any(current.get('speedup_by_order', {}).get(order, 0) <= 1.005
                for order in ('forward', 'reverse')) or \
            current.get('candidate_binary_sha256') != digest or \
            current.get('reference_binary_sha256') != production['binary_sha256'] or \
            current.get('candidate_capacity') != manifest['candidate_capacity'] or \
            current.get('independent_inspections_per_checkpoint') != 2 or \
            not current.get('manager_stopped_for_natural_gate') or \
            not current.get('benchmark_source_preserved'):
        raise RuntimeError('current-scale benchmark evidence is incomplete')
    if manifest.get('pingpong_history') and (not pingpong_proof(benchmark) or not pingpong_proof(current)):
        raise RuntimeError('pingpong protocol evidence is incomplete')
    proofs = [benchmark_path, small_path, hit_path, current_path]
    if stride == 64:
        comparison_path = Path('stride64-pipefilter7-current-scale-comparison.json' if pipefilter7 else
                               'stride64-current-scale-comparison.json')
        comparison = json.loads(comparison_path.read_text())
        baselines = {'sparse', 'selected_best', 'pingpong'} if pipefilter7 else {'sparse', 'selected_best'}
        if comparison.get('state') != 'passed' or comparison.get('stride') != 64 or \
                comparison.get('variant') != ('pipefilter7' if pipefilter7 else 'factored') or \
                comparison.get('source') != current['source'] or \
                comparison.get('source_exponent') != final[0] or \
                comparison.get('candidate_binary_sha256') != digest or \
                comparison.get('selected_baseline') != gate.get('stride64_selected_baseline') or \
                comparison.get('bidirectional_speedup_threshold_exclusive') != 1.005 or \
                comparison.get('production_modified') or \
                set(comparison.get('speedup_by_baseline', {})) != baselines:
            raise RuntimeError('stride64 current-scale comparison evidence is incomplete')
        for label in baselines:
            record = comparison['benchmarks'][label]
            path = Path(record['path'])
            original_path = Path(record['original_path'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256'] or \
                    hashlib.sha256(original_path.read_bytes()).hexdigest() != record['original_sha256']:
                raise RuntimeError('stride64 current-scale baseline identity differs')
            baseline = json.loads(path.read_text())
            original = json.loads(original_path.read_text())
            speedups = comparison['speedup_by_baseline'][label]
            if baseline.get('state') != 'measured' or baseline.get('source') != current['source'] or \
                    baseline.get('source_exponent') != final[0] or \
                    baseline.get('reference_binary_sha256') != production['binary_sha256'] or \
                    baseline.get('candidate_binary_sha256') != original.get('candidate_binary_sha256') or \
                    baseline.get('independent_inspections_per_checkpoint') != 2 or \
                    not baseline.get('benchmark_source_preserved') or \
                    any(speedups.get(order, 0) <= 1.005 or
                        abs(speedups[order] - current['measurements'][f'{order}-candidate']['exponents_per_second'] /
                            baseline['measurements'][f'{order}-candidate']['exponents_per_second']) > 1e-12
                        for order in ('forward', 'reverse')):
                raise RuntimeError(f'stride64 does not beat {label} at current scale')
            proofs.append(path)
        proofs.append(comparison_path)
    if sparse:
        batch_steps = 32 if batch32index32offset else 16 if fusedinitial or fusedprogressive or sharedprefilter16 else 24
        model_path = Path('stride64-pipefilter7-validation.json' if pipefilter7 else
                          'stride64-validation.json') if stride == 64 else Path(
                          f'sparse-{variant}-validation.json' if sharedprefilter else
                          'sparse-fusedprogressive-validation.json' if fusedprogressive else
                          'sparse-factored-validation.json' if factored else
                          'sparse-batch32-index32offset-validation.json' if batch32index32offset else
                          'sparse-index32offset-validation.json' if index32offset else
                          'sparse-endpointhistory-validation.json' if endpointhistory else
                          'sparse-fourthhistory-validation.json' if fourthhistory else
                          'sparse-thirdhistory-validation.json' if thirdhistory else
                          'sparse-progressive-validation.json' if progressive else
                          'sparse-boundary-fusedinitial-validation.json' if fusedinitial
                          else 'sparse-batch24-validation.json')
        model_document = json.loads(model_path.read_text())
        model = model_document['model']
        required_model = {'injected_groups': 18432, 'baseline_groups': 32,
                          'injected_candidate_windows': 12960882, 'baseline_candidate_windows': 22486,
                          'candidate_windows_total': 12983368, 'injected_exact_hits': 86163,
                          'maximum_current_shift': 2048, 'prefix_window_width': 72} if stride == 64 else {
                          'injected_groups': 17280, 'baseline_groups': 32,
                          'injected_candidate_windows': 12114432, 'baseline_candidate_windows': 22432,
                          'candidate_windows_total': 12136864, 'injected_exact_hits': 97402,
                          'maximum_current_shift': 1920, 'prefix_window_width': 74} if batch_steps == 32 else {
                          'injected_groups': 8640, 'baseline_groups': 16,
                          'injected_candidate_windows': 5918508, 'baseline_candidate_windows': 10960,
                          'candidate_windows_total': 5929468, 'injected_exact_hits': 48814,
                          'maximum_current_shift': 960} if batch_steps == 16 else {
                          'injected_groups': 12960, 'baseline_groups': 24,
                          'injected_candidate_windows': 8981784, 'baseline_candidate_windows': 16632,
                          'candidate_windows_total': 8998416, 'injected_exact_hits': 73166,
                          'maximum_current_shift': 1440}
        required_model.update(window_mismatches=0, group_prefilter_mismatches=0,
                              exact_result_mismatches=0, fallbacks=0, gpu_executed=False)
        if batch_steps in (24, 32) and model.get('batch_steps') != batch_steps:
            raise RuntimeError(f'sparse batch-{batch_steps} model evidence differs')
        if model_document.get('state') != 'cpu_model_and_static_validation_passed_gpu_pending' or \
                model_document['candidate']['binary_sha256'] != digest or \
                (factored and model_document['candidate'].get('prefix_width') != (72 if stride == 64 else 67)) or \
                (stride == 64 and (not model_document['candidate'].get('progressive64_enabled') or
                                   not model_document['candidate'].get('pingpong_history') or
                                   model_document['candidate'].get('graph_slots') != 2 or
                                   not model_document['candidate'].get('adaptive_prefix_guard1') or
                                   not model_document['candidate'].get('adaptive_prefix_guard2') or
                                   not model_document['candidate'].get('factor_digits_fixedpoint24') or
                                   model_document['candidate'].get('factor_digits_verified_shifts') != 4096)) or \
                any(model.get(key) != value for key, value in required_model.items()) or \
                hashlib.sha256(Path(model['binary']).read_bytes()).hexdigest() != model['binary_sha256'] or \
                any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
                    for path, expected in model_document['sources'].items()) or \
                not model_document['static_validation'].get('boundary_coverage_complete') or \
                (pipefilter7 and (not model_document['candidate'].get('pipelined_filter') or
                                  not model_document['static_validation'].get('pipelined_filter'))):
            raise RuntimeError('sparse boundary model validation is incomplete')
        proofs.append(model_path)
        if stride == 64:
            host = model_document['host_validation']
            required_host = {'cases': 18464, 'injected_hits': 18432, 'baseline_cases': 32,
                             'candidates': 12983368, 'hits': 86163, 'fallbacks': 0,
                             'progressive_fallbacks': 0, 'result_hash': 8855060567699358084,
                             'filter_seconds': 36.691784648999949, 'address_sanitizer_passed': True,
                             'leak_check_passed': True, 'gpu_executed': False}
            log_tokens = dict(token.split('=', 1) for token in
                              Path(model['validation_log']).read_text().split() if '=' in token)
            deployment_path = Path('stride64-pipefilter7-deployment.json' if pipefilter7 else
                                   'stride64-deployment.json')
            deployment = json.loads(deployment_path.read_text())
            boundary = model_document['late_step_validation']
            required_late = {'state': 'passed', 'injected_groups': 72, 'candidate_windows': 50544,
                             'hits': 273, 'fallbacks': 0, 'mismatches': 0,
                             'late_steps': [60, 61, 62, 63], 'initial_shifts': [18, 2048],
                             'gpu_executed': False}
            if not deployment.get('pingpong_history') or deployment.get('graph_slots') != 2 or \
                    (pipefilter7 and not deployment.get('pipelined_filter')) or \
                    any(boundary.get(key) != value for key, value in required_late.items()) or \
                    any(hashlib.sha256(Path(boundary[key]).read_bytes()).hexdigest() != boundary[key + '_sha256']
                        for key in ('binary', 'source', 'test_log')) or \
                    any(host.get(key) != value for key, value in required_host.items()) or \
                    log_tokens.get('result_hash') != str(host['result_hash']) or \
                    float(log_tokens.get('filter_seconds', 'nan')) != host['filter_seconds'] or \
                    any(hashlib.sha256(Path(host[key]).read_bytes()).hexdigest() != host[key + '_sha256']
                        for key in ('binary', 'test_log', 'asan_log')) or \
                    hashlib.sha256(Path(model['validation_log']).read_bytes()).hexdigest() != \
                        model['validation_log_sha256'] or \
                    deployment.get('model_validation_sha256') != hashlib.sha256(model_path.read_bytes()).hexdigest() or \
                    deployment.get('candidate_binary_sha256') != digest or \
                    deployment.get('source_hashes', {}).get(manifest_name) != \
                        hashlib.sha256(Path(manifest_name).read_bytes()).hexdigest() or \
                    any(deployment.get(key + '_sha256') != hashlib.sha256(Path(deployment[key]).read_bytes()).hexdigest()
                        for key in ('device_build', 'graph_build', 'a18_build')):
                raise RuntimeError('stride64 host or deployment evidence is incomplete')
            proofs.append(deployment_path)
        if sharedprefilter:
            host_path = Path(f'sparse-{variant}-host-validation.json')
            host = json.loads(host_path.read_text())
            layout = host.get('layout_test', {})
            full = host.get('full_graph_filter', {})
            benchmark = model_document.get('host_benchmark', {})
            if host.get('state') != 'host_layout_and_full_filter_validated_gpu_pending' or \
                    host.get('candidate', {}).get('binary_sha256') != digest or \
                    host.get('candidate', {}).get('batch_steps') != batch_steps or \
                    model_document.get('host_graph_filter', {}).get('validation_sha256') != \
                    hashlib.sha256(host_path.read_bytes()).hexdigest() or \
                    layout.get('positions') != 409088 or layout.get('hits') != 459 or \
                    layout.get('injected_hits') != 86 or not layout.get('original_group_filter_equivalent') or \
                    not layout.get('independent_decimal_oracle') or not layout.get('address_sanitizer_passed') or \
                    layout.get('gpu_executed') or \
                    layout.get('source_sha256') != hashlib.sha256(Path(layout['source']).read_bytes()).hexdigest() or \
                    hashlib.sha256(Path(layout['binary']).read_bytes()).hexdigest() != layout['binary_sha256'] or \
                    full.get('cases') != batch_steps * 540 + batch_steps or \
                    full.get('injected_hits') != batch_steps * 540 or \
                    full.get('baseline_cases') != batch_steps or \
                    full.get('candidates') != (35933 if batch_steps == 24 else 23948) or \
                    not full.get('address_sanitizer_passed') or full.get('gpu_executed') or \
                    any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
                        for path, expected in host.get('sources', {}).items()) or \
                    any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
                        for path, expected in host.get('full_graph_filter_sources', {}).items()) or \
                    benchmark.get('candidate_windows') != (8998416 if batch_steps == 24 else 5929468) or \
                    benchmark.get('hits') != (73166 if batch_steps == 24 else 48814) or \
                    benchmark.get('result_hash') != (9926823374305207741 if batch_steps == 24 else 2237389370934486557) or \
                    (sharedwarp and (layout.get('warp_checks') != 409600 or
                                      layout.get('boundary_kept') != 102400 or
                                      not host.get('warp_local_prefilter') or
                                      host.get('additional_block_syncs') != 0)) or \
                    benchmark.get('gpu_throughput_measured') or \
                    hashlib.sha256(Path(benchmark['binary']).read_bytes()).hexdigest() != benchmark['binary_sha256']:
                raise RuntimeError('shared prefilter host validation is incomplete')
            proofs.append(host_path)
        device_path = Path('stride64-pipefilter7-device-validation.json' if pipefilter7 else
                           'stride64-device-validation.json') if stride == 64 else Path(
                           f'sparse-{variant}-device-validation.json' if sharedprefilter else
                           'sparse-fusedprogressive-device-validation.json' if fusedprogressive else
                           'sparse-factored-device-validation.json' if factored else
                           'sparse-batch32-index32offset-device-validation.json' if batch32index32offset else
                           'sparse-index32offset-device-validation.json' if index32offset else
                           'sparse-endpointhistory-device-validation.json' if endpointhistory else
                           'sparse-fourthhistory-device-validation.json' if fourthhistory else
                           'sparse-thirdhistory-device-validation.json' if thirdhistory else
                           'sparse-progressive-device-validation.json' if progressive else
                           'sparse-fusedinitial-device-validation.json' if fusedinitial
                           else 'sparse-batch24-device-validation.json')
        build_path = Path('stride64-pipefilter7-compact-device-test-build.json' if pipefilter7 else
                          'stride64-compact-device-test-build.json') if stride == 64 else Path(
                          f'sparse-{variant}-compact-device-test-build.json' if sharedprefilter else
                          'sparse-fusedprogressive-compact-device-test-build.json' if fusedprogressive else
                          'sparse-factored-compact-device-test-build.json' if factored else
                          'sparse-batch32-index32offset-compact-device-test-build.json' if batch32index32offset else
                          'sparse-index32offset-compact-device-test-build.json' if index32offset else
                          'sparse-endpointhistory-compact-device-test-build.json' if endpointhistory else
                          'sparse-fourthhistory-compact-device-test-build.json' if fourthhistory else
                          'sparse-thirdhistory-compact-device-test-build.json' if thirdhistory else
                          'sparse-progressive-compact-device-test-build.json' if progressive else
                          'sparse-fusedinitial-compact-device-test-build.json' if fusedinitial
                          else 'sparse-batch24-compact-device-test-build.json')
        wrapper_path = Path('sparse_fusedinitial_device_test.py' if fusedinitial or fusedprogressive or sharedprefilter16
                            else 'sparse_history_device_test.py')
        device = json.loads(device_path.read_text())
        sparse_build = json.loads(build_path.read_text())
        required = {'state': 'passed', 'gpu_executed': True, 'physical_layout': True,
                    'cases': batch_steps * 9 * stride + batch_steps,
                    'injected_hits': batch_steps * 9 * stride, 'missed_injected_hits': 0,
                    'baseline_cases': batch_steps, 'baseline_false_hits': 0, 'fallbacks': 0,
                    'top_cases': 8 if batch_steps == 32 else 4 if batch_steps == 16 else 6,
                    'boundary_cases': 216 if batch_steps == 32 else 108 if batch_steps == 16 else 162,
                    'out_of_range_rejected': True,
                    'candidate_filtered_path_active': True, 'a18_filtered_path_used': False,
                    'buffer_mapping_cases': batch_steps, 'sparse_initial_preserved': True,
                    'boundary_only_history': True,
                    'production_modified': False, 'target': 21, 'stride': stride}
        if batch_steps in (24, 32) and device.get('batch_steps') != batch_steps:
            raise RuntimeError(f'sparse batch-{batch_steps} device evidence differs')
        if pipefilter7:
            required['pipelined_filter'] = True
        if batch_steps == 16:
            required['fused_initial_history'] = True
        else:
            required['carry_guard_rejection_cases'] = 1
        if any(device.get(key) != value for key, value in required.items()) or \
                device.get('candidate_binary_sha256') != digest or \
                device.get('build_sha256') != hashlib.sha256(build_path.read_bytes()).hexdigest() or \
                device.get('binary_sha256') != sparse_build['binary_sha256'] or \
                device.get('source_sha256') != sparse_build['source_sha256'] or \
                device.get('sources') != sparse_build['sources'] or \
                device.get('wrapper_sha256') != hashlib.sha256(wrapper_path.read_bytes()).hexdigest():
            raise RuntimeError('sparse device validation is incomplete')
        if hashlib.sha256(Path(sparse_build['binary']).read_bytes()).hexdigest() != \
                device['binary_sha256'] or \
                hashlib.sha256(Path(sparse_build['source']).read_bytes()).hexdigest() != \
                device['source_sha256'] or \
                any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
                    for path, expected in device['sources'].items()):
            raise RuntimeError('sparse device validation inputs differ')
        graph_path = Path('stride64-pipefilter7-graph-device-test-build.json' if pipefilter7 else
                          'stride64-graph-device-test-build.json' if stride == 64 else
                          'sparse-graph-filter-device-test-build.json')
        graph_build = json.loads(graph_path.read_text())
        graph_key = 'pipefilter7' if pipefilter7 else 'stride64' if stride == 64 else variant if sharedprefilter else \
                    'factored' if factored else 'batch32index32offset' if batch32index32offset else \
                    'index32offset' if index32offset else 'endpointhistory' if endpointhistory else \
                    'fourthhistory' if fourthhistory else 'thirdhistory' if thirdhistory else \
                    'progressive' if progressive else 'fusedprogressive' if fusedprogressive else str(batch_steps)
        graph_variant = graph_build['variants'][graph_key]
        graph_source = graph_variant.get('source', graph_build['source'])
        graph_sources = graph_variant.get('sources', graph_build.get('sources', {}))
        graph = device.get('graph_filter', {})
        graph_required = {'state': 'passed', 'gpu_executed': True, 'full_graph_filter': True,
                          'batch_steps': batch_steps, 'cases': graph_variant['cases'],
                          'injected_hits': graph_variant['injected_hits'], 'missed_injected_hits': 0,
                          'baseline_cases': batch_steps, 'baseline_false_hits': 0, 'fallbacks': 0,
                          'candidates': graph_variant['candidates'], 'physical_layout': True,
                          'physical_tail_padding': True, 'candidate_filtered_path_active': True,
                          'a18_filtered_path_used': False, 'production_modified': False}
        if any(graph.get(key) != value for key, value in graph_required.items()) or \
                (stride == 64 and graph.get('stride') != 64) or \
                graph.get('candidate_binary_sha256') != digest or \
                graph.get('build_sha256') != hashlib.sha256(graph_path.read_bytes()).hexdigest() or \
                graph.get('binary_sha256') != graph_variant['binary_sha256'] or \
                graph.get('source_sha256') != graph_variant.get('source_sha256', graph_build['source_sha256']) or \
                graph.get('sources') != graph_sources or \
                graph.get('test_wrapper_sha256') != hashlib.sha256(
                    Path('sparse_graph_device_test.py').read_bytes()).hexdigest():
            raise RuntimeError('full graph-filter device evidence is incomplete')
        if hashlib.sha256(Path(graph_variant['binary']).read_bytes()).hexdigest() != \
                graph['binary_sha256'] or \
                hashlib.sha256(Path(graph_source).read_bytes()).hexdigest() != \
                graph['source_sha256'] or \
                any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected
                    for path, expected in graph['sources'].items()):
            raise RuntimeError('full graph-filter device inputs differ')
        proofs.extend([device_path, graph_path])
    return manifest, binary, digest, proofs


def current_identity():
    production = json.loads(RECORD.read_text())
    manager = production['manager_pid']
    if command(manager) != MANAGER:
        raise RuntimeError('production manager identity differs')
    status = json.loads(Path('shared-interval-status.json').read_text())
    if status.get('phase') != 'running':
        raise RuntimeError('production is not running')
    running = [item for item in status['streams'] if item.get('state') == 'running']
    if len(running) != 2:
        raise RuntimeError(f'expected two production streams: {len(running)}')
    states = {}
    for item in running:
        name = item['checkpoint']
        expected = (production['binary'] + f' scan {name} --end {item["end"]} '
                    f'--threads 12 --checkpoint-interval 1200000 --devices {len(item["devices"])}')
        if command(item['pid']) != expected or Path(name + '.found').exists():
            raise RuntimeError(f'production scanner identity or candidate state differs: {name}')
        states[name] = item
    primary = active_checkpoint(status).name
    return production, manager, states, primary


def wait_for_verified(states, primary, timeout=1800):
    started = time.monotonic()
    while True:
        actual = {name: checkpoint(Path(name)) for name in states}
        main = json.loads(Path('verified-status.json').read_text())
        main_ready = main.get('verified') and main.get('checkpoint') == primary and \
            main.get('independent_inspections_per_checkpoint') == 2 and \
            (main.get('exponent'), main.get('limbs')) == actual[primary] and \
            main.get('inspection_scope') == 'checkpoint_only' and \
            main.get('covered_through') == actual[primary][0] and \
            main.get('boundary_audit', {}).get('binary_sha256') == \
                json.loads(RECORD.read_text())['binary_sha256']
        other_ready = True
        future = json.loads(Path('future-checkpoints-verified-status.json').read_text())
        for name, item in states.items():
            if name == primary:
                continue
            key = f'{name}:{item["end"]}:{item["coverage_start"]}'
            record = future.get('records', {}).get(key, {})
            if (record.get('exponent'), record.get('limbs')) != actual[name] or \
                    not record.get('verified') or record.get('independent_inspections_per_checkpoint') != 2 or \
                    record.get('inspection_scope') != 'checkpoint_only' or \
                    record.get('covered_through') != actual[name][0] or \
                    not record.get('no_candidate_found') or \
                    record.get('binary_sha256') != json.loads(RECORD.read_text())['binary_sha256'] or \
                    record.get('scanner_pid') != item['pid']:
                other_ready = False
        if main_ready and other_ready:
            return actual
        if time.monotonic() - started > timeout:
            raise RuntimeError('no newly verified checkpoint pair arrived')
        time.sleep(5)


def restore_original(error, manager, states, backups, before_exec=None):
    deadline = time.monotonic() + 900
    while safe_command(manager) or any(safe_command(item['pid']) for item in states.values()):
        if time.monotonic() > deadline:
            raise RuntimeError('production did not stop before restoration')
        time.sleep(1)
    for path, backup in zip((PLAN, BOUNDARY, RECORD), backups[:3]):
        if backup.exists():
            with locked_plan(path):
                atomic_document(path, json.loads(backup.read_text()))
    record = json.loads(RECORD.read_text())
    record.update(manager_pid=os.getpid(), diagnostic_probe_error=str(error),
                  restart_reason='stride switch failed; restored previous production')
    atomic_document(RECORD, record)
    if before_exec is not None:
        before_exec()
    os.execvp('python3', ['python3', 'shared_work_conserving.py', str(PLAN)])


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ('48', '49', '50', '51', '52', '56', '57', '59', '60', '64') or \
            sys.argv[2] not in ('--dry-run', '--apply'):
        raise SystemExit('usage: switch_stride_current.py STRIDE --dry-run | --apply')
    stride = int(sys.argv[1])
    manifest, binary, digest, proofs = evidence(stride)
    gate = json.loads(Path('stride-main-natural-gate.json').read_text())
    variant = gate['best_variant']
    deferred = stride == 60 and variant == 'deferred'
    hybrid = stride == 60 and variant == 'hybrid'
    fusedinitial = stride == 60 and variant == 'fusedinitial'
    fusedprogressive = stride == 60 and variant == 'fusedprogressive'
    progressive = stride == 60 and variant == 'progressive'
    thirdhistory = stride == 60 and variant == 'thirdhistory'
    fourthhistory = stride == 60 and variant == 'fourthhistory'
    pipefilter7 = stride == 64 and variant == 'pipefilter7'
    endpointhistory = stride in (60, 64) and variant in ('endpointhistory', 'index32offset', 'batch32index32offset', 'factored', 'pipefilter7')
    index32offset = stride in (60, 64) and variant in ('index32offset', 'batch32index32offset', 'factored', 'pipefilter7')
    batch32index32offset = stride in (60, 64) and variant in ('batch32index32offset', 'factored', 'pipefilter7')
    factored = stride in (60, 64) and variant in ('factored', 'pipefilter7')
    sharedprefilter16 = stride == 60 and variant in ('sharedprefilter16', 'sharedwarp16')
    sharedprefilter = stride == 60 and variant in ('sharedprefilter', 'sharedprefilter16', 'sharedwarp', 'sharedwarp16')
    sharedwarp = stride == 60 and variant in ('sharedwarp', 'sharedwarp16')
    sparse = stride in (60, 64) and variant in ('sparsehistory', 'fusedinitial', 'progressive', 'thirdhistory', 'fourthhistory', 'endpointhistory', 'index32offset', 'batch32index32offset', 'factored', 'pipefilter7', 'sharedprefilter', 'sharedprefilter16', 'sharedwarp', 'sharedwarp16', 'fusedprogressive')
    production, manager, states, primary = current_identity()
    result = Path(f'stride{stride}-current-switch.json')
    backups = [Path(f'interval-audit-plan-pre-stride{stride}.json'),
               Path(f'boundary-audit-status-pre-stride{stride}.json'),
               Path(f'shared600-production-pre-stride{stride}.json'),
               Path(f'a21-pre-stride{stride}.chk')]
    backups += [Path(name.replace('.chk', f'-pre-stride{stride}.chk')) for name in states]
    for path in [result, *backups]:
        if path.exists():
            raise RuntimeError(f'switch output already exists: {path}')
    if '--dry-run' in sys.argv:
        print(json.dumps({'ready': True, 'stride': stride, 'manager_pid': manager,
                          'children': {name: item['pid'] for name, item in states.items()},
                          'primary': primary, 'binary': str(binary), 'binary_sha256': digest,
                          'candidate_capacity': manifest['candidate_capacity'],
                          'proofs': [str(path) for path in proofs],
                          'would_preserve_future_intervals_and_4plus4': True,
                          'would_restore_previous_binary_on_failure': True,
                          'would_modify_production': False}, indent=2))
        return
    stopped = False
    candidate_found = False
    try:
        original = wait_for_verified(states, primary)
        os.kill(manager, signal.SIGTERM)
        stopped = True
        deadline = time.monotonic() + 900
        while safe_command(manager) or any(safe_command(item['pid']) for item in states.values()):
            if time.monotonic() > deadline:
                raise RuntimeError('production did not stop for stride switch')
            time.sleep(1)
        stopped_pair = {name: checkpoint(Path(name)) for name in states}
        for path, backup in zip((PLAN, BOUNDARY, RECORD), backups[:3]):
            shutil.copyfile(path, backup)
        link('a21.chk', backups[3])
        for (name, item), backup in zip(states.items(), backups[4:]):
            link(name, backup)
        for name in states:
            if stopped_pair[name][0] < original[name][0] or \
                    (stopped_pair[name][0] - original[name][0]) % 42:
                raise RuntimeError(f'checkpoint moved backwards or off the old stride: {name}')
        saved = {name: inspect(name) for name in states}
        with locked_plan(PLAN):
            plan = json.loads(PLAN.read_text())
            if Path(plan['binary']) != Path(production['binary']):
                raise RuntimeError('production plan binary changed outside the switch')
            plan['binary'] = str(binary)
            atomic_document(PLAN, plan)
        metadata = {'stride': stride, 'candidate_capacity': manifest['candidate_capacity'],
                    'pingpong_history': manifest.get('pingpong_history', False),
                    'graph_slots': manifest.get('graph_slots', 1),
                    'batch_steps': 32 if batch32index32offset else 16 if fusedinitial or fusedprogressive or sharedprefilter16 else 24 if sparse else None,
                    'expanded_odd_history': stride >= 51 and not deferred, 'graph_filter42': False,
                    'graph_prefilter_stride': None if stride in (56, 57, 59, 60, 64) else stride,
                    'filtered_candidates': stride in (56, 57, 59, 60, 64) and gate.get('best_variant') != 'raw',
                    'deferred_candidates': deferred, 'hybrid_candidates': hybrid,
                    'sparse_history': sparse, 'fused_initial_history': fusedinitial or fusedprogressive or sharedprefilter16,
                    'progressive_filter': progressive or thirdhistory or fourthhistory or endpointhistory or fusedprogressive or sharedprefilter,
                    'third_history': thirdhistory, 'fourth_history': fourthhistory,
                    'endpoint_history': endpointhistory,
                    'candidate_index32': index32offset, 'offset_relative_indices': index32offset,
                    'candidate_index_bytes': 4 if index32offset else 8,
                    'factored_filter': factored, 'precomputed_factor_tables': factored,
                    'synchronous_factor_copies': factored, 'pipelined_filter': pipefilter7,
                    'shared_group_prefilter': sharedprefilter,
                    'warp_local_prefilter': sharedwarp,
                    'stride_validation': [str(path) for path in proofs]}
        boundary = json.loads(BOUNDARY.read_text())
        boundary.update(binary=str(binary), binary_sha256=digest, **metadata)
        atomic_document(BOUNDARY, boundary)
        with locked_plan(RECORD):
            record = json.loads(RECORD.read_text())
            record.update(state='starting', manager_pid=os.getpid(), previous_manager_pid=manager,
                          previous_checkpoint=saved[primary], previous_binary=production['binary'],
                          previous_binary_sha256=production['binary_sha256'],
                          previous_checkpoint_pair=stopped_pair, binary=str(binary),
                          binary_sha256=digest, previous_stride=42,
                          first_checkpoint_targets={name: min(saved[name][0] + 1200000 * stride,
                                                             item['end'])
                                                    for name, item in states.items()},
                          first_checkpoint_pending=True,
                          restart_reason=f'adopt stride {stride} after natural-gate validation',
                          diagnostic_probe_error=None,
                          timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                          **metadata)
            atomic_document(RECORD, record)
        subprocess.run(['python3', 'shared_work_conserving.py', str(PLAN), '--dry-run'],
                       check=True, capture_output=True)
        atomic_document(result, {'state': 'switching', 'stride': stride,
                                 'manager_pid': os.getpid(), 'graceful_stop_pair': stopped_pair,
                                 'proofs': [str(path) for path in proofs],
                                 'first_checkpoint_pending': True})
        os.execvp('python3', ['python3', 'shared_work_conserving.py', str(PLAN)])
    except BaseException as error:
        for name in states:
            if Path(name + '.found').exists():
                candidate_found = True
        if stopped and not candidate_found:
            restore_original(error, manager, states, backups)
        if candidate_found:
            print('production remains stopped for candidate certificate verification', flush=True)
        raise


if __name__ == '__main__':
    main()
