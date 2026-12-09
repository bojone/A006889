English | [中文](EVIDENCE.md)

# Evidence Index and Reading Guide

This project provides two kinds of evidence: mathematical certificates that can be recomputed independently, and original logs and metadata recording the actual computation. They serve different purposes and should not replace one another.

## 1. Recompute the certificate first

If you only want to confirm the result without reviewing months of work, start with:

```bash
./scripts/quickstart.sh
./scripts/reproduce_a21_certificate.sh
```

The first command verifies the build, small examples, reference implementation, documentation, and evidence metadata. The second directly computes the exact integer certificate for a21 and should return `true`. It requires no original checkpoint, so readers need not trust the repository's logs. The certificate independently establishes the target zero run at the candidate; minimality also depends on production-scan coverage evidence.

## 2. Hit and original files

- `results/a21-validation.json`: candidate parameters, CPU inspection, direct-remainder certificate, original-file hash, and coverage note.
- `results/a21-hit.log`: key production logs immediately before and at the hit.
- `results/a21-cpu-inspection.log`: complete CPU output from rereading the original candidate checkpoint during the final review, not a string copied from the GPU hit line.
- `results/reproduction-validation.json`: the result of rebuilding this open-source package and recomputing the a21 certificate.
- `results/a21-direct-certificate.log`: actual output from the original direct-remainder process, including `certificate evaluated in 1821.38 s` and `true`.
- `results/a21-rebuild-certificate.log`: actual output after rebuilding from the open-source package, including `certificate evaluated in 1658.65 s` and `true`.
- `results/a18-python-certificate.log` and `results/a18-quickstart-certificate.log`: actual output from the Python reference implementation and the one-command 18-zero verification.
- `results/a18-validation.json`: the 18-zero regression, capacity configuration, byte-for-byte comparison, and Python reference certificate.
- `results/a18-regression.log` and `results/a18-final-regression.log`: two real GPU hits and their final review output.
- `results/workflow-validation.json`: small-scale scheduling, metadata synchronization, and the third-checkpoint result.
- `results/small-gpu-validation.json` and `results/small-gpu-regression.log`: a production-scanner run requiring no large input, with 32 forced backtracks, modular verification, and exact reference checks of 1345 exponents.
- `results/final-quickstart.log` and `results/final-small-gpu-regression.log`: actual output from the fresh CPU build, complete 18-zero certificate, and C++20 GPU build.
- `results/final-review-validation.json`: actual checks and results from the final review, without describing unexecuted work as completed.

The original candidate checkpoint is about 15 GB and is not included in the repository. If you have the original file, you can verify both its SHA-256 and its actual digits; see the [reproduction guide](REPRODUCE_EN.md) for commands.

## 3. Original production logs and state

The following original records are preserved unchanged under `results/evidence/`:

- `shared-interval-0.log`: about 3 MB of production-segment logs, including periodic exponents, throughput, rebalancing, modular verification, checkpoints, and the final hit. The last periodic sample before the hit was `113072540792`, followed by the report for `113074005823`.
- `shared-interval-1.log`: an earlier execution/review segment ending at `105812650616`. It is not the current mainline position and must not be used as a substitute for `shared-interval-0.log`.
- `shared-interval-status.json`: the final `candidate` state, showing that production stopped automatic switching after the hit.
- `interval-audit-plan.json`: the original interval plan. Future ranges in this file are planned work, not completed coverage.
- `verified-status.json` and `boundary-audit-status.json`: metadata used by the verifier at the time, including historical `pending` states. They are not a final independent proof of the complete coverage range.
- `shared600-production.json`: production runtime metadata, including optimization records, recovery records, and historical error fields. Retaining these fields supports auditing; it does not mean every intermediate state was a success.
- `watch_third_checkpoint.log`: the third independent-inspection record. Its early portion contains a logging error that was later fixed; successful subsequent checkpoint inspections were not affected by that historical error.
- `watch_verified_sync.log`: synchronization records for verified boundaries.

“Unedited” means that the included log files were not abridged to make the project look better; it does not mean that output from every process throughout the research effort was preserved. `shared-interval-0.log` interleaves experiments and production progress: it contains the decimal-length error at exponent `48085008250`, device-memory allocation failures, and a modular-verification failure near `100064792288` in an occupancy8 trial. After the latter event, execution restarted from `100039359104` and rescanned with 6 blocks per SM. Do not interpret every experimental segment as one uninterrupted successful run of the final configuration.

In particular, `verified-status.json` retains `coverage_complete=false`, while `boundary-audit-status.json` retains the historical `state=running` and `pending=true`. These original fields have not been changed to `true`, and they cannot serve as a coverage proof by themselves. The double and third inspections run the same CPU inspector in independent processes, not two distinct inspector implementations. The distinct computational routes are the standard modular-exponentiation and direct-remainder certificates.

Absolute paths, PIDs, and historical binary hashes in the original files are retained for provenance, not as ready-to-run configuration for a new machine. Use `make_production_plan.py` and `start_production.py` for a new workflow.

## 4. Correctness and performance review records

- `occupancy7-repro.log` and `occupancy7-repro-validation.json`: a rerun sample of the final kernel configuration and its record.
- `occupancy7-a18-validation.json`: a known 18-zero hit validation for the final kernel.
- `warpcarryAudit-validation.json`: segment-by-segment checks and byte-identical results for ranges associated with the carry fix.
- `earlycarry-model-validation.json`: an exact CPU big-integer model check of the final chunk.
- `decimal_digits_test.cpp`, `decimal-fix-crossing.log`, and `decimal-fix-a18.log`: original decimal-length tests, boundary-crossing scan, and real-hit record. An independently buildable version is included as `src/decimal_digits_test.cpp`.
- `odd-short-candidate-validation.json`, `odd-short-reverse-validation.json`, and `odd-short-real-hit-validation.json`: forward/reverse timing and a real hit for odd-history compression.
- `compactodd-validation.json`, `compactthird-validation.json`, and the corresponding partition and a18 files: history compression and device-partition checks.
- `precandidate-validation.json`, `precandidate-a18-validation.json`, and the forward/reverse partition7 records: checks of the precomputed-candidate path and a real hit.
- `graphfilter42-candidate-validation.json` and `graphfilter42-prefilter-validation.json`: candidate and prefilter checks for 42-step graph filtering.
- `zero-lengths-candidate-validation.json` and the reverse, device, and a18 records: result checks for the zero-copy length table.
- `device-rebalance-validation.json`, `device-rebalance-step-test-data/validation.json`, and `full8-validation.json`: validation of device rebalancing, individual batch steps, and scheduling across all 8 GPUs.
- `asyncsave-test-data/validation.json`, `asyncsave-step-test-data/validation.json`, `saveoverlap-test-data/validation.json`, `peerpipe-final-forced-validation.json`, and `alwayspipe-test-data/validation.json`: asynchronous saving, pipelining, forced backtracking, and per-step batch checks.
- `work-conserving-test-data/`, `work-conserving-gap-test-data/`, `work-conserving-nested-gap-test-data/`, and `work-conserving-active-gap-test-data/`: scheduler tests for ordered adoption, gap filling, device pools, and recovery scenarios.

Each of these files covers only its declared test scope. They must not be interpreted as an independent CPU proof for every production exponent. For source identity, see `results/source-manifest.json`: the production entrypoint and 22 recursive source dependencies, as well as the CPU inspector source, were byte-for-byte identical to the original working-directory sources. This establishes source identity, not identical binary hashes across different builds.

## 5. Original records for rejected approaches

`results/evidence/` also contains:

- `stride48O7Screen-validation.json`;
- `group8Micro-validation.json`;
- `doublebufferScreen-validation.json` and `doublebufferReverse-validation.json`;
- `third60-sustained-validation.json`;
- `noprepassScreen-validation.json`: disabling the prepass gave a speed ratio of `0.8858582807546541`, a decrease of about 11.4%;
- `dualtileScreenR3-validation.json`, `regtail1Screen-validation.json`, `peeltail1Screen-validation.json`, and `prepass6Screen-validation.json`;
- `peelcarryScreen-validation.json`, `peelcarryReverseCheck-validation.json`, and `early-online-review-validation.json`;
- `base18-static-validation.json`, `fp64-static-validation.json`, and `batch-unroll-static-validation.json`.

These files support the measurements and rejection decisions in the performance documentation. The base18, FP64, and BATCH-unrolling records are static or model evaluations, not full production GPU timing runs; the documentation does not present them as measured scan speedups.

## 6. Evidence manifest and integrity checks

`results/evidence/manifest.json` records the relative source path, size, and SHA-256 of 103 original files, all compared byte for byte with the current original working directory. The manifest is a generated index, not a historical record. `shared-pair-test-data/runtime-candidate-validation.json`, referenced by the original metadata, is not currently available. It is explicitly listed in `unavailable_references`; no new test has been presented as a substitute or fabricated replacement.

Run:

```bash
python3 scripts/verify_result.py
python3 scripts/checksums.py verify
```

The first command checks key logs, candidate parameters, certificate outputs, saved-point verification, production sources, and small-scale regressions. The second checks the SHA-256 of project sources, documentation, logs, and result files. Original evidence files were copied without editing away historical errors or warnings. When interpreting a historical field, consider its timestamp, subsequent logs, and the independent certificate rather than relying on an isolated `state` value.
