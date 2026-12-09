English | [中文](AUDIT.md)

# Project Review and Revision Record

## Review scope

This review covered the mathematical definition, CPU/GPU sources, build configuration, production scheduling, checkpoint verification, result metadata, original logs, and reproduction scripts. It distinguishes explicitly between:

- mathematical facts that can be recomputed independently;
- the actual execution history demonstrated by original production logs;
- records that describe only a checkpoint, a planned interval, or a historical state.

## Corrections

### 1. Reproduction entry points and problem statement

The formal A006889 definition was added, specifying that $`a(k)`$ is the minimum exponent sought and clarifying decimal-position numbering. `scripts/quickstart.sh` and `scripts/verify_build.py` were added so readers without a GPU can first complete the build, 10 C++ examples, 2 Python examples, and result-metadata checks.

`scripts/checksums.py` was added to update and verify the project-file manifest, avoiding omissions caused by manually maintaining many hashes. Result verification also binds the complete production log, direct-remainder source, and rebuild record through their SHA-256 values; manifest verification detects newly added but unregistered files.

### 2. Startup and recovery robustness

The review found that a metadata-write failure could leave a manager running, and restarting could overwrite old verification records. The launcher now:

- cleans up its own processes on startup, shutdown, and error paths;
- preserves existing production verification metadata rather than resetting it to a minimal state;
- requires an existing boundary audit to match the current binary instead of overwriting it on startup;
- records the manager's exit code and stop time on exit;
- records `state=stopped` and `stop_reason=keyboard_interrupt` for an intentional SIGINT, rather than misclassifying a controlled stop as an abnormal failure;
- checks for missing CPU/GPU binaries before creating a work directory, preventing a partially initialized directory that would block another initialization attempt.

### 3. New-work-directory compatibility

The initial input also initializes the canonical `a21.chk`, preventing the manager from failing to find the canonical checkpoint when adopting the first completed interval. A completely new workflow is allowed to have no old `rescan3-verified-status.json`; existing legacy records are still checked in their original format.

### 4. Missing evidence and inconsistent descriptions

`results/evidence/` was added with complete production-segment logs, interval configuration, validation state, third-checkpoint records, and multiple performance and correctness validation files. `docs/EVIDENCE_EN.md` explains their provenance and limitations, so planned intervals or historical pending states are not mistaken for final coverage proofs.

Actual certificate output files were added instead of relying only on textual claims of success:

- `a21-direct-certificate.log`: actual `true` from the original direct-remainder process;
- `a21-rebuild-certificate.log`: actual `true` after rebuilding the open-source package;
- `a18-python-certificate.log`: actual `True` from the original Python reference implementation;
- `a18-quickstart-certificate.log`: actual output from the one-command 18-zero regression.

The documentation now states explicitly that original large checkpoints and intermediate snapshots are not placed directly in GitHub, while complete production logs and selected original validation records are included with the project.

## Verification performed

- `scripts/quickstart.sh`: build, 10 C++ examples, 2 Python examples, and metadata checks all passed.
- `scripts/quickstart.sh --with-a18`: the full 18-zero direct-remainder certificate returned `true` in 40.6535 seconds.
- `scripts/reproduce_a21_certificate.sh`: after rebuilding from this package, the a21 certificate returned `true` in 1658.65 seconds.
- The original 15 GB candidate checkpoint passed both SHA-256 verification and CPU `inspect`, with identical zero run, position, and context.
- The 18-zero GPU regression hit file was byte-for-byte identical to the original validation file.
- The missing-binary test confirmed that no partial work directory is created.
- The resume scenario confirmed preservation of custom production metadata and boundary audit, a successful third checkpoint, and a controlled-stop state of `stopped`.
- CPU/GPU builds, Python syntax, Shell syntax, JSON, and Markdown mathematical-delimiter checks all passed.

`.github/workflows/ci.yml` provides a one-command CPU-verification configuration for standard Ubuntu. Only equivalent local execution was claimed initially; after publication, the first GitHub-hosted `CPU verification` completed successfully, as shown in the [run record](https://github.com/bojone/A006889/actions/runs/48224354832).

## Reproduction costs and limitations

- `quickstart.sh` is a low-cost verification and does not include the complete a21 certificate; that still takes about 30 minutes and tens of GB of memory.
- The original 15 GB candidate checkpoint is not distributed with the repository. Readers need to provide it only when verifying that particular file; the independent mathematical certificate does not need it.
- Double and third checkpoint inspections are checkpoint-only checks. They do not mean that the CPU independently inspected every exponent in an interval. Contiguous coverage relies on the regression-tested scanner, logs, and scheduling records.
- Historical pending states, recovery records, and old errors in original metadata have not been hidden or rewritten. Judge the result using subsequent logs and independent certificates.
- The original Python reference implementation's 18-zero modular-exponentiation certificate took 3650.140 seconds; the initial 900-second tool timeout did not mean `false`. For routine reproduction, use the C++ direct-remainder version.
- Not all large experimental snapshots and intermediate experiment files are included. The production implementation, key original logs, validation parameters, result hashes, and measurements for rejected approaches are retained.

## Final review additions

- The mathematical-certificate documentation now includes the exponent range, decimal-length preconditions, and remainder decomposition, distinguishing the existence certificate from minimality coverage evidence. Production CUDA and certificate algorithms were not changed to fit the documentation.
- The original production entrypoint and 22 recursive source dependencies were byte-for-byte identical to the original working-directory sources, as was the CPU inspector source. See `results/source-manifest.json` for the hashes. Binary hashes may differ across builds; that is not misreported as a source difference. After a clean build, the CUDA standard was set to C++20 rather than relying on NVCC's extension for structured-binding capture in C++17; production source files were not changed.
- The Python reference previously returned `True` for $`k=0`$ or a negative run length. It now rejects invalid exponents, positions, and lengths without changing any valid mathematical case. The future-checkpoint watcher previously assumed 12 threads and a checkpoint interval of 1200000 steps; it now uses the actual configuration recorded by the launcher, tested with a simulated process command using 7 threads and 99 steps.
- The expanded quick verification covers 10 small certificate cases, 78 decimal-length cases (14 with an independent 100-digit oracle), 2 valid Python input cases, 4 invalid-input cases, and 3 first hits across 301 exact powers. New checks of Chinese/English numbers, formulas, code blocks, paths, and language-switch links also pass.
- A new production GPU test requires no external input: starting at exponent 0, it performs 32 forced backtracks, ends at sample 1344, and exactly checks 1345 exponents. Modular verification, CPU inspection, and the Python reference all pass. The real 18-zero GPU hit was again byte-for-byte identical, with separate logs retained. The final C++20 build no longer emitted the structured-binding capture warning; the 18-zero direct-remainder certificate from a fresh CPU build took 41.6382 seconds.
- The final review reran CPU inspection of the original candidate file and preserved the complete output in `results/a21-cpu-inspection.log`; its SHA-256 was also verified again. Neither certificate source changed. The approximately 30-minute a21 certificate was not rerun in this review, and the existing two certificate outputs are not described as new runs.
- The original evidence index now covers 103 files, adding decimal-length, history-compression, boundary-fix, scheduling, pipeline, and rejected-approach records. `shared-pair-test-data/runtime-candidate-validation.json` is not currently available and is explicitly marked as missing, not fabricated.
- The original `coverage_complete=false` and historical pending state are preserved. Double checkpoint inspection uses independent processes of the same CPU inspector, not two independent implementations. Minimality remains a computational conclusion supported by production scanning, regressions, and interval logs, not a formal independent CPU proof for every exponent. Actual results are recorded in `results/final-review-validation.json`.
