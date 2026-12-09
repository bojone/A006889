English | [中文](README.md)

# Original Evidence Files

This directory contains original logs, configurations, and validation metadata copied from the actual computation working directory. Historical content has not been edited or deleted. `manifest.json` records the relative source path, size, and SHA-256 of 103 original files. It is an index generated while preparing the project, not a historical execution record. `graphfilter42-prefilter-validation.json` is an unchanged renamed copy of `graphfilter42-prefilter-test-data/validation.json`; this source is also identified in the manifest.

Scripts and project paths below are relative to the repository root, not to this evidence subdirectory.

## Suggested Reading Order

1. Read `../a21-validation.json` and `../reproduction-validation.json` first to establish the hit and its independent certificate.
2. Examine the production progress, modular checks, saved points, and hit in `shared-interval-0.log`.
3. Use `shared-interval-status.json`, `verified-status.json`, and `watch_third_checkpoint.log` together to understand the saved-point verification.
4. When reviewing performance or a fix, read the corresponding validation JSON and use `manifest.json` to locate its original source.
5. Use `python3 scripts/verify_result.py` to check key logs, certificate outputs, saved-point verification, and the evidence manifest; then check the entire project with `python3 scripts/checksums.py verify`.

## Important Limitations

- Absolute paths, PIDs, and binary locations recorded here belong to the original execution environment. Do not copy them directly as the configuration for a new machine.
- Future intervals in `interval-audit-plan.json` are plans, not completed scans.
- `verified-status.json` and `shared600-production.json` contain historical state and recovery information. They must not be interpreted as an independent CPU proof for every exponent.
- `verified-status.json` retains `coverage_complete=false`, while `boundary-audit-status.json` retains the historical `state=running` and `pending=true`. These fields must not be rewritten as a clean coverage certificate.
- The double and third inspections run the same CPU inspector in independent processes, not two different implementations. The independent mathematical certificate is a separate kind of evidence.
- `shared-interval-1.log` is an earlier run segment, not the current position of the main run.
- `shared-interval-0.log` also contains experimental errors, out-of-memory events, rollbacks, and restarts. It is not a single error-free log using only the final configuration; read it together with the subsequent rescanning and validation records.
- `watch_third_checkpoint.log` retains an early output error and the subsequent successful verification. Historical records were not removed to make the project look cleaner.
- `shared-pair-test-data/runtime-candidate-validation.json` is referenced by the original metadata but is not currently available. It is listed in `unavailable_references` in `manifest.json`; no new test has been presented as a substitute or fabricated replacement.

For the full explanation, see `docs/EVIDENCE_EN.md` in the project root; for revisions, see `docs/AUDIT_EN.md`.
