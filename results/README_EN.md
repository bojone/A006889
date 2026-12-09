English | [中文](README.md)

# Guide to the Result Files

## Core Evidence

Original production logs, configurations, and verification records are preserved separately in `evidence/`. Start with `docs/EVIDENCE_EN.md`. These original files document the actual computation; they are not configurations to execute unchanged on a new machine. See `docs/AUDIT_EN.md` for the project review and revision record. Project-relative paths in this document are relative to the repository root.

- `a21-validation.json`: the candidate exponent, its position, zero-run length, CPU inspection, direct-remainder certificate, file hash, and coverage limitations.
- `a21-hit.log`: key production log entries around the hit, including the last periodic report and the only production hit.
- `a21-cpu-inspection.log`: complete CPU inspection output from rereading the original candidate file during the final review.
- `a18-regression.log` and `a18-final-regression.log`: two real 18-zero GPU hit logs produced using the open-source build.
- `a18-validation.json`: regression capacity, actual candidate count, and byte-for-byte comparison results.
- `workflow-validation.json`: results from the small-scale manager run, metadata synchronization, and third verification.
- `reproduction-validation.json`: the actual a21 certificate result obtained by rebuilding and running the code from this open-source package.
- `a21-direct-certificate.log`: actual output from the original direct-remainder certificate.
- `a21-rebuild-certificate.log`: actual certificate output after rebuilding the open-source package.
- `a18-python-certificate.log` and `a18-quickstart-certificate.log`: actual output from the Python reference certificate and one-command regression.
- `small-gpu-validation.json` and `small-gpu-regression.log`: a production GPU test requiring no large input, with forced backtracking records and an exact reference check.
- `final-quickstart.log` and `final-small-gpu-regression.log`: actual output from the fresh CPU build, complete 18-zero certificate, and C++20 GPU build.
- `final-review-validation.json`: actual checks, source identities, and new validation results from the final review.
- `source-manifest.json`: hashes and comparison records for the original production binary, certificate source, and 22 production source dependencies.
- `hardware.json`: GPU, CPU, memory, and software versions.
- `timing.json`: elapsed times for the overall effort, local production samples, and certificates, with the different timing scopes distinguished.
- `evidence/manifest.json`: source paths, sizes, and SHA-256 hashes for 103 original evidence files. This generated index is not a historical execution record.
- `SHA256SUMS`: integrity hashes for the project's source code, scripts, documentation, and result files.

## Why the Large Checkpoint Is Not Included

The original candidate checkpoint is `15128296684` bytes, far beyond GitHub's ordinary file-size limit, so it is not suitable for direct inclusion in the repository. Its SHA-256 is:

```text
ce59ecb53eaa596213ac450356ce0de2e40ac632b1e7a6863c2dc947b0848b5f
```

There are three independent ways to use the repository:

1. Read the compact results and hit log.
2. Use `scripts/verify_result.py` to verify the metadata or, if you hold the original file, its SHA-256.
3. Use `scripts/reproduce_a21_certificate.sh` to recompute the mathematical certificate from the exponent, position, and zero-run length; the original checkpoint is not required.

To inspect the actual numbers when the original file is available, run:

```bash
./scripts/inspect_checkpoint.sh /path/to/convert100.chk.found 21
```

## Coverage

The double check and third verification of saved points are checkpoint-only checks. They do not mean that an independent CPU calculation recomputed every exponent in the interval. These checks run the same CPU inspector in independent processes, not two different inspector implementations. The distinct computational routes are the standard modular-exponentiation and direct-remainder mathematical certificates.

Interval coverage is established from the production scan and scheduling logs; reserved future intervals do not count as completed. The mathematical certificate independently establishes the zero run at the candidate, but does not independently establish minimality. The original `coverage_complete=false` in `verified-status.json` and the historical pending state have not been rewritten as success and must not be treated as a clean coverage certificate.

The verified saved point immediately before the hit was `113057723864`, and the candidate was `113074005823`. The result files preserve this distinction so that a saved point, the live scan position, and verified coverage are not conflated.

## Small-Scale GPU Regression

The production scanner can also be exercised without a large input; see the [reproduction guide](../docs/REPRODUCE_EN.md) for the command. Starting from exponent 0, the script uses one GPU and forces backtracking in every batch, with a requested ending exponent of 1000. Each batch has 16 steps of 42 exponents, so the final sample is exponent 1344. The log records 32 backtracks, GPU modular verification, and CPU inspection. Python independently checks every exponent from 0 through 1344 and finds no 21-zero run. Ending at 1344 follows from the batch granularity, not an unintended extension of the search.

## 18-Zero Regression

The 18-zero input, approximately 619 MB, is also not distributed with the repository. If you have that input, `scripts/reproduce_a18_gpu.sh` reruns the real GPU search and hit. Hit files from both regressions have been compared byte for byte with the original validation file and are identical.
