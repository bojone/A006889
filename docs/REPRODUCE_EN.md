English | [中文](REPRODUCE.md)

# Reproduction Guide

## 1. Dependencies

The validated environment is Ubuntu 22.04.5, g++ 11.4, CMake 3.22.1, OpenMP 4.5, GMP `libgmp.so.10`, and Python 3.12. CUDA builds use CUDA 12.8.93 with `sm_90` as the target architecture. CPU tools use C++17, while CUDA targets use C++20 for the pipeline lambdas' structured-binding captures. For compatibility with CMake 3.22, the CUDA dialect is set explicitly with the `-std=c++20` compile option.

The CPU sources declare the required GMP C interfaces directly, so the current environment needs only the GMP runtime library, not GMP headers. CMake also looks for the versioned `libgmp.so.10`, accommodating systems without the `libgmp.so` development symlink.

Unless otherwise noted, the following commands are run from the project root, and paths are relative to that directory.

## 2. Quick verification and CPU build

The recommended first step is a single command:

```bash
./scripts/quickstart.sh
```

It builds the CPU tools and checks 10 standard/direct-remainder examples, 78 decimal-length cases, 2 Python reference cases, 4 Python invalid-input cases, and 3 small-range first hits in Python. It also checks result metadata, Chinese/English documentation alignment, and scheduler configuration. 14 decimal boundary cases are independently checked using Python `Decimal` at 100-digit precision, and the small-range search examines 301 exact powers. No GPU or large checkpoint is required. To run the complete 18-zero direct-remainder certificate as well, use:

```bash
./scripts/quickstart.sh --with-a18
```

The project also provides `.github/workflows/ci.yml`, which runs the same quick verification on a standard Ubuntu environment. Large GPU scans and the full a21 certificate are not run on hosted CI.

To build only the tools, run:

```bash
./scripts/build.sh
```

This produces:

- `build/twozeros`: CPU inspection, conversion, and the standard modular-exponentiation certificate;
- `build/twozeros_direct`: the direct-remainder certificate;
- `build/decimal_digits_test`: decimal-length regression tests.

Use `BUILD_DIR` to select another build directory and `BUILD_JOBS` to set the number of parallel build jobs.

## 3. Verify compact result files

```bash
python3 scripts/verify_result.py
```

Expected output:

```text
compact result metadata verified; no large checkpoint was read
```

This checks result JSON, the zero run, decimal length, the production hit, CPU inspection output, both a21 certificate logs, the third saved-point verification, the 18-zero regressions, production sources, and the small-scale GPU record, with per-file checks of the original evidence manifest. It does not recompute the big-integer certificate or treat checkpoint inspection as a proof for every exponent.

Verify project-file integrity:

```bash
python3 scripts/checksums.py verify
```

After changing sources, documentation, or evidence files, run `python3 scripts/checksums.py update` to regenerate `results/SHA256SUMS`, followed by `verify` again. The manifest excludes `build/`, `.git/`, Python caches, and itself.

## 4. CPU and small-scale regressions

### Small Python search

```bash
python3 src/a006889.py scan 0 1600 --zeros 1
```

The output should give the first 6 terms shown in the [README](../README_EN.md), providing a quick check of the sequence definition, least-significant-digit numbering, and minimum-exponent criterion without a GPU or checkpoint.

### 18-zero CPU regression

```bash
./scripts/reproduce_a18_certificate.sh
```

The script requires the output to be `true`. The reference duration on the current hardware is about 41 seconds. It verifies:

$`a(18)=4627233991`$, position `7346572`, and run length 18.

The original Python implementation checks the same condition:

```bash
python3 src/a006889.py check 4627233991 7346572 18
```

The output should be `True`. The Python standard-library code, the C++ modular-exponentiation code, and the C++ direct-remainder code use the same mathematical condition, not three different definitions. The Python version primarily aids readability. Its full 18-zero modular-exponentiation certificate took 3650.140 seconds, much longer than C++ direct remainder. Its first 900-second tool timeout produced no result; it was subsequently completed by an unlimited-time task.

## 5. 21-zero direct-remainder certificate

```bash
./scripts/reproduce_a21_certificate.sh
```

The script executes:

```bash
./build/twozeros_direct certificate 113074005823 24190120868 21
```

The final output should be `true`. The original direct-remainder certificate took 1821.38 seconds; rebuilding and rerunning it from this open-source package took 1658.65 seconds, with the same `true` result. The run needs tens of GB of memory. The standard modular-exponentiation command remains available in `build/twozeros`, but is slower for large inputs and is not the recommended reproduction path.

The certificate depends only on the three integer parameters and does not need the original 15 GB checkpoint, so this part is independently reproducible.

## 6. Build the GPU scanner

```bash
CUDACXX=/usr/local/cuda-12.8/bin/nvcc ./scripts/build.sh -DENABLE_CUDA=ON
```

If `nvcc` is already on `PATH`, omit `CUDACXX`. You can also pass:

```bash
./scripts/build.sh -DENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
```

The build targets are `twozeros_gpu` and the regression target `twozeros_a18`. Host compilation enables OpenMP and `-fext-numeric-literals`, which are required for threading and `__float128` literals respectively.

### Small-scale GPU testing without a large input

```bash
./scripts/reproduce_small_gpu.sh
```

The script constructs an initial checkpoint at exponent 0, uses one GPU and two host threads, saves every 16 steps, and forces backtracking in every batch. The requested ending exponent is 1000; with 16 multiplications of stride 42 per batch, the final sample is 1344. It checks the final checkpoint, GPU modular verification, and CPU inspection, then uses Python to inspect every exact power from exponent 0 through 1344. The expected final line is:

```text
small_gpu_verification_passed exponent=1344 backtracks=32 exact_exponents=1345
```

This exercises both the production multiplication and backtracking paths, but only a no-hit scenario for 21 zeros; the real-hit case is covered by the 18-zero regression below. Historical output is preserved in `results/small-gpu-regression.log`, with machine-readable metadata in `results/small-gpu-validation.json`. Test files default to `build/small-gpu/`, and no external large checkpoint is needed.

## 7. Real 18-zero GPU hit regression

The regression input is about 619 MB and is not included in GitHub. After obtaining the original validation checkpoint `a18-earlycarrySync-valid.chk`, copy it first so the scan cannot modify the only original:

```bash
cp /path/to/a18-earlycarrySync-valid.chk ./a18-work.chk
./scripts/reproduce_a18_gpu.sh ./a18-work.chk
```

The script defaults to two GPUs and four host threads. The output should include:

```text
FOUND exponent=4627233991 zero_position=7346572 run_length=18 context_high_to_low=953926361813000000000000000000538532502922
```

The generated hit file is `a18-work.chk.found`. In this regression it was byte-for-byte identical to the original validation hit file. See `results/a18-regression.log`.

The candidate capacity of `twozeros_a18` is $`2^{24}`$, because the initial inspection has `15477779` candidates, exceeding the default production capacity of $`2^{22}`$. This regression-only change is not applied to production `twozeros_gpu`.

## 8. Inspect the original large checkpoint

If you have the original 15 GB file:

```bash
python3 scripts/verify_result.py --checkpoint /path/to/convert100.chk.found
./scripts/inspect_checkpoint.sh /path/to/convert100.chk.found 21
```

The first command verifies file size and SHA-256; the second rechecks the actual digits. Neither command rewrites the file.

## 9. Run the production scanner

```bash
cp /path/to/input.chk ./input-work.chk
./scripts/reproduce_gpu_scan.sh ./input-work.chk 120000000000
```

The script requires an explicit ending exponent. It defaults to 8 GPUs, 12 host threads, and a checkpoint every 1200000 steps. Adjust these with the `DEVICES`, `THREADS`, `CHECKPOINT_INTERVAL`, and `SECONDS` environment variables. The scanner updates its input checkpoint, so always use a copy.

The production scanner searches for 21 zeros and has no `--target` option. Reaching `END` does not automatically prove the result; a hit still requires CPU inspection and a mathematical certificate.

## 10. Rebuild scheduling and verification workflows

`scripts/production/` contains interval scheduling, double inspection, third inspection, future-interval monitoring, and metadata synchronization. Prepare a work directory:

```bash
python3 scripts/make_production_plan.py \
  --work /path/to/new-empty-workdir \
  --checkpoint /path/to/input.chk \
  --end 120000000000
```

The script copies the input checkpoint and Python modules, links the built scanner and CPU inspector, initializes `a21.chk` from the starting checkpoint, and generates `interval-audit-plan.json`. To avoid overwriting data, the target directory must be empty. Missing binaries are detected before the directory is created.

Check the scheduling configuration first:

```bash
cd /path/to/new-empty-workdir
python3 shared_work_conserving.py interval-audit-plan.json --dry-run
```

Start the manager and verification watchers:

```bash
python3 /path/to/project/scripts/start_production.py /path/to/new-empty-workdir
```

The launcher records the current manager PID and binary hash, preserves existing verification metadata, starts four watchers, and cleans up the watchers it started when the manager exits. It neither reuses stale PIDs nor starts a second production instance. When a candidate file appears, stop automatic switching and first run the independent CPU certificate. Do not infer completed coverage from future checkpoint filenames.

## 11. Common limitations

- All CPU validation features can be built and run without CUDA.
- Other GPU architectures require changes to `CUDA_ARCHITECTURES` and the source's shared-memory assumptions; performance figures cannot simply be carried over.
- Original large checkpoints and intermediate snapshots are not distributed with the repository. Complete production logs, original configuration, and validation records are included under `results/evidence/`, indexed in `docs/EVIDENCE_EN.md`.
- The source repository is publicly available as [bojone/A006889](https://github.com/bojone/A006889). Any OEIS extension must follow the official submission and review process; scripts do not modify that page automatically.
