English | [中文](README.md)

# A006889: Multi-GPU Search and Independent Verification for 21 Consecutive Zeros

This entire project was completed autonomously by Kimi K3.1 Pro [thinkg: max] + Kimi-Code.

This project documents the computation of [OEIS A006889](https://oeis.org/A006889), including the production CUDA implementation, CPU verifiers, result evidence, and reproducible workflows.

## Problem

For a positive integer $`k`$, $`a(k)`$ is the smallest positive integer $`n`$ for which the decimal representation of $`2^n`$ contains at least $`k`$ consecutive zeros. This project addresses $`k=21`$, using the previously known boundary $`a(20)=27042795698`$.

### First 20 terms

The [OEIS b-file](https://oeis.org/A006889/b006889.txt) gives the following first 20 positive-index terms; it also lists $`a(0)=0`$.

| $`k`$ | $`a(k)`$ |
|---:|---:|
| 1 | 10 |
| 2 | 53 |
| 3 | 242 |
| 4 | 377 |
| 5 | 1491 |
| 6 | 1492 |
| 7 | 6801 |
| 8 | 14007 |
| 9 | 100823 |
| 10 | 559940 |
| 11 | 1148303 |
| 12 | 4036338 |
| 13 | 4036339 |
| 14 | 53619497 |
| 15 | 119476156 |
| 16 | 146226201 |
| 17 | 918583174 |
| 18 | 4627233991 |
| 19 | 11089076233 |
| 20 | 27042795698 |

## Result

We obtained:

$`a(21)=113074005823`$.

In the decimal representation of $`2^{113074005823}`$, counting from the least significant digit starting at 0, there are **21 consecutive zeros** beginning at position `24190120868`. The context of the hit is:

```text
304109684485000000000000000000000243660648211
```

The number has `34038667483` decimal digits. Before the hit, the production scan had been verified through exponent `113057723864`; the log contains only this one production hit.

An independent CPU inspection reproduced the same hit, followed by a direct-remainder certificate that returned `true`. This is not merely a matter of trusting GPU-generated strings or sampling the result. The mathematical certificate independently establishes that this exponent does contain 21 zeros; its status as the smallest such exponent also depends on production-scan coverage and regression evidence, as explained in [Validation methods](docs/VALIDATION_EN.md).

## Project contents

- `src/a006889.py`: the original Python mathematical reference implementation.
- `src/twozeros.cpp`: the CPU reference implementation, checkpoint inspection, and standard modular-exponentiation certificate.
- `src/twozeros_direct.cpp`: an independent certificate using direct big-integer division to compute the same remainder.
- `src/decimal_digits_test.cpp`: independently buildable decimal-length regression tests.
- `src/gpu/`: production CUDA sources, including multi-GPU carries, candidate filtering, checkpoints, and rebalancing.
- `scripts/`: build, result verification, CPU certificates, and GPU regression scripts.
- `results/`: hit logs, validation metadata, hardware details, and timing records.
- `docs/`: algorithm, validation, reproduction, performance, and process documentation.

## Quick start

Start with the build and quick verification. No GPU or large checkpoint is required:

```bash
./scripts/quickstart.sh
```

To build only the CPU tools:

```bash
./scripts/build.sh
```

Verify the result metadata included in the repository:

```bash
python3 scripts/verify_result.py
```

Reproduce a smaller 18-zero CPU certificate:

```bash
./scripts/reproduce_a18_certificate.sh
```

Reproduce the 21-zero direct-remainder certificate:

```bash
./scripts/reproduce_a21_certificate.sh
```

The last command takes about 30 minutes on the current hardware and uses tens of GB of memory. The certificate depends only on the exponent, position, and run length; no large checkpoint download is needed.

Build the CUDA version:

```bash
CUDACXX=/usr/local/cuda-12.8/bin/nvcc ./scripts/build.sh -DENABLE_CUDA=ON
```

You can also pass `CMAKE_CUDA_COMPILER` directly to the build script. The production GPU binary searches for 21 zeros; `twozeros_a18` is a regression-only 18-zero target with a larger candidate buffer.

## Documentation

- [Algorithm details](docs/ALGORITHM_EN.md): big-integer representation, carries, candidate filtering, and acceleration mechanisms such as early carries, history compression, and multi-GPU scheduling.
- [Validation methods](docs/VALIDATION_EN.md): CPU inspection, mathematical certificates, coverage, and evidence boundaries.
- [Reproduction guide](docs/REPRODUCE_EN.md): dependencies, builds, certificates, GPU regression, and original-file verification.
- [Performance and optimization](docs/PERFORMANCE_EN.md): effective optimizations, rejected approaches, and bottlenecks.
- [Computation history](docs/HISTORY_EN.md): problem evolution, key fixes, and timing.
- [Hardware and software](docs/HARDWARE_EN.md): GPU, CPU, memory, and software versions.
- [Evidence index](docs/EVIDENCE_EN.md): original production logs, configuration, validation records, and how to read them.
- [Review and revision record](docs/AUDIT_EN.md): issues found, corrections, and actual validation results.
- [Result files](results/README_EN.md): evidence contents and the handling of large checkpoints.

## Original large files

The original candidate checkpoint is about 15 GB and is not included in the GitHub repository. Its size, SHA-256, hit log, CPU inspection record, and independent mathematical certificate are preserved. If you have the original file, you can verify both its identity and its contents:

```bash
python3 scripts/verify_result.py --checkpoint /path/to/convert100.chk.found
./scripts/inspect_checkpoint.sh /path/to/convert100.chk.found 21
```

See the [reproduction guide](docs/REPRODUCE_EN.md) for details and limitations.

## Hardware and timing

The production search used 8 NVIDIA H20-3e GPUs. The original research and computation effort through completion of the result and certificates took approximately **385 hours 45 minutes**, including algorithm research, performance experiments, correctness validation, and certificate computation. Subsequent open-source packaging time is not included, and this must not be interpreted as a single GPU-kernel timing. The final direct-remainder certificate took **1821.38 seconds**.

## Publishing

This project directory is not linked to a remote repository and will not be uploaded automatically. After reviewing it, you can create an empty GitHub repository and run:

```bash
git init
git add .
git commit -m "Document and reproduce A006889 a(21)"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/a006889.git
git push -u origin main
```

`build/` and large checkpoints are excluded by `.gitignore`. Review the staged files before publishing.

## License

The code and documentation are released under the [MIT License](LICENSE). GMP, CUDA, and their runtime libraries retain their respective licenses.
