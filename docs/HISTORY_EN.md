English | [中文](HISTORY.md)

# Computation History and Key Issues

## 1. From CPU verification to multi-GPU search

The work began with known results and small CPU checks, first establishing the decimal-position convention and the mathematical certificate, then constructing big-integer checkpoints. Multi-GPU multiplication, candidate filtering, and interval scheduling were introduced afterward, moving the bulk of computation onto GPUs.

The initial goal was to continue from the known $`a(20)=27042795698`$ in search of 21 zeros. The actual candidate is $`113074005823`$, which is `86031210125` exponents beyond that starting point.

## 2. Carries and boundaries are the main correctness risks

Once big integers are split into limbs of base $`10^9`$, multiplication results depend on predecessor carries. Multiple threads, batches, and GPUs spread that dependency across many boundaries. The implementation therefore retains generation tags, historical windows, neighboring boundaries, and independent checks.

Shared cross-device buffers once required larger rescan ranges and a continuity audit. Historical back pointers and merged filtering also went through rollback, correction, rescanning, and checkpoint review. Performance changes entered production only after these checks passed.

## 3. Correcting decimal-length calculations

As exponents grow, low-precision formulas are insufficient for estimating decimal lengths. The implementation switched to `__float128` and used an independent high-precision oracle to check boundaries.

A one-digit error was found at exponent `48085008250`. Unit tests for decimal length, boundary-crossing scans, and range validation followed. Approximately 419 million sampled exponents were checked at stride 42, with zero high-precision exceptions. This prevented length errors from interfering with candidate filtering.

## 4. Performance iterations

Production successively used graph filtering, history compression, precomputed candidates, direct peer windows, pipelines, overlapped saving, and device rebalancing. Slower approaches such as three concurrent streams, 48-step strides, group8, and occupancy8 were not adopted.

Every important switch retained the previous binary, checkpoints, and validation logs. Work continued only after the first production checkpoint passed inspection. See [Performance and optimization](PERFORMANCE_EN.md) for the measurements.

## 5. Hit and stopping automatic switching

The production log first reported:

$`n=113074005823,\qquad j=24190120868,\qquad k=21`$.

The last verified checkpoint before the hit was `113057723864`. After the `.found` file appeared, the scanner and watchers stopped automatic switching. The search was not expanded further, and the result was not announced immediately.

The CPU then read the candidate checkpoint directly and reproduced the same zero run and context. The original file's size and SHA-256 were recorded to fix the identity of the evidence.

## 6. Choosing an independent certificate implementation

The first standard modular-exponentiation certificate run was terminated by a 900-second tool timeout. A subsequent unlimited-time run continued for more than six hours. That unfinished run was not treated as `false`, nor was verification abandoned.

After switching to direct big-integer division, the standard modular-exponentiation and direct-remainder methods were first checked for agreement on 10 small actual powers of two. The actual certificate then returned `true` after 1821.38 seconds, and only then was the duplicate standard process stopped.

This also illustrates that certificate speed and production-scan speed are different problems. Optimization must address the actual bottleneck rather than rely on intuition about which algorithm should be faster.

## 7. Timing conventions

The original research and computation effort through completion of the result and certificates was approximately **385 hours 45 minutes**, including algorithm research, experiments, validation, scanning, and certificate computation. Subsequent open-source packaging time is not included. It is not an uninterrupted interval of pure GPU time, nor should it be interpreted as the time required to run only the final code.

The last production-segment sample before the hit reported `93431` seconds and approximately `1249.61 iter/s`. That sample describes local throughput and cannot substitute for the complete research duration. More figures are in `results/timing.json`.

## 8. Preparing the open-source package

The package retains the production CUDA implementation, standard CPU verifier, direct-remainder verifier, production scheduling and inspection scripts, compact result evidence, and documentation. Large checkpoints are not uploaded directly; their hashes and independent verification procedures are preserved.

The source and documentation are publicly available in [bojone/A006889](https://github.com/bojone/A006889). Any OEIS extension must be submitted separately through the official review process; it is not modified automatically by scripts.
