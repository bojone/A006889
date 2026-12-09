English | [中文](PERFORMANCE.md)

# Performance and Optimization

## 1. Performance bottlenecks

The production scanner is not a simple per-exponent string conversion. Its main costs are big-integer multiplication and addition, cross-block carry dependencies, historical-state access, and synchronization between GPUs. Samples in `currentProfile` show nearly full SM activity, but memory bandwidth is not the main bottleneck; integer arithmetic and dependency latency matter more.

Optimization follows three principles:

1. Establish regressions for correctness-sensitive candidate filtering and cross-block boundaries.
2. Measure speed using a real production-scale scan from the same starting point.
3. Run double inspection and an additional independent inspection on the first production checkpoint after adoption.

## 2. Effective changes

The following figures come from actual measurements of the corresponding implementations, not theoretical speedups:

| Change | Measured result | Purpose |
|---|---:|---|
| 42-step graph filtering | 1.0260× | Avoid unnecessary candidate checks |
| Odd-history compression | 1.0361× | Reduce historical storage and access costs |
| Zero-copy length table | 1.0514× | Eliminate duplicate host-parameter transfers |
| Merged filtering steps | 1.0232× | Reduce kernel and synchronization overhead |
| Device rebalancing | 1.0107× | Reduce imbalance caused by growing intervals |
| Single main scan across all 8 GPUs | 1.1401× | Avoid diverting resources to a lower-priority second scan |
| Precomputed candidate positions | Adopted after measurement | Reduce repeated filtering and host round trips |

See [Algorithm details](ALGORITHM_EN.md), sections 3–8, for the implementation mechanisms and the [evidence index](EVIDENCE_EN.md), sections 4 and 5, for validation records. The odd-history figure is from an earlier version; the final configuration further compresses history by retaining it every third step. These speedups were measured against different versions and starting points; they cannot be multiplied into a total speedup or substituted for the complete research duration.

Merged filtering once used an unshifted target on odd steps. The erroneous speedup was not retained: the change was rolled back, affected ranges were rescanned, and the corrected implementation was then enabled.

## 3. Keeping early carries

Computing the final chunk early releases part of the serial carry dependency chain. Disabling the prepass made the implementation about 11.4% slower, so it was retained. Production ultimately uses block-level step synchronization, 32-bit limbs, precomputed candidate positions, two pipelines, and overlapped saving/rebalancing.

A higher occupancy target is not automatically better. Thread count, registers, and shared memory jointly determine the number of resident blocks; simply adding threads or making more work asynchronous often reduces actual throughput.

## 4. Approaches not adopted

| Approach | Measurement or conclusion |
|---|---|
| 48-step stride | Normalized exponent throughput of 0.9597×; not adopted |
| Dynamic-quotient magic numbers | 28 versus 26 instructions in a minimal compilation comparison; the compiler already performed the optimization |
| group8 grouped carries | Correctness passed, but throughput was only 0.5972× |
| Double-buffered warp carry | Approximately 1.0040× in both directions, below the 0.5% adoption threshold |
| Three concurrent scan streams | Aggregate throughput was 0.9215× that of two streams |
| Simple warp prefix sums, asynchronous warps, dual tiles | Did not consistently meet the adoption standard |
| 384/512 threads, occupancy8, register tails | No advantage in real throughput |
| Disabled prepass | About 11.4% slower |
| Repeated BATCH unrolling | No improvement in SASS |
| base18 and FP64 quotient computation | Unfavorable instruction or conversion cost |

These results show that “more parallelism” and “more buffering” do not automatically mean higher speed. Low-value experiments are not benchmarked on the GPU concurrently with the production scan, and the production binary is not replaced merely because one forward sample is slightly faster.

## 5. Direct-remainder certificate

The final mathematical certificate has a different bottleneck from the production scan. Standard modular exponentiation repeatedly performs big-integer modular multiplication, while direct remainder constructs $`2^{n-m}`$ and $`5^m`$ and then performs one exact division.

In initial tests at $`m=10^6`$ and $`m=10^7`$, direct remainder took approximately 0.021 and 0.240 seconds, compared with 0.771 and 10.174 seconds for the standard implementation. Their outputs agreed.

The actual certificate at $`m=24190120889`$ took 1821.38 seconds. The original standard modular-exponentiation implementation did not finish after more than six hours, so it was not used to calculate an unreliable speed ratio.

## 6. Host and storage

Checkpoint size grows linearly with the exponent. Saving overlaps with subsequent computation, while full state is downloaded only when necessary. Many obsolete independent snapshots in the original work directory were cleaned up, but production checkpoints, validation sources, and hit files were always retained.

The filesystem can also affect watchers. A transient `Stale file handle` was handled with bounded retries, without changing GPU scanning or validation rules.
