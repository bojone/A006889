English | [中文](ALGORITHM.md)

# Algorithm Details

## 1. Problem and big-integer representation

The goal is to find a run of a specified number of consecutive zeros in the decimal representation of $`2^n`$. Exponents and decimal positions are represented by 64-bit integers. Decimal positions are numbered from the least significant digit starting at 0.

The CPU and GPU use the same little-endian radix representation. Each limb stores 9 decimal digits:

$$
N=\sum_{i=0}^{L-1}a_i10^{9i},\qquad 0\le a_i<10^9.
$$

The hit state contains `3782074165` limbs, corresponding to `34038667483` decimal digits. Saving the complete state takes about 15 GB, so the algorithm cannot rely on converting the integer to a decimal string only at the end.

The checkpoint uses a little-endian binary format: an 8-byte `A0068891` identifier, a 64-bit exponent, a 64-bit limb count, and an array of 32-bit limbs. Its total size is $`24+4L`$ bytes. This lets the CPU inspector independently read the production state and check the header, actual length, and limb contents.

## 2. Large-stride multiplication

The production configuration multiplies the state by $`2^{42}`$ at each step. Write $`M=2^{42}`$ and $`B=10^9`$, and define:

$$
M=qB+r,\qquad q=\left\lfloor M/B\right\rfloor,\qquad r=M\bmod B.
$$

For an input limb $`a_i`$ and local carry $`c`$, each limb is computed as:

$$
t=a_ir+c,
$$

$$
d_i=t\bmod B,
$$

$$
c'=a_iq+\left\lfloor t/B\right\rfloor.
$$

Here $`d_i`$ is the output limb and $`c'`$ is the carry passed to the next limb. The CUDA implementation replaces constant division with fixed-point multiplication and one boundary correction, avoiding slow integer-division instructions.

Each multiplication covers a window of 42 exponents. A fused batch contains 16 multiplication steps, so `iterations` in the log counts multiplication steps rather than CUDA Graph launches. One batch advances $`16\times42=672`$ exponent intervals. Section 4 explains how every exponent in a window is checked.

## 3. Data layout and multi-GPU carries

The production kernel uses `GPU_CHUNK=32`, `GPU_GROUP=1024`, `FUSED_THREADS=256`, and `BATCH=16`. A 32×32 grouped transpose improves global-memory access. 8 GPUs partition contiguous limb ranges, while the host uses 12 threads and two pipeline slots.

Threads first compute local results without a predecessor carry and then propagate carries from their predecessors. Register shuffles pass carries within a warp, while shared memory is used between warps. Across GPUs, the final carry propagates from lower to higher ranges. Status words contain both a carry and a step tag, with device and system scopes distinguished, preventing data from an older batch from being mistaken for a current value.

The direct-peer path in `src/gpu/twozeros_micro.cu` handles zero runs crossing GPU boundaries. It reads the neighboring GPU's corresponding historical state and combines it with local data into a 21-limb inspection window, avoiding a separate boundary-block copy at every step. An out-of-range window, insufficient history, or an undetermined carry produces an uncertain result and a conservative fallback instead of a missed boundary candidate. Multi-GPU execution requires peer-access support. The single-GPU small regression remains available to readers without a multi-GPU environment.

## 4. Candidate filtering and exact backtracking

For the 21-zero target, the detection window runs from 29 exponents before the current sample through 12 exponents after it, covering 42 exponents with consecutive windows joining seamlessly. Filtering has two layers: first exclude positions that cannot contain the target run based on decimal-length growth and the window, then inspect combinations within a limb and across limb, step, and GPU boundaries. The candidate threshold is `100000`, retaining limbs with sufficiently many low zero digits and the necessary neighbors.

Prefiltering uses trailing zeros in one limb and leading zeros in the next to exclude positions that cannot form the target run. Checks on groups of three decimal digits then reduce full-window scans. Each thread packs the candidate status of 32 limbs into a 32-bit mask. Within a warp, ballot operations, prefix counts, and one atomic allocation write candidate positions in batches instead of performing a separate global atomic increment for every limb. Masks are also corrected after carry propagation so they cannot retain stale local values.

These techniques reduce candidate counts and write overhead only. Exceeding the $`2^{22}`$ candidate capacity raises an overflow error rather than silently truncating the list. The 18-zero regression uses $`2^{24}`$ because its initial candidates really do exceed the production capacity; this does not change the production configuration.

If step `step` earlier in a batch is flagged, `src/gpu/twozeros_mgpu.cu` and `src/gpu/twozeros_micro.cu` move back `(15-step)×42` exponents from the final sample and divide by $`2^{29}`$ to reach the window start. They then multiply by 2 one step at a time and check all 42 exponents exactly. Rollback divides by powers of 2 using integer arithmetic; insufficient digits or an undetermined carry are never guessed.

Flag bits denote a candidate, a boundary or uncertain state requiring conservative review, and candidate-buffer overflow. Candidates cause exact backtracking. Boundary and uncertain states are also checked exactly, with full-window backtracking when necessary. Overflow stops with an error. Backtracking uses exact GPU limb arithmetic. A final hit is still confirmed by rereading the `.found` file on the CPU and evaluating the mathematical certificate; this is not an independent CPU check of every exponent.

## 5. Early carries and occupancy

`src/gpu/twozeros_early_carry.cuh` first computes the last 32 limbs of each tile without the predecessor carry that has not yet arrived. A valid one-step predecessor carry is less than $`2^{42}`$, and the total disturbance over 16 steps is bounded by decimal-length growth. The compile-time check in the source corresponds to:

$$
(32-9)\times9>16\times42\log_{10}2.
$$

Consequently, if the top 9 limbs are not all $`10^9-1`$, a carry through at most 23 lower limbs cannot change them, and the block's final carry can be published early. If all 9 top limbs have the maximum value, that step and subsequent steps lose their safe-to-publish marking and wait for the complete predecessor result. Early carry is therefore a guarded exact shortcut, not an approximation.

The final implementation retains block-level synchronization at every step rather than removing it in the name of asynchrony. The compiler occupancy target is 7, while the actual profile shows 6 resident blocks per SM for the main kernel. Thread count, registers, and shared memory jointly determine the achieved occupancy; increasing the target alone cannot yield linear speedups. Adoption decisions are based on actual measurements, as documented in [Performance and optimization](PERFORMANCE_EN.md).

## 6. History compression, graph fusion, and zero-copy tables

The final configuration uses `TWOZEROS_THIRD_HISTORY`. It retains a complete history every three steps and at the end of the batch. Other steps reconstruct the target window from the nearest retained state using exact window shifts. Additional low limbs handle carries, and failure to prove a correct window again causes a conservative fallback. The 16 history pointers in the current configuration map to only 7 physical arrays, with the others reused as aliases, reducing device-memory consumption and write traffic.

`src/gpu/twozeros_fused16_batchresults.cu` executes all 16 multiplication steps in one fused kernel and merges the 16 filtering steps. Each pipeline slot captures its CUDA Graph once. Subsequent batches update exponents, lengths, and history pointers through device parameter arrays rather than rebuilding the graph; `graph_updates=2` in the production log corresponds to the two slots. Per-step length results and filter flags are returned in batches through pinned memory for the host to process after batch completion.

The decimal-length table resides in mapped pinned host memory, so devices read a shared address without repeated host-to-device parameter copies. History compression reduces state storage and reads, not the number of exponents checked within a window. Relevant records include `compactthird-validation.json`, `zero-lengths-candidate-validation.json`, and `precandidate-validation.json`.

## 7. Dual pipelines, checkpoints, and rebalancing

`src/gpu/twozeros_pipeline.cuh` uses two graph-execution slots: while the GPUs compute the next batch, the host processes the preceding batch's filter results. The host waits for the corresponding event before reading those results. Backtracking, errors, checkpointing, and rebalancing first drain the other slot, preventing two batches from concurrently mutating shared state.

Before saving, the implementation downloads a consistent complete state and performs GPU modular verification, then writes it asynchronously. Before that host buffer can be reused, the save must complete, preventing a race between disk output and a later download. Rebalancing runs every 300000 steps. It redistributes contiguous ranges through the `linear_digits` staging buffer and inter-GPU copies, then synchronizes and zeroes unused tails, avoiding a full host round trip for every repartition. The production manager saves a checkpoint every 1200000 steps by default.

Decimal lengths guide capacity planning, candidate bounds, and top-limb checks. `src/gpu/twozeros_decimal.cuh` computes $`\left\lfloor n\log_{10}2\right\rfloor+1`$ in binary128 and raises an exception when the value is too close to an integer, rather than accepting a possible one-digit error. `graph_top` also checks that the highest valid limb is nonzero, the limb immediately after the valid range is zero, and the actual length matches the expected length, preventing padded zeros from being treated as real digits.

Checkpoint saving additionally verifies the actual limb state against $`2^n`$ modulo `1000000007` and `1000000009`; CPU checkpoint loading repeats those checks. Modular verification efficiently detects multiplication, carry, and layout errors, but it is not a proof of complete equality. The zero run itself is still established by inspecting the actual digits and evaluating the mathematical certificate. [Validation methods](VALIDATION_EN.md) distinguishes checkpoint inspection, scan coverage, and future plans.

## 8. Interval scheduling and stopping at a hit

The production mainline uses all 8 GPUs, and the scheduler allows at most two active scan streams. Free devices may work on later intervals, but if an ahead interval finishes first, the missing earlier prefix must be split out and completed before that ahead checkpoint can count as contiguous coverage. The canonical `a21.chk` is adopted only in order and never moves backwards.

Completed intervals undergo CPU checkpoint inspection before adoption in contiguous order. Preallocated future checkpoints are plans, not completion proofs. Their actual scan origins and saved positions are recorded separately so the two cannot be conflated. Scheduler tests cover gap filling, early completion, device pools, and recovery; see `work-conserving-test-data/`, `work-conserving-gap-test-data/`, `work-conserving-nested-gap-test-data/`, and `work-conserving-active-gap-test-data/`.

When a candidate file appears, the scanner and watchers stop automatic switching and first perform independent verification, preventing a false positive from being presented as the final result.

## 9. Independent certificate

Let $`m=j+k`$ and $`R=2^{n-m}\bmod 5^m`$. The original verifier checks:

$$
2^kR<5^j.
$$

The standard implementation computes $`R`$ by modular exponentiation. The direct-remainder implementation constructs $`2^{n-m}`$ and $`5^m`$, then computes the same remainder using one exact big-integer division. It does not change the criterion or replace exact integer arithmetic with floating-point approximation. See [Validation methods](VALIDATION_EN.md) for the complete derivation, preconditions, and evidence boundaries.

Measured gains and rejected alternatives are documented in [Performance and optimization](PERFORMANCE_EN.md), with corresponding correctness records in the [evidence index](EVIDENCE_EN.md).
