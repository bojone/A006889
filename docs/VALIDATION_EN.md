English | [中文](VALIDATION.md)

# Validation Methods and Evidence Boundaries

## 1. Production hit

The production log `results/a21-hit.log` reports:

```text
FOUND exponent=113074005823 zero_position=24190120868 run_length=21 context_high_to_low=304109684485000000000000000000000243660648211
```

`zero_position` is numbered from the least significant decimal digit starting at 0. Both neighbors in the displayed context are nonzero, so the displayed run has exactly 21 zeros; a longer run would also satisfy the problem's condition.

The last verified checkpoint before the hit was `113057723864`, with the final additional independent inspection at `2026-12-06T08:47:35Z`.

## 2. CPU inspection of the checkpoint

From the root of the open-source package, run:

```bash
./build/twozeros inspect /path/to/convert100.chk.found 21
```

The actual command in the original working directory was `./twozeros inspect convert100.chk.found 21`; both use the same inspector source and decision logic. The actual result is:

```text
exponent=113074005823 limbs=3782074165 digits=34038667483
FOUND exponent=113074005823 zero_position=24190120868 run_length=21 context_high_to_low=304109684485000000000000000000000243660648211
certificate: ./twozeros certificate 113074005823 24190120868 21
```

This check rereads the candidate state and performs CPU detection rather than copying the GPU log. It confirms that the reported zero run exists inside the checkpoint.

## 3. Mathematical certificate

Let $`N=2^n`$, let the run under inspection have length $`k`$ starting at position $`j`$, and define:

$$
m=j+k,\qquad R=2^{n-m}\bmod 5^m.
$$

The implementation first checks $`n\ge m`$ and $`N\ge10^m`$. The latter is equivalent to $`2^{n-m}\ge5^m`$ and ensures that these positions lie within the decimal representation. Let $`Q=\left\lfloor2^{n-m}/5^m\right\rfloor`$. Then:

$$
N=10^mQ+2^mR=10^j\left(10^kQ+2^kR\right).
$$

Since $`5^j<10^j`$, the digits at positions $`j`$ through $`j+k-1`$ are all zero if and only if:

$$
2^kR<5^j.
$$

Only exact integer equalities and inequalities are used; no decimal rounding is involved. The certificate proves that the target zero run exists at the candidate exponent. It does not by itself prove that no smaller exponent is a hit; minimality also requires the scan-coverage evidence described below.

The standard code uses GMP modular exponentiation to compute $`R`$. The direct-remainder version instead:

1. constructs the integer $`2^{n-m}`$;
2. constructs the integer $`5^m`$;
3. computes $`2^{n-m}\bmod 5^m`$ using exact division;
4. checks the same inequality.

Both methods compute exactly the same remainder. Direct remainder is not an approximate proof and is not a hash comparison of the candidate file.

The direct-remainder command for this result is:

```bash
./build/twozeros_direct certificate 113074005823 24190120868 21
```

Output:

```text
certificate evaluated in 1821.38 s
true
```

After rebuilding from this open-source package, `scripts/reproduce_a21_certificate.sh` independently computed the certificate again in 1658.65 seconds, also returning `true`. See `results/reproduction-validation.json`.

The verifier was also checked on 10 small actual powers of two, covering boundary positions, short runs, and adjacent nonzero digits, with results compared item by item against the standard modular-exponentiation implementation. Additional correctness and performance comparisons used $`m=10^6`$ and $`m=10^7`$; direct remainder was about 36–42 times faster in those initial measurements. This small-input speed ratio is not a speed ratio for the full certificate.

The first standard modular-exponentiation attempt was terminated by a 900-second tool timeout, and a later run continued for more than six hours without a final result. The direct-remainder version completed in about 30 minutes, so the duplicate standard process was stopped. Only the observed events are reported; no final duration is invented for the standard implementation.

## 4. File identity

The original candidate file has the following properties:

- exponent: `113074005823`;
- limbs: `3782074165`;
- decimal digits: `34038667483`;
- file size: `15128296684` bytes;
- SHA-256: `ce59ecb53eaa596213ac450356ce0de2e40ac632b1e7a6863c2dc947b0848b5f`.

SHA-256 fixes the identity of the evidence but does not itself prove the zero run. The zero run is independently checked by CPU inspection and the mathematical certificate.

## 5. Precise meaning of coverage

Each checkpoint underwent two independent CPU inspections, followed by an additional independent inspection of each new checkpoint. These are **checkpoint-only** checks: they establish that the integer at a checkpoint does not contain the target run, not that every exponent in an interval was independently recomputed by the CPU. The double and third inspections run the same CPU inspector in independent processes, not two distinct inspector implementations. The distinct computational routes are the standard modular-exponentiation and direct-remainder certificates.

Contiguous coverage comes from the regression-tested production scanner, continuous logs, and interval-scheduling records. Preallocated future checkpoints describe planned ranges, not completed work. This document does not claim an independent CPU inspection for each of the approximately 113 billion exponents.

The preserved `verified-status.json` contains `coverage_complete=false`, while `boundary-audit-status.json` retains the historical `state=running` and `pending=true`. These fields are not a clean final coverage certificate and must not be changed to `true` for publication. The minimality conclusion rests on the computational evidence formed by production scanning, regression records, and continuous logs, not on any one of these status fields or the candidate-existence certificate alone. See the [evidence index](EVIDENCE_EN.md).

## 6. Known-hit regression

The project additionally provides `twozeros_a18` to check the known result:

$`a(18)=4627233991`$.

Its zero run begins at position `7346572` and has length 18. The regression uses a candidate capacity of $`2^{24}`$, because the initial inspection actually produces `15477779` candidate positions, exceeding the production capacity of $`2^{22}`$. This capacity change is regression-only and does not alter the production 21-zero target.

See `results/a18-regression.log` for the original regression record and [the reproduction guide](REPRODUCE_EN.md) for build and execution instructions.

## 7. Result files

`results/a21-validation.json` records the candidate parameters, CPU inspection, direct-remainder certificate, binary hashes, original-file hash, coverage note, and timing. `scripts/verify_result.py` checks the consistency of this compact evidence and binds the actual certificate logs, CPU inspection output, third saved-point verification, production sources, and small-scale regression records. Only when the original large file is explicitly supplied does it additionally read and verify that file's SHA-256.
