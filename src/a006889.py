#!/usr/bin/env python3
import argparse
import math
import sys

sys.set_int_max_str_digits(0)


def zero_runs(n: int) -> list[tuple[int, int]]:
    if n < 0:
        raise ValueError("n must be nonnegative")
    digits = str(1 << n)[::-1]
    runs = []
    start = None
    for pos, digit in enumerate(digits + "1"):
        if digit == "0" and start is None:
            start = pos
        elif digit != "0" and start is not None:
            runs.append((start, pos - start))
            start = None
    return runs


def certificate(n: int, j: int, k: int) -> bool:
    if n < 0 or j < 0 or k < 1:
        return False
    m = j + k
    if n < m or (1 << n) < 10**m:
        return False
    residue = pow(2, n - m, 5**m)
    return 2**k * residue < 5**(m - k)


def search(first: int, last: int, k: int) -> None:
    if first < 0 or last < first or k < 1:
        raise ValueError("expected 0 <= first <= last and zeros >= 1")
    next_k = k
    for n in range(first, last + 1):
        runs = zero_runs(n)
        longest = max((length for _, length in runs), default=0)
        if longest >= next_k:
            while next_k <= longest:
                pos, length = next(run for run in runs if run[1] >= next_k)
                j = pos + length - next_k
                if not certificate(n, j, next_k):
                    raise RuntimeError(f"certificate failed for a({next_k}) at exponent {n}")
                print(f"a({next_k}) = {n}; zero positions {j}..{j + next_k - 1}", flush=True)
                next_k += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("check")
    check.add_argument("n", type=int)
    check.add_argument("j", type=int)
    check.add_argument("k", type=int)
    scan = subparsers.add_parser("scan")
    scan.add_argument("first", type=int)
    scan.add_argument("last", type=int)
    scan.add_argument("--zeros", type=int, default=1)
    args = parser.parse_args()
    if args.command == "check":
        print(certificate(args.n, args.j, args.k))
    else:
        search(args.first, args.last, args.zeros)


if __name__ == "__main__":
    main()
