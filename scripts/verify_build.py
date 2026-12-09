#!/usr/bin/env python3
import argparse
from decimal import Decimal, getcontext
from pathlib import Path
import subprocess
import sys


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description='Run small certificate and metadata checks.')
    parser.add_argument('--with-a18', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    build = Path(__import__('os').environ.get('BUILD_DIR', root / 'build'))
    cases = [(20, 6, 1), (20, 5, 1), (20, 6, 2), (30, 9, 1), (30, 9, 2),
             (40, 11, 1), (40, 10, 1), (40, 12, 1), (40, 0, 1), (50, 12, 1)]
    for n, j, k in cases:
        digits = str(1 << n)[::-1]
        expected = j + k <= len(digits) and digits[j:j + k] == '0' * k
        outputs = []
        for name in ('twozeros', 'twozeros_direct'):
            result = subprocess.run([str(build / name), 'certificate', str(n), str(j), str(k)],
                                    text=True, capture_output=True)
            require((result.returncode == 0) == expected,
                    (name, n, j, k, result.stdout, result.stderr))
            outputs.append(result.stdout.strip())
        require(outputs == [str(expected).lower()] * 2, (n, j, k, outputs))
    print('small_certificate_cases_passed', len(cases))

    decimal_cases = [(100, 31), (4627233991, 1392936229), (48065419282, 14469132959),
                     (48085008208, 14475029813), (48085008250, 14475029825),
                     (48085008292, 14475029838), (48085008922, 14475030028),
                     (57596816800, 17338369512), (58392131404, 17577783064),
                     (58392131446, 17577783076), (58392131488, 17577783089),
                     (66085732724, 19893787836), (66085732766, 19893787848),
                     (66085732808, 19893787861)]
    getcontext().prec = 100
    for exponent, expected in decimal_cases:
        actual = int(Decimal(exponent) * Decimal(2).ln() / Decimal(10).ln()) + 1
        require(actual == expected, (exponent, expected, actual))
    subprocess.run([str(build / 'decimal_digits_test')], check=True)
    print('decimal_digit_cases_passed', 64 + len(decimal_cases), 'independent_oracle_cases', len(decimal_cases))

    for n, j, k, expected in ((20, 5, 1, 'True'), (20, 6, 1, 'False')):
        result = subprocess.run([sys.executable, str(root / 'src/a006889.py'), 'check', str(n), str(j), str(k)],
                                text=True, capture_output=True, check=True)
        require(result.stdout.strip() == expected, (n, j, k, result.stdout))
    print('python_reference_cases_passed', 2)
    for n, j, k in ((20, 5, 0), (20, 5, -1), (-1, 0, 1), (20, -1, 1)):
        result = subprocess.run([sys.executable, str(root / 'src/a006889.py'), 'check', str(n), str(j), str(k)],
                                text=True, capture_output=True, check=True)
        require(result.stdout.strip() == 'False', (n, j, k, result.stdout))
    print('python_invalid_input_cases_passed', 4)
    result = subprocess.run([sys.executable, str(root / 'src/a006889.py'), 'scan', '0', '300'],
                            text=True, capture_output=True, check=True)
    expected_parameters = {1: (10, 2), 2: (53, 13), 3: (242, 46)}
    expected = [f'a({k}) = {n}; zero positions {j}..{j + k - 1}'
                for k, (n, j) in expected_parameters.items()]
    require(result.stdout.splitlines() == expected, result.stdout)
    reference = {}
    pattern = __import__('re')
    for n in range(301):
        for match in pattern.finditer('0+', str(1 << n)[::-1]):
            for k in range(1, min(len(match.group()), 3) + 1):
                reference.setdefault(k, (n, match.end() - k))
    require(reference == expected_parameters, reference)
    print('python_search_cases_passed', 3, 'exact_exponents', 301)
    for arguments in (['scan', '-1', '10'], ['scan', '0', '10', '--zeros', '0']):
        result = subprocess.run([sys.executable, str(root / 'src/a006889.py'), *arguments],
                                text=True, capture_output=True)
        require(result.returncode != 0, ('invalid search accepted', arguments))
    subprocess.run([sys.executable, str(root / 'scripts/verify_result.py')], check=True)
    subprocess.run([sys.executable, str(root / 'scripts/verify_documents.py')], check=True)
    subprocess.run([sys.executable, str(root / 'scripts/verify_workflow.py')], check=True)
    if args.with_a18:
        subprocess.run([str(root / 'scripts/reproduce_a18_certificate.sh')], check=True)
        print('a18_certificate_passed')
    print('quick_verification_passed')


if __name__ == '__main__':
    main()
