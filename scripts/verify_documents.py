#!/usr/bin/env python3
from collections import Counter
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def pair_for(path):
    if path.name.endswith('_EN.md'):
        return path.with_name(path.name.replace('_EN.md', '.md'))
    return path.with_name(path.name.replace('.md', '_EN.md'))


def body(path):
    return '\n'.join(line for line in path.read_text().splitlines()
                     if not line.startswith(('[English]', 'English |')))


def formulas(text):
    return Counter(re.sub(r'\s+', '', formula) for formula in
                   re.findall(r'\$`[^`\n]+`\$|(?s:\$\$.*?\$\$)', text))


def code_blocks(text):
    return re.findall(r'(?ms)^```[^\n]*\n(.*?)^```\s*$', text)


def numbers(text):
    text = re.sub(r'\$`[^`\n]+`\$|(?s:\$\$.*?\$\$)', '', text)
    text = re.sub(r'(?ms)^```[^\n]*\n.*?^```\s*$', '', text)
    text = re.sub(r'[0-9a-f]{64}', '', text)
    text = re.sub(r'\b(\d+)(?:st|nd|rd|th)\b', r'\1', text)
    return Counter(re.findall(r'(?<![\w])\d+(?:\.\d+)?(?![\w])', text))


def project_paths(text):
    return Counter(path.replace('_EN.md', '.md') for path in
                   re.findall(r'(?:src|scripts|results|docs|build|\.github)/[\w./-]+', text))


def check_format(path, lines):
    in_fence = in_math = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if in_fence:
            if stripped.startswith('```'):
                in_fence = False
            continue
        if stripped.startswith('```'):
            in_fence = True
            continue
        if stripped == '$$':
            if not in_math:
                require(index > 0 and not lines[index - 1].strip(),
                        f'{path}:{index + 1}: display math needs a preceding blank line')
            else:
                require(index + 1 < len(lines) and not lines[index + 1].strip(),
                        f'{path}:{index + 1}: display math needs a following blank line')
            in_math = not in_math
        elif not in_math:
            residue = re.sub(r'\$`[^`\n]+`\$', '', line)
            require('$' not in residue,
                    f'{path}:{index + 1}: invalid inline-math delimiters')
    require(not in_fence and not in_math, f'{path}: unclosed code fence or display math')


def check_links(path, text):
    for match in re.finditer(r'(?<!!)\[[^]]*\]\(([^)]+)\)', text):
        target = match.group(1).split('#', 1)[0]
        if not target or '://' in target or target.startswith('mailto:'):
            continue
        require((path.parent / target).resolve().exists(), f'{path}: broken link: {target}')


def main():
    root = Path(__file__).resolve().parent.parent
    files = sorted(root.rglob('*.md'))
    chinese = [path for path in files if not path.name.endswith('_EN.md')]
    require(len(files) == 22 and len(chinese) == 11,
            f'expected 11 Chinese/English pairs, found {len(files)} Markdown files')
    for path in files:
        text = path.read_text()
        lines = text.splitlines()
        check_format(path, lines)
        check_links(path, text)
        other = pair_for(path)
        require(other.is_file(), f'{path}: missing language counterpart')
        if path.name.endswith('_EN.md'):
            expected = f'English | [中文]({other.name})'
        else:
            expected = f'[English]({other.name}) | 中文'
        require(lines and lines[0] == expected, f'{path}: invalid language switch link')
    for path in chinese:
        english = pair_for(path)
        cn, en = body(path), body(english)
        require(formulas(cn) == formulas(en), f'{path}: formulas differ from English version')
        require(code_blocks(cn) == code_blocks(en), f'{path}: code blocks differ from English version')
        require(project_paths(cn) == project_paths(en),
                f'{path}: project references differ from English version')
        cn_numbers, en_numbers = numbers(cn), numbers(en)
        relative = path.relative_to(root)
        equivalents = {
            Path('docs/HISTORY.md'): (Counter({'4.19': 1}), Counter({'419': 1})),
            Path('docs/VALIDATION.md'): (Counter({'1130': 1}), Counter({'113': 1})),
        }
        if relative in equivalents:
            cn_delta, en_delta = equivalents[relative]
            require(cn_numbers - en_numbers == cn_delta and en_numbers - cn_numbers == en_delta,
                    f'{path}: unexpected localized-number difference')
        else:
            require(cn_numbers == en_numbers, f'{path}: numbers differ from English version')
    print('documentation_verified', len(chinese), 'language pairs')


if __name__ == '__main__':
    main()
