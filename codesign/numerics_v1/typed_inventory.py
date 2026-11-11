"""Clang AST numerical operations in the *host* shared decoder translation unit.

Not a substitute for the staged MIPS guest AST: host preprocessing, ABI, dead
code and compiler flags differ. Each record is a static expression, not an
executed instruction. Unresolved files and macro locations are excluded.
"""
import bisect
import json
from pathlib import Path
import subprocess

UNIT = Path('benchmarks/n64/e2e_decoder_v1/e2e_core.c')
NUMERICAL = ('float', 'double')
KINDS = {'BinaryOperator', 'CompoundAssignOperator', 'UnaryOperator', 'CStyleCastExpr', 'ImplicitCastExpr', 'CallExpr'}
CASTS = {'IntegralToFloating', 'FloatingToIntegral', 'FloatingCast'}


def _loc(value):
    if not isinstance(value, dict):
        return {}
    return value.get('expansionLoc', value)


def _float_type(node):
    ty = node.get('type', {}).get('qualType', '')
    return '*' not in ty and any(x in ty.split() for x in NUMERICAL)


def scan(root, translation_unit=UNIT):
    p = subprocess.run(['clang', '-x', 'c', '-std=c11', '-fsyntax-only', '-Xclang', '-ast-dump=json', str(translation_unit)],
                       cwd=root, check=True, capture_output=True, text=True)
    ast = json.loads(p.stdout)
    current = None
    cache = {}
    rows = []
    for top in ast.get('inner', []):
        location = _loc(top.get('loc', {}))
        if location.get('file'):
            current = (root / location['file']).resolve()
        if top.get('kind') != 'FunctionDecl' or not any(c.get('kind') == 'CompoundStmt' for c in top.get('inner', [])):
            continue
        if current is None or not current.is_file() or not current.is_relative_to(root / 'benchmarks/n64'):
            continue
        relative = str(current.relative_to(root))
        if current not in cache:
            contents = current.read_bytes()
            cache[current] = (contents, [i for i, b in enumerate(contents) if b == 10])
        contents, newlines = cache[current]
        def walk(node):
            kind = node.get('kind')
            children = node.get('inner', [])
            typed = _float_type(node) or any(_float_type(c) for c in children)
            relevant = (kind in KINDS and typed and
                        (kind != 'ImplicitCastExpr' or node.get('castKind') in CASTS))
            if relevant:
                loc = _loc(node.get('range', {}).get('begin', {}))
                offset = loc.get('offset')
                file = loc.get('file')
                actual = (root / file).resolve() if file else current
                # Cross-file spelling/expansion offsets are not attributed by guesswork.
                if actual == current and type(offset) is int and 0 <= offset < len(contents):
                    line = bisect.bisect_left(newlines, offset) + 1
                    start = 0 if line == 1 else newlines[line - 2] + 1
                    column = offset - start + 1
                    end = newlines[line - 1] if line <= len(newlines) else len(contents)
                    rows.append({'file': relative, 'line': line, 'column': column,
                                 'function': top.get('name'), 'kind': kind,
                                 'operation': node.get('opcode', node.get('castKind', 'call')),
                                 'result_type': node.get('type', {}).get('qualType', ''),
                                 'operand_types': [c.get('type', {}).get('qualType', '') for c in children],
                                 'source': contents[start:end].decode('utf-8', errors='replace').strip(),
                                 'unit': 'UNKNOWN', 'operand_location': 'UNKNOWN',
                                 'count_per_token': None, 'cost': 'UNPRICED'})
            for child in children:
                walk(child)
        walk(top)
    # Compiler AST IDs are unstable; deterministic source coordinates are not.
    return sorted(rows, key=lambda x: (x['file'], x['line'], x['column'], x['kind'], x['operation']))


def scan_all_with_failures(root):
    # Header translation units are an exploratory host view, not guest builds.
    # Failed standalone compilations remain visible rather than vanishing.
    runtime = Path('benchmarks/n64/g3_champ16k_runtime_v1')
    units = [UNIT] + sorted(p.relative_to(root) for p in (root / runtime).iterdir()
                            if p.suffix in ('.c', '.h') and not p.name.startswith('test_'))
    rows, failures = [], []
    for unit in units:
        try:
            found = scan(root, unit)
        except subprocess.CalledProcessError as exc:
            diagnostic = exc.stderr.splitlines()
            failures.append({'translation_unit': str(unit),
                             'diagnostic': diagnostic[0] if diagnostic else 'clang failed'})
            continue
        rows.extend(dict(row, translation_unit=str(unit)) for row in found)
    return (sorted(rows, key=lambda x: (x['translation_unit'], x['file'], x['line'], x['column'], x['kind'], x['operation'])),
            failures)


def scan_all(root):
    return scan_all_with_failures(root)[0]
