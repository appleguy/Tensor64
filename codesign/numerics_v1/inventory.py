#!/usr/bin/env python3
"""Generate an explicitly incomplete source/steady-state Tick inventory.

Lexical sightings are NOT dynamic operations. Unresolved counts, placements,
and costs remain unknown rather than being inferred from source spelling.
"""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path('benchmarks/n64/g3_champ16k_runtime_v1')
OUT = Path('codesign/numerics_v1')
TICK = Path('codesign/tick_e2e/g3_unpriced_services.json')
SHARED = tuple(Path('benchmarks/n64/e2e_decoder_v1') / n for n in ('e2e_core.c', 'e2e_core.h', 'g3_trained_router.h'))
# Preserve newlines so source locators survive comment and string masking.
MASK = re.compile(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)
FLOAT = re.compile(r'\b(?:float|double)\b|\b(?:sqrt|exp|log|pow|tanh|sin|cos|fabs|floor|ceil|round|lrint|isfinite)(?:f|l)?\s*\(|(?<![\w.])(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)(?:[eE][+-]?\d+)?[fFlL]?(?!\w)')
CAST = re.compile(r'\(\s*(?:float|double|(?:u?int(?:8|16|32|64)_t)|int|unsigned|long|short)\s*\)')


def mask(text):
    return MASK.sub(lambda m: ''.join('\n' if c == '\n' else ' ' for c in m.group()), text)


def scan(root=ROOT):
    rows = []
    paths = [p for p in (root / RUNTIME).iterdir() if p.suffix in ('.h', '.c', '.S') and p.is_file()]
    paths += [root / p for p in SHARED if (root / p).is_file()]
    for path in sorted(paths):
        original = path.read_text().splitlines()
        clean = mask(path.read_text()).splitlines()
        for no, (line, code) in enumerate(zip(original, clean), 1):
            matches = list(FLOAT.finditer(code))
            # Integer casts are only float-conversion candidates; require manual typing.
            if not matches and not CAST.search(code):
                continue
            kinds = sorted({('cast_candidate' if CAST.search(code) else 'float_sighting'),
                            *(['libm_call'] if any('(' in m.group() for m in matches) else [])})
            rows.append({'file': str(path.relative_to(root)), 'line': no,
                         'source': line.strip(), 'classes': kinds,
                         'scope': 'test_or_host' if path.name.startswith('test_') or path.name.startswith('host_') else 'unresolved_build_path',
                         'unit': 'UNKNOWN', 'format': 'UNKNOWN', 'operand_location': 'UNKNOWN',
                         'count_per_token': None, 'cost': 'UNPRICED'})
    return rows


def generate(root=ROOT):
    from codesign.numerics_v1.tick_inventory import summarize
    from codesign.numerics_v1.rsp_inventory import scan as scan_rsp
    from codesign.numerics_v1.typed_inventory import scan_all as scan_typed
    data = json.loads((root / TICK).read_text())
    events = []
    for entry in data['unpriced']:
        events.append({'operation': entry['operation'], 'resources': entry['resources'],
                       'source': entry['source'], 'count_per_token': len(entry['events']),
                       'cost': 'UNPRICED', 'scope': 'partial steady-state Tick graph'})
    events.sort(key=lambda x: (x['operation'], x['resources'], x['source']))
    return {'schema': 'tensor64.numerics.inventory.v1',
            'limitations': ['Lexical sightings are not runtime op counts; float expressions without lexical markers may be missed; included shared sources are not a complete dependency closure.',
                            'Test, host, dead and conditional code are not distinguished from active guest code.',
                            'Tick graph is incomplete; prices and physical trace linkage are not inferred.'],
            'source_rows': scan(root), 'typed_host_operations': scan_typed(root), 'rsp_source_opcodes': scan_rsp(root), 'tick_unpriced_events': events,
            'tick_graph': summarize(),
            'tick_omissions': data['omissions']}


def markdown(doc):
    out = ['# G3 numerics inventory (incomplete)', '', *['- ' + s for s in doc['limitations']],
           '', '## Source sightings', '', '| File:line | Classes | Code | Count/token | Cost |', '|---|---|---|---|---|']
    for r in doc['source_rows']:
        code = r['source'].replace('|', '&#124;').replace('`', "'")
        out.append(f"| {r['file']}:{r['line']} | {', '.join(r['classes'])} | `{code}` | unknown | UNPRICED |")
    out += ['', '## Unpriced Tick operation groups', '', '| Operation | Resources | Events/token in partial graph | Cost |', '|---|---|---:|---|']
    for e in doc['tick_unpriced_events']:
        out.append(f"| {e['operation']} | {', '.join(e['resources'])} | {e['count_per_token']} | UNPRICED |")
    out += ['', '## Shared decoder: typed host AST operations', '',
            'Host clang -x c -std=c11 preprocessing; translation unit shown in JSON. Not a staged MIPS build or a dynamic count.', '',
            '| File:line:column | Function | Expression | Result | Unit | Count/token | Cost |', '|---|---|---|---|---|---|---|']
    for r in doc['typed_host_operations']:
        out.append(f"| {r['file']}:{r['line']}:{r['column']} | {r['function']} | {r['kind']} `{r['operation']}` | {r['result_type']} | {r['unit']} | unknown | UNPRICED |")
    out += ['', '## RSP assembly source opcodes', '',
            'Static mnemonic occurrences only: macros, branches and runtime iterations are not expanded; no timing is inferred.', '',
            '| File | Opcode | Class | Unit | Source occurrences | Count/token |', '|---|---|---|---|---:|---|']
    for r in doc['rsp_source_opcodes']:
        out.append(f"| {r['file']} | {r['opcode']} | {r['class']} | {r['unit']} | {r['source_occurrences']} | unknown |")
    tick = doc['tick_graph']
    out += ['', '## Partial Tick event inventory (not exclusive wall time)', '',
            f"{tick['total_events']} events, {tick['priced_events']} conditional service predictions; no total latency or time coverage is implied.", '',
            '| Operation | Unit | Format | Operand location | Events/token | Priced | Predicted CP0 ticks |', '|---|---|---|---|---:|---:|---:|']
    for r in tick['groups']:
        cost = r['sum_priced_cp0_ticks'] if r['sum_priced_cp0_ticks'] is not None else 'UNPRICED'
        out.append(f"| {r['operation']} | {r['unit']} | {r['format']} | {r['operand_location']} | {r['count_per_token']} | {r['priced_event_count']} | {cost} |")
    return '\n'.join(out) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    doc = generate()
    outputs = {'inventory.json': json.dumps(doc, indent=2, ensure_ascii=False) + '\n', 'inventory.md': markdown(doc)}
    for name, contents in outputs.items():
        path = ROOT / OUT / name
        if args.check:
            if not path.exists() or path.read_text() != contents:
                raise SystemExit(f'{path}: stale; regenerate inventory')
        else:
            path.write_text(contents)
    print(f"{len(doc['source_rows'])} source sightings; {len(doc['tick_unpriced_events'])} unpriced Tick groups")

if __name__ == '__main__':
    main()
