#!/usr/bin/env python3
"""Read-only VR4300 I-cache hot-set audit (16 KiB direct-mapped, 32 B lines, index = VA[13:5]).

Takes decode root functions, adds their transitive `jal` callees (minus a cold-path regex), and reports sizes, footprint vs 16 KiB,
every pairwise line conflict, and which conflicts are caller->callee call edges (the harmful kind: attention<->lrintf, +67 ms/token).
Whole-function granularity over-reports conflicts for large functions whose hot loop is a small span; --exit-on-edge-conflict gates
only on call-edge conflicts. Static analysis: it cannot see jalr targets or the dynamic hot span inside a function."""
from __future__ import annotations
import argparse, json, re, subprocess, sys
from pathlib import Path

CACHE_BYTES, LINE_BYTES = 16384, 32
LINES = CACHE_BYTES // LINE_BYTES
TC = '/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-'
DEFAULT_ROOTS = [  # decode-path roots shared by ROM A / X5 / MoE (e2e_core.c, t64_kernels, held-out main.c, MoE contract)
    'e_step', 'attention', 'gemv_with_quant', 'linear', 't64_norm_quant', 't64_rmsnorm', 't64_quantize_act', 't64_swiglu',
    't64_vec_add', 't64_kv_store', 't64_gemv_i4_q6', 't64_mat_get_code', 'rsp_gemv', 'rsp_key', 'rsp_val', 'cpu_key', 'cpu_val',
    't64_moe_ffn_override', 'route_pick', 'issue_expert', 'do_linear.isra.0', 'moe_issue', 't64_moe_after_layer']
# G3 visitor uses an inlined MoE path and callback dispatch rather than the
# legacy X5 MoE symbols. Callback roots must be explicit: jalr is invisible.
G3_VISITOR_ROOTS = DEFAULT_ROOTS[:-6] + [
    'g3_trained_route.constprop.0', 'moe_routes_ready', 'stream_prepare_layer',
    'visitor_guest_step', 'stage_hook', 'p5_pi_isr', 'chain_hw_start',
    'chain_hw_done', 'chain_hw_second']
COLD = r'printf|puts|fwrite|fputs|fputc|putc|sflush|swrite|malloc|calloc|realloc|_free_r|dtoa|telemetry|assert|exception|console|sc64aux|crash|abort|__sf|__ss|debug_|cart_|dfs_|ctors|snprintf|Balloc'
JAL = re.compile(r'^\s*([0-9a-f]+):\s+jal\s+([0-9a-f]+)\s+<([^>+]+)')
FUNC = re.compile(r'^([0-9a-f]+) <([^>]+)>:$')


def lines_of(addr: int, size: int) -> set[int]:
    return {(a >> 5) & (LINES - 1) for a in range(addr & ~(LINE_BYTES - 1), addr + max(size, 1), LINE_BYTES)}


def load(elf: Path, tc: str):
    nm = subprocess.check_output([tc + 'nm', '-S', '--defined-only', str(elf)], text=True)
    syms = {}
    for l in nm.splitlines():
        p = l.split()
        if len(p) == 4 and p[2] in 'tTwW':
            syms.setdefault(p[3], (int(p[0], 16), int(p[1], 16)))
    edges: dict[str, set[str]] = {}
    cur = None
    for l in subprocess.check_output([tc + 'objdump', '-d', '--no-show-raw-insn', str(elf)], text=True).splitlines():
        m = FUNC.match(l)
        if m:
            cur = m.group(2)
            continue
        m = JAL.match(l)
        if m and cur:
            edges.setdefault(cur, set()).add(m.group(3))
    return syms, edges


def audit(elf: Path, roots: list[str], cold: str = COLD, tc: str = TC) -> dict:
    syms, edges = load(elf, tc)
    cold_re = re.compile(cold)
    missing = [r for r in roots if r not in syms]
    hot, via, stack = {}, {}, [r for r in roots if r in syms]
    for r in stack:
        hot[r] = 'root'
    while stack:
        f = stack.pop()
        for c in sorted(edges.get(f, ())):
            if c in syms and c not in hot and not cold_re.search(c):
                hot[c] = f'callee of {f}'
                stack.append(c)
    funcs = {n: {'addr': syms[n][0], 'size': syms[n][1], 'why': w, 'lines': lines_of(*syms[n])} for n, w in hot.items()}
    occ: dict[int, list[str]] = {}
    for n, f in funcs.items():
        for i in f['lines']:
            occ.setdefault(i, []).append(n)
    pairs: dict[tuple[str, str], int] = {}
    for names in occ.values():
        for i, a in enumerate(sorted(names)):
            for b in sorted(names)[i + 1:]:
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
    edge_set = {(a, b) for a, cs in edges.items() for b in cs if a in funcs and b in funcs}
    conflicts = [{'a': a, 'b': b, 'shared_lines': n, 'call_edge': (a, b) in edge_set or (b, a) in edge_set}
                 for (a, b), n in sorted(pairs.items(), key=lambda kv: -kv[1])]
    used = len(occ)
    return {'schema': 'tensor64-icache-hotset-audit-v1', 'elf': str(elf), 'missing_roots': missing,
            'hot_functions': len(funcs), 'hot_bytes': sum(f['size'] for f in funcs.values()),
            'distinct_lines': used, 'footprint_bytes': used * LINE_BYTES, 'cache_bytes': CACHE_BYTES,
            'footprint_fraction': round(used * LINE_BYTES / CACHE_BYTES, 3),
            'lines_with_conflict': sum(1 for v in occ.values() if len(v) > 1),
            'conflicts': conflicts, 'call_edge_conflicts': [c for c in conflicts if c['call_edge']],
            'functions': {n: {'addr': f'0x{f["addr"]:08x}', 'size': f['size'], 'why': f['why']}
                          for n, f in sorted(funcs.items(), key=lambda kv: kv[1]['addr'])}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--elf', type=Path, required=True)
    ap.add_argument('--root', action='append', help='hot root symbol (repeatable); default = decode roots')
    ap.add_argument('--profile', choices=['g3-visitor'], help='select explicit roots for this runtime')
    ap.add_argument('--require-roots', action='store_true', help='fail when any requested root is absent')
    ap.add_argument('--cold', default=COLD, help='regex of callees excluded from the hot closure')
    ap.add_argument('--toolchain-prefix', default=TC)
    ap.add_argument('--exit-on-edge-conflict', action='store_true', help='exit 1 only for caller/callee conflicts')
    ap.add_argument('--exit-on-any-conflict', action='store_true')
    ap.add_argument('--baseline', type=Path, help='JSON list of accepted "a:b" call-edge conflicts; exit 1 only on new ones')
    a = ap.parse_args()
    if a.root and a.profile:
        ap.error('--root and --profile are mutually exclusive')
    roots = a.root or (G3_VISITOR_ROOTS if a.profile == 'g3-visitor' else DEFAULT_ROOTS)
    rep = audit(a.elf, roots, a.cold, a.toolchain_prefix)
    print(json.dumps(rep, indent=1, sort_keys=True))
    if a.require_roots and rep['missing_roots']:
        print('Missing hot roots: ' + ', '.join(rep['missing_roots']), file=sys.stderr)
        return 1
    if a.baseline:
        ok = set(json.loads(a.baseline.read_text()))
        new = [c for c in rep['call_edge_conflicts'] if f"{c['a']}:{c['b']}" not in ok and f"{c['b']}:{c['a']}" not in ok]
        for c in new:
            print(f"NEW call-edge I-cache conflict: {c['a']}:{c['b']} ({c['shared_lines']} lines)", file=sys.stderr)
        return 1 if new else 0
    if a.exit_on_any_conflict and rep['conflicts']:
        return 1
    return 1 if a.exit_on_edge_conflict and rep['call_edge_conflicts'] else 0


if __name__ == '__main__':
    sys.exit(main())
