"""Frontier runner: one arm -> cycles (HOST/EMULATOR), IMEM body bytes, DMA bytes.

Arms come from three places: the incumbent, a winner JSON under an `--outdir`
search directory, or the int8 rewrite module.  The int8 arms change the DMEM
weight blob, so their tile images patch the expected DMEM the same way before
the corpus comparison; the C reference still computes the expected output from
the original int4 codes, which is the bit-exactness contract.

Usage:
  frontier_runner.py --engine-dir DIR --outdir FRONTIER_DIR --cycles-only
  frontier_runner.py --engine-dir DIR --outdir FRONTIER_DIR --corpus 10059
"""
import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'verify'))

from codesign.rsp_superopt.verify.target import Target, incumbent, encode, image, OUT, WEIGHT, CONST
from codesign.rsp_superopt.verify.tiles import tiles
from codesign.rsp_superopt.verify import rsp_equiv
from codesign.rsp_superopt.verify.engines import Ares, References
from codesign.rsp_superopt.search.model import Profiler, listing
from codesign.rsp_superopt.search import int8_body as i8

ARMS = {
    'a0-baseline': {'kind': 'incumbent'},
    'a1-reorder': {'kind': 'winner', 'path': str(ROOT / 'codesign/rsp_superopt/search/winners/w1.json')},
    'b1-u2': {'kind': 'search', 'dir': 'u2'},
    'c1-u4': {'kind': 'search', 'dir': 'u4'},
    'd1-int8': {'kind': 'search', 'dir': 'i8-s7919'},
    'd2-int8-u2': {'kind': 'search', 'dir': 'i8u2'},
    'd3-int8-u4': {'kind': 'search', 'dir': 'i8u4'},
}

WEIGHT_BYTES = {'int4': 1024, 'int8': 2048}
ACT_BYTES = 128


def winner_words(path):
    d = json.loads(Path(path).read_text())
    w = d['winners'][0] if 'winners' in d else d
    return w['words'], w['assembly'], w.get('candidate')


def arm_target(name, research):
    spec = ARMS[name]
    inc = incumbent('batch')
    if spec['kind'] == 'incumbent':
        return inc, 'int4'
    if spec['kind'] == 'winner':
        words, asm, cand = winner_words(spec['path'])
    else:
        words, asm, cand = winner_words(research / spec['dir'] / 'search.json')
    t = Target('batch', asm, words, inc.source_sha256)
    fmt = 'int8' if name.startswith('d') else 'int4'
    return t, fmt


def code_at(tile, row, c):
    off = (row // 8) * 256 + (c // 4) * 16 + (row % 8) * 2
    return (int.from_bytes(tile.weights[off:off + 2], 'big') >> (4 * (c % 4))) & 15


def int8_image(tile, initial):
    d = bytearray(initial)
    for it in range(4):
        for p in range(32):
            for r in range(8):
                row = it * 8 + r
                d[WEIGHT + it * 512 + p * 16 + 2 * r] = code_at(tile, row, 2 * p) + 120
                d[WEIGHT + it * 512 + p * 16 + 2 * r + 1] = code_at(tile, row, 2 * p + 1) + 120
    d[0x290:0x294] = (sum(tile.act) * i8.BIAS_SCALE & 0xffffffff).to_bytes(4, 'big')
    d[CONST:CONST + 16] = (i8.BYTE_MASK.to_bytes(2, 'big')) * 8
    return bytes(d)


def patched_expected(tile, fmt):
    exp = bytearray(tile.expected('batch'))
    if fmt == 'int8':
        exp[:] = int8_image(tile, bytes(exp))
        exp[OUT:OUT + 128] = tile.expected('batch')[OUT:OUT + 128]
    return bytes(exp)


def corpus_verify(arm, target, fmt, engine, count):
    ares = Ares(engine / 'ares_equiv.dylib')
    refs = References(engine / 'references.dylib')
    program = image(target)
    base_program = image(incumbent('batch'))
    mism = 0
    ts = list(tiles(1996, count))
    for i, tile in enumerate(ts):
        initial = int8_image(tile, tile.initial('batch')) if fmt == 'int8' else tile.initial('batch')
        expected = patched_expected(tile, fmt)
        py = rsp_equiv.execute(program, initial)
        emu = ares.execute(program, initial)
        if py.dmem != expected or emu.dmem != expected:
            mism += 1
            if mism <= 3:
                first = next(j for j in range(4096) if emu.dmem[j] != expected[j]) if emu.dmem != expected else -1
                print(json.dumps({'arm': arm, 'tile': i, 'label': tile.label,
                                  'interpreter_bad': py.dmem != expected,
                                  'ares_bad': emu.dmem != expected,
                                  'first_diff': hex(first) if first >= 0 else None}), flush=True)
        if (i + 1) % 1000 == 0:
            print(json.dumps({'arm': arm, 'progress': i + 1, 'mismatches': mism}), flush=True)
    return {'arm': arm, 'requested_random': count, 'checked_total': len(ts),
            'mismatches': mism, 'pass': mism == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine-dir', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--research', default='/Volumes/sNVM/workspaces/Tensor64/research/c2k-enhancement-20261210/n64-opt-kernel-20261210')
    ap.add_argument('--arm', action='append', choices=sorted(ARMS))
    ap.add_argument('--corpus', type=int, default=0)
    ap.add_argument('--cycles-only', action='store_true')
    a = ap.parse_args()
    engine, research, out = Path(a.engine_dir), Path(a.research), Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    table_path = out / 'frontier.json'
    table = json.loads(table_path.read_text()) if table_path.exists() else {'schema': 'rsp-frontier/v1', 'arms': {}}
    prof = Profiler(engine / 'profile.dylib')
    for arm in (a.arm or sorted(ARMS)):
        target, fmt = arm_target(arm, research)
        words = target.words
        tiles3 = list(tiles(1996, 3))
        cyc = []
        for tile in tiles3:
            init = int8_image(tile, tile.initial('batch')) if fmt == 'int8' else tile.initial('batch')
            r, _ = prof.execute(target, words, init)
            cyc.append(r['cycles'])
        row = table['arms'].get(arm, {})
        row.update({
            'instructions': len(words),
            'body_bytes': 4 * len(words),
            'ares_cycles_per_iteration': cyc,
            'weight_bytes_per_tile': WEIGHT_BYTES[fmt],
            'dma_bytes_per_tile': WEIGHT_BYTES[fmt] + ACT_BYTES,
            'format': fmt,
            'candidate_sha256': hashlib.sha256(b''.join(w.to_bytes(4, 'big') for w in words)).hexdigest(),
            'evidence': 'SIM=encoded words; HOST+EMULATOR=Ares cycles (no hardware timing)',
        })
        if a.corpus:
            row['corpus'] = corpus_verify(arm, target, fmt, engine, a.corpus)
        table['arms'][arm] = row
        table_path.write_text(json.dumps(table, indent=1) + '\n')
        print(json.dumps(row))


if __name__ == '__main__':
    main()
