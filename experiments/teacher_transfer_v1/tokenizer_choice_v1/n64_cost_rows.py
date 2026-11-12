#!/usr/bin/env python3
"""N64 cost row per candidate tokenizer (t-train.8 x b-7bk.5).

Table sizes come from the real tokenizer.json files and the g3 export ABI
(benchmarks/n64/g3_champ16k_runtime_v1/EXPORT_ABI.md, stage_visitor_tokenizer.py);
tier placement comes from codesign/rdram_placer.optimize.solve; PI cost uses
the pi_v2 law (codesign/tick_e2e/service_catalog.py). Run from the repo root with
/Volumes/NVM/AI_Agent_Runtime/venvs/t64-rdram-placer/bin/python.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'codesign' / 'rdram_placer')]
from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder  # noqa: E402
from optimize import solve  # noqa: E402
from fractions import Fraction  # noqa: E402

D_MODEL = 512
HEAD_RANK = 128
ROW_BYTES = 272            # i4 row 256 B + eight Q0.15 scales (EXPORT_ABI g3_rows.bin)
A_BYTES = 32768 + 256      # z3_head A [128,512] codes + scales (independent of V)
POLICY = 7_597_480
BASE_HIGHWATER = 7_583_224  # SPEED_PROFILE: sampled, 16K champion default mode
LOGITS_16K = 4 * 16384
MS_PER_TICK = 1000 / 46_875_000
V4 = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v4')
V3 = Path('/Volumes/Vault/Agentic/Tensor64/working')
CAND = ([('P16 (current)', V3 / 'tokenizer_choice_bakeoff_v2/ind-16384'), ('I12', V3 / 'tokenizer_choice_bakeoff_v2/ind-12288')] +
        [(f'{t}-{n}', V4 / f'{t}-{n}') for t in ('Nemotron3.5', 'LFM2.5', 'Qwen3.6', 'Ling3.0', 'Granite4.1', 'Mellum2')
         for n in (4096, 8192, 16384)])
V5 = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v5_tc')  # build_tc_tokenizers.py, receipts + ABI checks
TC = [(f'{t}-TC{n}', V5 / f'{t}-TC{n}') for t in ('Gemma4', 'Xing4.0') for n in (4096, 8192, 16384)]


def pi_v2_ticks(size):
    """Same law as codesign.tick_e2e.service_catalog.pi_v2_ticks (that module needs simpy)."""
    t = Fraction(57967, 1000) + Fraction(2407765, 1000000) * size
    return -(-t.numerator // t.denominator)


def tables(path):
    path = path if path.suffix == '.json' else path / 'tokenizer.json'
    doc = json.loads(path.read_text())
    m = doc['model']
    special = {v['content'] for v in doc['added_tokens'] if v['special']}
    dec = bytelevel_decoder()
    pool = sum(len(t.encode()) if t in special else len(bytes(dec[c] for c in t)) for t in m['vocab'])
    return len(m['vocab']), len(m['merges']), pool


def cost(name, path):
    v, merges, pool = tables(path)
    merges_b, offs_b, byteid_b = 8 * merges, 4 * (v + 1), 2 * 256
    rows_b, headb_b = v * ROW_BYTES, v * 64 + v // 2
    objs = []

    def add(i, size, bpt, req, ph=('decode',)):
        objs.append(dict(id=i, size_bytes=size, alignment_bytes=64, live_phases=list(ph), bytes_per_token=bpt,
                         requests_per_token=req, access_evidence='STATIC'))
    objs.append(dict(id='core_rest', size_bytes=BASE_HIGHWATER - LOGITS_16K, alignment_bytes=64, live_phases=['decode'],
                     bytes_per_token=0, requests_per_token=0, access_evidence='MEASURED', pinned=True, fixed_tier='rdram'))
    objs.append(dict(id='logits', size_bytes=4 * v, alignment_bytes=64, live_phases=['decode'], bytes_per_token=0,
                     requests_per_token=0, access_evidence='STATIC', pinned=True, fixed_tier='rdram'))
    add('embed_rows', rows_b, ROW_BYTES, 1)
    add('head_a', A_BYTES, A_BYTES, 1)
    add('head_b', headb_b, headb_b, 1)
    add('tok_offsets', offs_b, 8, 1)
    add('tok_pool', pool, max(1, round(pool / v)), 1)   # mean piece length per emitted token
    spec = dict(phases=['decode'], capacities=dict(rdram=POLICY, cart_rom=58_720_256), objects=objs)
    r = solve(spec)
    tier = {p['id']: p['tier'] for p in r['placements']}
    ticks = r['pi_ticks_per_token']
    return dict(name=name, vocab=v, merges=merges, pool_b=pool, merges_b=merges_b, offsets_b=offs_b,
                embed_rows_b=rows_b, head_a_b=A_BYTES, head_b_b=headb_b, logits_b=4 * v,
                rdram_free_b=POLICY - BASE_HIGHWATER + LOGITS_16K - 4 * v,
                tier=tier, resident=sorted(k for k, t in tier.items() if t == 'rdram' and k not in ('core_rest', 'logits')),
                full_resident_b=rows_b + headb_b + A_BYTES + offs_b + pool, stream_b_per_token=headb_b + A_BYTES + ROW_BYTES,
                unembed_pi_ms=(pi_v2_ticks(headb_b) + pi_v2_ticks(A_BYTES)) * MS_PER_TICK,
                detok_pi_ms=(pi_v2_ticks(8) + pi_v2_ticks(max(1, round(pool / v)))) * MS_PER_TICK,
                placer_pi_ms_per_token=ticks * MS_PER_TICK)


if __name__ == '__main__':
    rows = [cost(n, p) for n, p in CAND + TC]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r['name'], r['vocab'], r['rdram_free_b'], round(r['placer_pi_ms_per_token'], 3), ','.join(r['resident']) or '-')
