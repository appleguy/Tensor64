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
from optimize import InfeasiblePlacement, solve  # noqa: E402
from fractions import Fraction  # noqa: E402

D_MODEL = 512
HEAD_RANK = 128
ROW_BYTES = 272            # i4 row 256 B + eight Q0.15 scales (EXPORT_ABI g3_rows.bin)
A_BYTES = 32768 + 256      # z3_head A [128,512] codes + scales (independent of V)
POLICY = 7_597_480
PHYSICAL_RDRAM = 8_388_608
SC64_SDRAM = 58_720_256
BASE_VOCAB = 16_384
BASE_HIGHWATER = 7_579_584  # two physical baseline captures, B1/B2
BASE_HEAD_B = BASE_VOCAB * 129 // 2  # B codes + one Q0.15 scale per row
BASE_OUTPUT_BUFFERS = 8 * BASE_VOCAB  # e_state logits[float] + q6[int32]
# The old input removed only 4V and then added the already resident A+B head.
CORE_REST = BASE_HIGHWATER - A_BYTES - BASE_HEAD_B - BASE_OUTPUT_BUFFERS
MS_PER_TICK = 1000 / 46_875_000
V4 = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v4')
V3 = Path('/Volumes/Vault/Agentic/Tensor64/working')
CAND = ([('P16 (current)', V3 / 'bpe-16384'), ('I12', V3 / 'bpe-12288')] +
        [(f'{t}-{n}', V4 / f'{t}-{n}') for t in ('Nemotron3.5', 'LFM2.5', 'Qwen3.6', 'Ling3.0', 'Granite4.1', 'Mellum2')
         for n in (4096, 8192, 16384)])
V5 = Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v5_tc')  # build_tc_tokenizers.py, receipts + ABI checks
TC = [(f'{t}-TC{n}', V5 / f'{t}-TC{n}') for t in ('Gemma4', 'Xing4.0') for n in (4096, 8192, 16384)]


def pi_v2_ticks(size):
    """Same law as codesign.tick_e2e.service_catalog.pi_v2_ticks (that module needs simpy)."""
    t = Fraction(57967, 1000) + Fraction(2407765, 1000000) * size
    return -(-t.numerator // t.denominator)


def pi_v2_linear_ticks(size):
    """Unrounded linear PI-v2 service cost used by optimize.solve's objective."""
    return 57.967 + 2.407765 * size


def tables(path):
    path = path if path.suffix == '.json' else path / 'tokenizer.json'
    doc = json.loads(path.read_text())
    m = doc['model']
    special = {v['content'] for v in doc['added_tokens'] if v['special']}
    dec = bytelevel_decoder()
    pool = sum(len(t.encode()) if t in special else len(bytes(dec[c] for c in t)) for t in m['vocab'])
    return len(m['vocab']), len(m['merges']), pool


def cost_from_inventory(name, v, merges, pool):
    merges_b, offs_b, byteid_b = 8 * merges, 4 * (v + 1), 2 * 256
    rows_b, headb_b = v * ROW_BYTES, v * 64 + v // 2
    objs = []

    def add(i, size, bpt=0, req=0, tier=None, evidence='STATIC'):
        obj = dict(id=i, size_bytes=size, alignment_bytes=64, live_phases=['decode'], bytes_per_token=bpt,
                   requests_per_token=req, access_evidence=evidence)
        if tier:
            obj['fixed_tier'] = tier
        objs.append(obj)

    add('core_rest', CORE_REST, tier='rdram', evidence='MEASURED')
    add('head_a', A_BYTES, tier='rdram')
    add('head_b', headb_b, tier='rdram')
    add('logits_f32', 4 * v, tier='rdram')
    add('q6_i32', 4 * v, tier='rdram')
    # The ROM keeps z3_head.bin as a cart asset and load_asset copies it to RDRAM.
    add('head_source_asset', A_BYTES + headb_b, tier='cart_rom')
    add('embed_rows', rows_b, ROW_BYTES, 1, tier='cart_rom')
    add('tok_merges', merges_b, tier='cart_rom')
    add('tok_offsets', offs_b, 8, 1, tier='cart_rom')
    add('tok_pool', pool, max(1, round(pool / v)), 1, tier='cart_rom')  # mean piece length/token
    add('byte_id_map', byteid_b, tier='cart_rom')
    base_spec = dict(phases=['decode'], capacities=dict(rdram=POLICY, cart_rom=SC64_SDRAM), objects=objs)
    requested_rdram = CORE_REST + A_BYTES + headb_b + 8 * v
    def run_layout(rdram_capacity, rdram_policy):
        spec = dict(base_spec, capacities=dict(rdram=rdram_capacity, cart_rom=SC64_SDRAM),
                    rdram_policy_bytes=rdram_policy)
        try:
            return solve(spec)
        except InfeasiblePlacement:
            return None

    strict = run_layout(POLICY, POLICY)
    physical = run_layout(PHYSICAL_RDRAM, PHYSICAL_RDRAM)
    tier = {p['id']: p['tier'] for p in strict['placements']} if strict else {}
    row_ticks = pi_v2_linear_ticks(ROW_BYTES)
    detok_ticks = pi_v2_linear_ticks(8) + pi_v2_linear_ticks(max(1, round(pool / v)))
    sc64_tables_rows = rows_b + merges_b + offs_b + pool + byteid_b
    head_source = A_BYTES + headb_b
    return dict(name=name, vocab=v, merges=merges, pool_b=pool, merges_b=merges_b, offsets_b=offs_b,
                embed_rows_b=rows_b, head_a_b=A_BYTES, head_b_b=headb_b,
                logits_f32_b=4 * v, q6_i32_b=4 * v, rdram_requested_b=requested_rdram,
                rdram_free_b=POLICY - requested_rdram, rdram_physical_margin_b=PHYSICAL_RDRAM - requested_rdram,
                sc64_rows_and_token_tables_b=sc64_tables_rows, sc64_head_source_b=head_source,
                sc64_task_assets_b=sc64_tables_rows + head_source,
                strict_layout_status=(strict or {}).get('status', 'INFEASIBLE'),
                physical_layout_status=(physical or {}).get('status', 'INFEASIBLE'), tier=tier,
                resident=sorted(k for k, t in tier.items() if t == 'rdram' and k != 'core_rest'),
                input_row_pi_bytes_per_token=ROW_BYTES, input_row_pi_ms_per_token=row_ticks * MS_PER_TICK,
                tokenizer_detok_pi_bytes_per_token=8 + max(1, round(pool / v)),
                tokenizer_detok_pi_ms_per_token=detok_ticks * MS_PER_TICK,
                placer_pi_ms_per_token=(row_ticks + detok_ticks) * MS_PER_TICK)


def cost(name, path):
    return cost_from_inventory(name, *tables(path))


if __name__ == '__main__':
    rows = [cost(n, p) for n, p in CAND + TC]
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r['name'], r['vocab'], r['rdram_free_b'], round(r['placer_pi_ms_per_token'], 3), ','.join(r['resident']) or '-')


def streamed_head_layout(name, v, merges, pool):
    """Hypothetical full B-head scan via an 8 KiB RDRAM stage; no runtime implied."""
    chunk = 8192
    head_b = v * 129 // 2
    row = cost_from_inventory(name, v, merges, pool)
    objects = []
    def add(id, size, tier, bpt=0, req=0):
        objects.append(dict(id=id, size_bytes=size, alignment_bytes=64,
                            live_phases=['decode'], bytes_per_token=bpt,
                            requests_per_token=req, fixed_tier=tier,
                            access_evidence='ESTIMATED'))
    add('core_rest', CORE_REST, 'rdram')
    add('head_a', A_BYTES, 'rdram')
    add('logits_f32', 4*v, 'rdram')
    add('q6_i32', 4*v, 'rdram')
    add('head_stage', chunk, 'rdram')
    add('head_source_asset', A_BYTES + head_b, 'cart_rom', head_b, (head_b + chunk-1)//chunk)
    add('embed_rows', row['embed_rows_b'], 'cart_rom', ROW_BYTES, 1)
    add('tok_merges', row['merges_b'], 'cart_rom')
    add('tok_offsets', row['offsets_b'], 'cart_rom', 8, 1)
    add('tok_pool', pool, 'cart_rom', max(1, round(pool/v)), 1)
    add('byte_id_map', 512, 'cart_rom')
    result = solve(dict(phases=['decode'], capacities=dict(rdram=POLICY, cart_rom=SC64_SDRAM), objects=objects))
    head_ms = ((head_b + chunk-1)//chunk * 57.967 + 2.407765*head_b) * MS_PER_TICK
    return dict(vocab=v, name=name, rdram_bytes=CORE_REST+A_BYTES+8*v+chunk,
                scoped_cart_bytes=row['sc64_task_assets_b'], head_b_bytes_per_token=head_b,
                head_requests_per_token=(head_b+chunk-1)//chunk, head_stage_bytes=chunk,
                embedding_pi_ms=row['input_row_pi_ms_per_token'],
                detokenization_pi_ms=row['tokenizer_detok_pi_ms_per_token'],
                head_pi_ms=head_ms, placements=result['placements'], status=result['status'])
