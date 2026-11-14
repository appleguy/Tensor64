"""Capacity sweep: widen the shipped G2-B core/experts under a 1000 ms/token ceiling.

Stage 1 is analytic (bytes, PI floor, RDRAM, SC64 SDRAM, SD). Stage 2 replays the
validated Tick two-token graph with geometry-scaled prices (tick_scale.py) under
the lower/upper group profiles. Every non-shipped row is SIM-UNVALIDATED /
EXTRAPOLATED; the shipped row is the calibration point.

Usage (repo root):  PYTHONPATH=. python3 -m codesign.capacity_1000.sweep [--quick] [--workers N]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import time
from dataclasses import asdict, replace
from pathlib import Path

from . import model as M
from .model import REFERENCE, Geometry
from .tick_scale import PHYSICAL_ANCHOR_MS

LIMIT_MS = 1000.0
OUT = Path(__file__).resolve().parent / 'results'
SHIPPED_UPPER_MS = 809.845867         # Tick upper profile at the shipped geometry (analyze_ring_prefetch cadence)
GRID = {
    'd_model': (512, 640, 768),
    'ffn_shared': (448, 576, 704, 832, 960, 1088, 1216, 1344, 1472, 1600),
    'ffn_expert': (384, 512, 640, 768, 896, 1024, 1152, 1280),
    'head_rank': (128, 192, 256),
    'slots': ((3, 3), (3, 2), (2, 2)),
    'experts': (4, 6, 8, 10, 12, 14, 16),
    'engram_lookups': (8, 12, 16),
    'embed_on_sd': (False, True),
}
QUICK = {**GRID, 'd_model': (512, 640), 'ffn_shared': (704, 960, 1216), 'ffn_expert': (640, 896, 1152),
         'head_rank': (128,), 'slots': ((3, 3), (3, 2)), 'experts': (6, 10, 14), 'engram_lookups': (8,)}
_CTX: dict = {}


def time_key(g: Geometry) -> tuple:
    return (g.d_model, g.kv_dim, g.ffn_shared, g.ffn_expert, g.head_rank, g.ctx, g.shared_slots,
            g.expert_slots, g.engram_dim, g.vocab)


def key_geometry(key: tuple) -> Geometry:
    d, kv, fs, fe, hr, ctx, ss, es, eng, vocab = key
    return Geometry(d_model=d, kv_dim=kv, ffn_shared=fs, ffn_expert=fe, head_rank=hr, ctx=ctx,
                    shared_slots=ss, expert_slots=es, engram_dim=eng, vocab=vocab)


def timing_keys(grid: dict) -> list[tuple]:
    keys = []
    for d, fs, fe, hr, (ss, es) in itertools.product(grid['d_model'], grid['ffn_shared'], grid['ffn_expert'],
                                                     grid['head_rank'], grid['slots']):
        g = Geometry(d_model=d, ffn_shared=fs, ffn_expert=fe, head_rank=hr, shared_slots=ss, expert_slots=es)
        try:
            g.validate()
        except ValueError:
            continue
        keys.append(time_key(g))
    return keys


def stage1_ok(key: tuple, grid: dict) -> bool:
    """A timing key is worth a Tick replay if its PI floor clears the ceiling and some expert count fits."""
    g = key_geometry(key)
    if M.pi_floor_ms(g) > LIMIT_MS:
        return False
    smallest = replace(g, experts=min(grid['experts']), embed_on_sd=True)
    return M.fits(smallest)['rdram_ok_stretch'] and M.fits(smallest)['sdram_ok']


def _worker(job):
    key, profile = job
    ref = _CTX[(key[6], key[7])]
    out = ref.cadence(profile, key_geometry(key))
    return key, profile, out['cadence_ms'], out['load_ms']


def evaluate_keys(keys: list[tuple], profiles=('lower', 'upper'), workers: int = 12) -> dict:
    """Tick cadence per (key, profile). Builds one reference graph per ring variant, then forks workers."""
    from .tick_scale import RefTick
    for variant in sorted({(k[6], k[7]) for k in keys} | {(3, 3)}):
        if variant not in _CTX:
            t = time.time()
            _CTX[variant] = RefTick(*variant)
            print(f'built ring variant {variant} in {time.time() - t:.0f}s', flush=True)
    jobs = [(k, p) for k in keys for p in profiles]
    results = {}
    start = time.time()
    with mp.get_context('fork').Pool(workers) as pool:
        for i, (key, profile, ms, load) in enumerate(pool.imap_unordered(_worker, jobs, chunksize=2), 1):
            results[(key, profile)] = {'ms': ms, 'load': load}
            if i % 200 == 0:
                print(f'  replayed {i}/{len(jobs)} ({time.time() - start:.0f}s)', flush=True)
    return results


def binding_label(load: dict, cadence: float) -> str:
    """Resource with the largest priced load per token (PI bytes, RSP compute, CPU, SP DMA)."""
    names = {'pi': 'PI bytes', 'rsp': 'RSP compute', 'cpu': 'CPU work', 'sp_dma': 'SP DMA'}
    top = max(('pi', 'rsp', 'cpu', 'sp_dma'), key=lambda r: load.get(r, 0.0))
    return f'{names[top]} ({100 * load[top] / cadence:.0f}% of cadence)'


def row_for(g: Geometry, tick: dict, shipped_lower: float) -> dict:
    fit = M.fits(g)
    upper, lower = tick['upper'], tick['lower']
    extra = M.sd_extra_ms(g)
    p = M.params(g)
    ms_upper = upper['ms'] + extra
    tier = 'strict' if fit['rdram_ok_strict'] else 'stretch' if fit['rdram_ok_stretch'] else 'over'
    return {
        'd_model': g.d_model, 'n_heads': g.n_heads, 'kv_dim': g.kv_dim, 'ffn_shared': g.ffn_shared,
        'ffn_expert': g.ffn_expert, 'experts': g.experts, 'head_rank': g.head_rank,
        'ring_shared': g.shared_slots, 'ring_expert': g.expert_slots, 'engram_lookups': g.engram_lookups,
        'embed_on_sd': g.embed_on_sd,
        'shared_bytes': M.shared_bytes(g), 'expert_bytes': M.expert_bytes(g),
        'stream_bytes_token': M.stream_bytes_per_token(g), 'pi_floor_ms': round(M.pi_floor_ms(g), 3),
        'ms_lower': round(lower['ms'] + extra, 3), 'ms_upper': round(ms_upper, 3),
        'ms_anchored': round(ms_upper - (SHIPPED_UPPER_MS - PHYSICAL_ANCHOR_MS), 3),
        'binding_time': binding_label(upper['load'], upper['ms']),
        'rdram_bytes': fit['rdram_bytes'], 'rdram_strict_headroom': fit['rdram_strict_headroom'],
        'rdram_tier': tier, 'sdram_bytes': fit['sdram_bytes'], 'sdram_headroom': fit['sdram_headroom'],
        'sdram_ok_worst': fit['sdram_ok_worst'], 'builder_gap_unplaceable': fit['builder_gap_unplaceable'],
        'sd_bytes_token': M.sd_bytes_per_token(g), 'active_params': p['active'], 'total_params': p['total'],
        'pi_domain_flags': ';'.join(M.pi_domain_flags(g)),
    }


def expand(tick: dict, grid: dict) -> list[dict]:
    """Rows for every expert count / embedding placement / Engram lookup choice of each replayed key."""
    rows = []
    keys = sorted({k for (k, _p) in tick})
    for key in keys:
        t = {'lower': tick[(key, 'lower')], 'upper': tick[(key, 'upper')]}
        base = key_geometry(key)
        for e, emb, lk in itertools.product(grid['experts'], grid['embed_on_sd'], grid['engram_lookups']):
            g = replace(base, experts=e, embed_on_sd=emb, engram_lookups=lk)
            fit = M.fits(g)
            if not (fit['rdram_ok_stretch'] and fit['sdram_ok']):
                continue
            rows.append(row_for(g, t, 0.0))
    return rows


def feasible(row: dict, strict_only: bool) -> bool:
    """Time ceiling, a placeable and prefix-shift-robust SDRAM image, and an RDRAM tier."""
    ok = row['ms_upper'] <= LIMIT_MS and not row['builder_gap_unplaceable'] and row['sdram_ok_worst']
    return ok and (row['rdram_tier'] == 'strict' or (not strict_only and row['rdram_tier'] == 'stretch'))


def pareto(rows: list[dict], strict_only: bool) -> list[dict]:
    """Non-dominated under (ms_upper down, active_params up, total_params up) among feasible rows."""
    pool = [r for r in rows if feasible(r, strict_only)]
    pool.sort(key=lambda r: (r['ms_upper'], -r['active_params'], -r['total_params']))
    front = []
    for r in pool:
        dominated = any(f['ms_upper'] <= r['ms_upper'] and f['active_params'] >= r['active_params']
                        and f['total_params'] >= r['total_params'] for f in front)
        if not dominated:
            front.append(r)
    return front


def growth_steps(row: dict, grid: dict) -> list[tuple[str, dict]]:
    """One-grid-step growth of each dimension, as (dimension, row key overrides)."""
    steps = []
    for name, field in (('d_model', 'd_model'), ('ffn_shared', 'ffn_shared'), ('ffn_expert', 'ffn_expert'),
                        ('head_rank', 'head_rank'), ('experts', 'experts')):
        values = list(grid[name])
        if row[field] in values and values.index(row[field]) + 1 < len(values):
            steps.append((name, {field: values[values.index(row[field]) + 1]}))
    return steps


def binding_constraints(row: dict, index: dict, grid: dict) -> str:
    """What rejects each one-step growth of this row: ring/RDRAM fit, SDRAM fit, PI floor, or the time ceiling."""
    reasons = []
    for name, change in growth_steps(row, grid):
        g = Geometry(d_model=row['d_model'], kv_dim=row['kv_dim'], ffn_shared=row['ffn_shared'],
                     ffn_expert=row['ffn_expert'], experts=row['experts'], head_rank=row['head_rank'],
                     shared_slots=row['ring_shared'], expert_slots=row['ring_expert'],
                     engram_lookups=row['engram_lookups'], embed_on_sd=row['embed_on_sd'])
        g = replace(g, **change)
        fit = M.fits(g)
        if not fit['rdram_ok_stretch']:
            reasons.append(f'{name}+1: RDRAM fit')
        elif not fit['sdram_ok']:
            reasons.append(f'{name}+1: SDRAM fit')
        elif M.pi_floor_ms(g) > LIMIT_MS:
            reasons.append(f'{name}+1: PI bytes')
        else:
            hit = index.get((g.d_model, g.ffn_shared, g.ffn_expert, g.head_rank, g.shared_slots, g.expert_slots,
                             g.experts, g.engram_lookups, g.embed_on_sd))
            if hit is None:
                reasons.append(f'{name}+1: pruned before replay')
            elif hit['ms_upper'] > LIMIT_MS:
                reasons.append(f"{name}+1: {hit['binding_time'].split(' (')[0]} (ms>{LIMIT_MS:.0f})")
    return '; '.join(reasons) if reasons else 'no growth step rejected (grid edge)'


def index_rows(rows: list[dict]) -> dict:
    return {(r['d_model'], r['ffn_shared'], r['ffn_expert'], r['head_rank'], r['ring_shared'], r['ring_expert'],
             r['experts'], r['engram_lookups'], r['embed_on_sd']): r for r in rows}


def recommend(front: list[dict], shipped: dict) -> dict:
    """Three distinct growth candidates: max active compute, max capacity, balanced with a 75 ms time margin."""
    grown = [r for r in front if r['active_params'] > shipped['active_params']
             or r['total_params'] > shipped['total_params']]
    picks: dict[str, dict] = {}
    roles = (('max_active', lambda r: (r['active_params'], -r['ms_upper']), lambda r: True),
             ('max_capacity', lambda r: (r['total_params'], -r['ms_upper']),
              lambda r: r['active_params'] >= shipped['active_params']),
             ('balanced_margin_75ms', lambda r: (r['active_params'] / shipped['active_params'])
              * (r['total_params'] / shipped['total_params']), lambda r: r['ms_upper'] <= LIMIT_MS - 75))
    for name, key, eligible in roles:
        pool = [r for r in grown if eligible(r) and all(r is not p for p in picks.values())]
        if pool:
            picks[name] = max(pool, key=key)
    return picks


def shipped_row(tick_by_variant_key: dict) -> dict:
    key = time_key(REFERENCE)
    t = {'lower': tick_by_variant_key[(key, 'lower')], 'upper': tick_by_variant_key[(key, 'upper')]}
    return row_for(REFERENCE, t, 0.0)


def write_csv(path: Path, rows: list[dict]):
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, list(dict.fromkeys(k for r in rows for k in r)), restval='', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--quick', action='store_true', help='small grid for a smoke run')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args(argv)
    grid = QUICK if args.quick else GRID
    args.out.mkdir(parents=True, exist_ok=True)
    keys = timing_keys(grid)
    ref_key = time_key(REFERENCE)
    live = [k for k in keys if stage1_ok(k, grid)]
    if ref_key not in live:
        live.append(ref_key)
    print(f'timing keys {len(keys)}, stage-1 survivors {len(live)}', flush=True)
    tick = evaluate_keys(live, workers=args.workers)
    rows = expand(tick, grid)
    shipped = shipped_row(tick)
    index = index_rows(rows)
    result = {}
    for tier, strict_only in (('strict', True), ('stretch_allowed', False)):
        front = [dict(r) for r in pareto(rows, strict_only)]
        for r in front:
            r['binding_growth'] = binding_constraints(r, index, grid)
        result[tier] = {'front': front, 'recommended': recommend(front, shipped)}
    for data in result.values():
        for rec in data['recommended'].values():
            rec['engram_sensitivity_ms_upper'] = {
                lk: index[(rec['d_model'], rec['ffn_shared'], rec['ffn_expert'], rec['head_rank'], rec['ring_shared'],
                           rec['ring_expert'], rec['experts'], lk, rec['embed_on_sd'])]['ms_upper']
                for lk in grid['engram_lookups']
                if (rec['d_model'], rec['ffn_shared'], rec['ffn_expert'], rec['head_rank'], rec['ring_shared'],
                    rec['ring_expert'], rec['experts'], lk, rec['embed_on_sd']) in index}
    write_csv(args.out / 'all_candidates.csv', rows)
    for tier, data in result.items():
        if data['front']:
            write_csv(args.out / f'pareto_{tier}.csv', data['front'])
    summary = {'label': 'SIM-UNVALIDATED / EXTRAPOLATED for every non-shipped row', 'limit_ms': LIMIT_MS,
               'shipped': shipped, 'rows_evaluated': len(rows), 'timing_keys_replayed': len(live),
               'tiers': {t: {'pareto_rows': len(d['front']), 'recommended': d['recommended']}
                         for t, d in result.items()}}
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'shipped': {k: shipped[k] for k in ('ms_lower', 'ms_upper', 'ms_anchored')},
                      'rows': len(rows), 'pareto_strict': len(result['strict']['front']),
                      'pareto_stretch': len(result['stretch_allowed']['front'])}), flush=True)
    return summary


if __name__ == '__main__':
    main()
