"""Seeded dependency-preserving stochastic scheduling; no production edits."""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from codesign.rsp_superopt.verify import incumbent, dependencies, static_check
from codesign.rsp_superopt.verify import graph as verifier_graph
from codesign.rsp_superopt.verify.target import Target, encode
from codesign.rsp_superopt.verify.tiles import tiles
from codesign.rsp_superopt.search.model import Profiler, listing, simulate


def compact(metrics):
    return {k:v for k,v in metrics.items() if k not in {'issue_cycles','pairs','pc_rows'}}


def expanded_target(original, unroll):
    """Exact bounded CFG expansion for this ABI: t6=4; --t6 once per body.

    Removed branches are known taken (counter 3,2,1), with each delay-slot
    instruction retained. The final branch tests the same counter and is
    relocated. No data instruction is changed. Requires unroll dividing four.
    """
    if unroll == 1:
        return original
    assert unroll in (2,4)
    assert original.assembly[-2].startswith('bnez t6,')
    assert original.assembly.count('addiu t6, -1') == 1
    assembly = []
    for k in range(unroll):
        assembly += original.assembly[:-2]
        if k == unroll-1:
            assembly.append(original.assembly[-2])
        assembly.append(original.assembly[-1])
    words = [encode(s,i) for i,s in enumerate(assembly)]
    return Target(original.name, assembly, words, original.source_sha256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--seed', type=int, default=2305)
    ap.add_argument('--attempts', type=int, default=12000)
    ap.add_argument('--unroll', type=int, choices=(1,2,4), default=1)
    ap.add_argument('--objective', choices=('corrected','joint'), default='corrected')
    ap.add_argument('--base', choices=('incumbent','int8'), default='incumbent')
    a = ap.parse_args()
    begin = time.monotonic()
    out = Path(a.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.base == 'incumbent':
        original = incumbent()
    else:
        from codesign.rsp_superopt.search.int8_body import body as int8_body
        base = incumbent()
        asm = int8_body(base.assembly)
        original = Target('batch', asm, [encode(x, i) for i, x in enumerate(asm)], base.source_sha256)
    t = expanded_target(original,a.unroll)
    graph = dependencies(t)
    # Memoize only this immutable reference graph; static_check itself is the
    # verifier's unchanged implementation. Other targets use the normal path.
    uncached_dependencies = verifier_graph.dependencies
    reference_words = tuple(t.words)
    def cached_dependencies(target):
        if target is t and tuple(target.words)==reference_words:
            return graph
        return uncached_dependencies(target)
    verifier_graph.dependencies = cached_dependencies
    n = len(t.words)
    pred, succ = [set() for _ in range(n)], [set() for _ in range(n)]
    for e in graph['edges']:
        pred[e['to']].add(e['from'])
        succ[e['from']].add(e['to'])
    # Preserve the verifier's occurrence matching for identical instructions.
    last = {}
    for j,w in enumerate(t.words):
        if w in last:
            pred[j].add(last[w]); succ[last[w]].add(j)
        last[w] = j
    instructions = listing(t.assembly)
    rng = random.Random(a.seed)
    profile = Profiler(Path(a.profile))
    tile = next(tiles(1996,1))
    initial = tile.initial(t.name)
    repeat = 4//a.unroll
    base_ares, base_dmem = profile.execute(original,original.words,initial)
    base_model = simulate(listing(original.assembly))
    original_model = simulate(listing(original.assembly),corrected=False)
    print(json.dumps({'baseline_corrected':compact(base_model),'baseline_ares':compact(base_ares),
                      'baseline_ares_profile_model':compact(original_model)}), flush=True)
    su = [j for j,x in enumerate(instructions[:-2]) if x.unit=='SU']
    seen = {tuple(range(n))}
    records, accepted, static_rejected, state_changed = [], 0, 0, 0
    current = list(range(n))
    score = simulate(instructions,repeat=repeat)['cycles']
    if a.objective == 'joint':
        first_ares, _ = profile.execute(t,t.words,initial)
        score = max(score, first_ares['cycles']+12)
    best = score
    best_orders = []
    for attempt in range(a.attempts):
        if attempt and attempt % 1500 == 0:
            current = list(best_orders[0]['order']) if best_orders else list(range(n))
            score = best
        node = rng.choice(su) if rng.random()<0.75 else rng.randrange(n-2)
        rest = [j for j in current if j!=node]
        pos = {v:i for i,v in enumerate(rest)}
        lo = max((pos[j]+1 for j in pred[node]),default=0)
        hi = min((pos[j] for j in succ[node]),default=n-2)
        if lo>hi:
            raise RuntimeError('invalid dependency insertion interval')
        destination = rng.randrange(lo,hi+1)
        trial = rest[:destination]+[node]+rest[destination:]
        key = tuple(trial)
        if key in seen:
            continue
        seen.add(key)
        words = [t.words[j] for j in trial]
        static = static_check(t,words)
        if not static['pass']:
            static_rejected += 1
            continue
        accepted += 1
        seq = [instructions[j] for j in trial]
        model = simulate(seq,repeat=repeat)
        ar, dmem = profile.execute(t,words,initial)
        if dmem != base_dmem:
            state_changed += 1
            raise RuntimeError('static-approved schedule changed profiled tile DMEM')
        row = {'candidate':f'c{accepted:05d}', 'attempt':attempt, 'order':trial,
               'corrected':compact(model),'ares':compact(ar), 'static_pass':True}
        # Search the conservative corrected model. Ares is an independent rank.
        energy = model['cycles'] if a.objective=='corrected' else max(model['cycles'],ar['cycles']+12)
        row['energy'] = energy
        records.append(row)
        temperature = 0.5 + 2.5*(1-(attempt%1500)/1500)
        if energy <= score or rng.random() < math.exp((score-energy)/temperature):
            current, score = trial, energy
        if energy < best:
            best = energy
            print(json.dumps({'attempt':attempt,'best_corrected':best,'ares':ar['cycles'],'candidate':row['candidate']}),flush=True)
        if model['cycles'] < base_model['cycles'] and ar['cycles'] < base_ares['cycles']:
            best_orders.append(row)
            best_orders.sort(key=lambda r:(r['energy'],r['ares']['cycles'],r['candidate']))
            best_orders = best_orders[:25]
    # Top five by Ares within the corrected-model winners. No promotion.
    best_orders = [r for r in records if r['corrected']['cycles']<base_model['cycles'] and r['ares']['cycles']<base_ares['cycles']]
    best_orders.sort(key=lambda r:(r['ares']['cycles'],r['corrected']['cycles'],r['candidate']))
    selected = best_orders[:5]
    for rank,row in enumerate(selected,1):
        row['rank'] = rank
        row['words'] = [t.words[j] for j in row['order']]
        row['assembly'] = [t.assembly[j] for j in row['order']]
        row['sha256'] = hashlib.sha256(b''.join(w.to_bytes(4,'big') for w in row['words'])).hexdigest()
    summary = {'schema':'rsp-search/v1','seed':a.seed,'attempts':a.attempts,'unroll':a.unroll,'objective':a.objective,
               'unique_schedules_including_baseline':len(seen),'static_accepted':accepted,'static_rejected':static_rejected,
               'profiled_tile_mismatches':state_changed,'acceptance_rate':accepted/(len(seen)-1) if len(seen)>1 else 0,
               'baseline':{'corrected':compact(base_model),'ares':compact(base_ares),'unmodified_profile':compact(original_model)},
               'lower_bound':{'SU':graph['counts']['SU']*repeat,'VU':graph['counts']['VU']*repeat,
                              'critical_path_unit_instructions':graph['critical_path_instructions']*repeat},
               'source_sha256':t.source_sha256,'winners':selected,'wall_seconds':round(time.monotonic()-begin,3)}
    (out/'search.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'candidates.jsonl').open('w') as f:
        for row in records:
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in {'winners','source_sha256'}}),flush=True)
    print(json.dumps({'winners':[{k:r[k] for k in ('candidate','rank','corrected','ares')} for r in selected]}),flush=True)


if __name__ == '__main__':
    main()
