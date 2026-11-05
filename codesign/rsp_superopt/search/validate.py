"""Run the unmodified verifier corpus and dual-issue Ares profile on finalists."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from codesign.rsp_superopt.verify import incumbent, Ares, References, verify
from codesign.rsp_superopt.verify.tiles import tiles
from codesign.rsp_superopt.search.search import expanded_target, compact
from codesign.rsp_superopt.search.model import Profiler, listing, simulate


def worker(row, engine, profile, out):
    begin = time.monotonic()
    target = expanded_target(incumbent(),row['unroll'])
    words = row['words']
    refs = References(Path(engine)/'references.dylib')
    result = verify(target,words,Ares(Path(engine)/'ares_equiv.dylib'),refs)
    if not result['pass']:
        raise RuntimeError(f'{row["winner"]}: {result["reason"]}')
    profiler = Profiler(Path(profile))
    timing_signatures = set()
    first = None
    checked = 0
    for tile in tiles(1996,10000):
        metrics,dmem = profiler.execute(target,words,tile.initial(target.name))
        expected = tile.expected(target.name,refs.evaluate(tile.weights,tile.act,tile.scales))
        if dmem!=expected:
            raise RuntimeError(f'{row["winner"]}: dual-issue tile mismatch: {tile.label}')
        timing_signatures.add(json.dumps(compact(metrics),sort_keys=True))
        first = first or metrics
        checked += 1
    if len(timing_signatures)!=1:
        raise RuntimeError('data-dependent timing unexpectedly observed')
    seq = listing(row['assembly'])
    corrected = simulate(seq,repeat=4//row['unroll'])
    result.update(winner=row['winner'],unroll=row['unroll'],profiled_tiles=checked,
                  ares=compact(first),corrected=compact(corrected),overlay_imem_bytes=row['overlay_imem_bytes'],
                  elf_exact_word_match=row['elf_exact_word_match'],wall_seconds=round(time.monotonic()-begin,3))
    Path(out,f'{row["winner"]}-profile.json').write_text(json.dumps(first,indent=2)+'\n')
    Path(out,f'{row["winner"]}-verify.json').write_text(json.dumps(result,indent=2)+'\n')
    return {k:v for k,v in result.items() if k!='static'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export',required=True)
    ap.add_argument('--engine-dir',required=True)
    ap.add_argument('--profile',required=True)
    ap.add_argument('--outdir',required=True)
    a = ap.parse_args()
    begin = time.monotonic()
    out = Path(a.outdir); out.mkdir(parents=True,exist_ok=True)
    exported = json.loads(Path(a.export).read_text())
    rows = []
    # Each process owns its own Ares globals; no multithreaded library calls.
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(worker,row,a.engine_dir,a.profile,str(out)) for row in exported['winners']]
        for job in as_completed(jobs):
            row = job.result()
            rows.append(row)
            print(json.dumps({k:row[k] for k in ('winner','pass','tiles_checked','profiled_tiles','ares','corrected')}),flush=True)
    rows.sort(key=lambda r:r['winner'])
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    provenance = {'profile':sha(a.profile),'ares_equiv':sha(Path(a.engine_dir)/'ares_equiv.dylib'),
                  'references':sha(Path(a.engine_dir)/'references.dylib')}
    summary = {'schema':'rsp-search-validation/v1','pass':len(rows)==5 and all(r['pass'] for r in rows),
               'winners':rows,'libraries_sha256':provenance,'wall_seconds':round(time.monotonic()-begin,3)}
    (out/'validation.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'pass':summary['pass'],'winners':len(rows),'wall_seconds':summary['wall_seconds']}),flush=True)


if __name__ == '__main__':
    main()
