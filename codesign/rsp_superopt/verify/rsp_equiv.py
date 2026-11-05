#!/usr/bin/env python3
"""Bit-exact tile verifier. Success requires static proof AND two engines.

Rewrites get dynamic results but never masquerade as a permutation proof.
Passing a finite seeded corpus is evidence, not universal equivalence.
"""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .machine import execute
    from .target import incumbent, image
    from .graph import dependencies, static_check
    from .engines import Ares, References
    from .tiles import tiles
else:
    from machine import execute
    from target import incumbent, image
    from graph import dependencies, static_check
    from engines import Ares, References
    from tiles import tiles


def difference(a,b):
    for field in ('dmem','g','v','acc','flags'):
        x,y = getattr(a,field),getattr(b,field)
        if x!=y:
            k = next(k for k in range(len(x)) if x[k]!=y[k])
            return {'reason':'engine disagreement','field':field,'index':k,'interpreter':x[k],'ares':y[k]}
    return None


def verify(target,words,ares,refs,seed=1996,count=10000,rename=None):
    static = static_check(target,words,rename)
    result = {'schema':'rsp-equiv/v1','target':target.name,'source_sha256':target.source_sha256,
              'candidate_sha256':hashlib.sha256(b''.join(w.to_bytes(4,'big') for w in words)).hexdigest(),
              'static':static,'seed':seed,'requested_random_tiles':count,'tiles_checked':0,
              'pass':False,'dynamic_pass':False,'evidence_class':'HOST + EMULATOR (Ares); no hardware timing'}
    # Invalid schedules are rejected before executing them. Rewrites still run.
    if static['kind']=='permutation' and not static['pass']:
        result['reason'] = static['reason']; return result
    program = image(target,words)
    baseline_program = image(target)
    live = set(dependencies(target)['live_in']) | set(dependencies(target)['live_out'])
    for tile in tiles(seed,count):
        initial = tile.initial(target.name)
        try:
            c = refs.evaluate(tile.weights,tile.act,tile.scales)
            expected = tile.expected(target.name,c)
            py = execute(program,initial)
            emu = ares.execute(program,initial)
        except (ValueError,IndexError,KeyError) as e:
            result.update(reason='execution/reference failure',tile=tile.label,detail=str(e)); return result
        mismatch = difference(py,emu)
        if mismatch:
            result.update(mismatch,tile=tile.label); return result
        if py.dmem!=expected:
            off = next(i for i in range(4096) if py.dmem[i]!=expected[i])
            result.update(reason='reference DMEM mismatch',tile=tile.label,byte_offset=off,expected=expected[off],actual=py.dmem[off]); return result
        if words!=target.words:
            original = execute(baseline_program,initial)
            for r in sorted(live):
                if r.startswith('g') and r[1:].isdigit():
                    j = int(r[1:]); actual,want = py.g[j],original.g[j]
                elif r.startswith('v'):
                    vr,byte = map(int,r[1:].split(':'))
                    actual = py.v[vr][byte//2] >> (8 if byte%2==0 else 0) & 255
                    want = original.v[vr][byte//2] >> (8 if byte%2==0 else 0) & 255
                else: continue
                if actual!=want:
                    result.update(reason='live-out mismatch',tile=tile.label,resource=r,expected=want,actual=actual); return result
            if py.acc!=original.acc or py.flags!=original.flags:
                result.update(reason='ACC/flag live-out mismatch',tile=tile.label); return result
        result['tiles_checked'] += 1
    result['dynamic_pass'] = True
    result['pass'] = static['pass'] and count>=10000
    result['reason'] = ('bit-exact on seeded corpus; legal permutation' if result['pass'] else
                        'dynamic corpus passed; rewrite lacks static proof' if not static['pass'] else
                        'smoke corpus passed; at least 10000 random tiles required')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('candidate',nargs='?',help='JSON {words:[uint32...],rename:{g:{},v:{}}}; omit for incumbent')
    ap.add_argument('--target',choices=['batch','run-opp1','run-padded'],default='batch')
    ap.add_argument('--ares',required=True,help='pinned ares_equiv.dylib')
    ap.add_argument('--references',required=True,help='compiled existing C reference library')
    ap.add_argument('--seed',type=int,default=1996)
    ap.add_argument('--random-tiles',type=int,default=10000)
    ap.add_argument('--out',required=True)
    args = ap.parse_args()
    t = incumbent(args.target)
    candidate = json.loads(Path(args.candidate).read_text()) if args.candidate else {'words':t.words}
    ws = candidate['words']
    if not isinstance(ws,list) or any(type(w)!=int or not 0<=w<=0xffffffff for w in ws): ap.error('words must be uint32 array')
    try: report = verify(t,ws,Ares(args.ares),References(args.references),args.seed,args.random_tiles,candidate.get('rename'))
    except (ValueError,RuntimeError) as e: report = {'pass':False,'reason':'invalid candidate','detail':str(e)}
    report['graph'] = dependencies(t)
    Path(args.out).write_text(json.dumps(report,indent=2)+'\n')
    summary={k:v for k,v in report.items() if k not in {'graph','static'}}
    for k in ('source_sha256','candidate_sha256'):
        if k in summary: summary[k]=summary[k][:12]
    print(json.dumps(summary))
    return 0 if report['pass'] else 1


if __name__=='__main__': raise SystemExit(main())
