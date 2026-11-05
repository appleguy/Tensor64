#!/usr/bin/env python3
"""Generate durable baseline, deterministic replay proof, and mutation gate.

Research code; no network or physical/GPU resources. Artifacts go to --outdir.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from machine import REPO
from target import incumbent
from graph import dependencies
from engines import Ares, References
from rsp_equiv import verify
from mutations import gate


def write(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--engine-dir',required=True)
    ap.add_argument('--outdir',required=True)
    ap.add_argument('--random-tiles',type=int,default=10000)
    args=ap.parse_args()
    start=time.monotonic()
    engine_dir=Path(args.engine_dir).resolve(); out=Path(args.outdir).resolve(); out.mkdir(parents=True,exist_ok=True)
    lib=engine_dir/'references.dylib'
    ref_sources=[REPO/'benchmarks/n64/kernels'/n for n in ('gemv_i4.c','student_v1_oracle.c')]
    argv=['clang','-std=c11','-O3','-mcpu=native','-fno-fast-math','-ffp-contract=off','-dynamiclib']
    argv += [str(p) for p in ref_sources]+['-o',str(lib)]
    subprocess.run(argv,check=True)
    ares,refs=Ares(engine_dir/'ares_equiv.dylib'),References(lib)
    provenance=json.loads((engine_dir/'ares-build.json').read_text())
    provenance['references']={'argv':argv,'sha256':hashlib.sha256(lib.read_bytes()).hexdigest(),
                              'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ref_sources}}
    write(out/'engine-provenance.json',provenance)
    baseline=None
    for name in ('batch','run-opp1','run-padded'):
        t=incumbent(name)
        first=verify(t,t.words,ares,refs,count=args.random_tiles)
        replay=verify(t,t.words,ares,refs,count=args.random_tiles)
        if first!=replay: raise RuntimeError(f'{name}: nondeterministic rerun')
        first['deterministic_replay']=True
        first['incumbent']={'assembly':t.assembly,'words':t.words}
        first['graph']=dependencies(t)
        write(out/('baseline.json' if name=='batch' else name+'.json'),first)
        print(json.dumps({'target':name,'pass':first['pass'],'tiles':first['tiles_checked'],'deterministic':True}),flush=True)
        if name=='batch': baseline=first
        if not first['pass']: raise RuntimeError(f'{name}: {first["reason"]}')
    mutation=gate(ares,refs)
    write(out/'mutation-report-full.json',mutation)
    compact={k:v for k,v in mutation.items() if k!='mutations'}
    compact['mutations']=[]
    for row in mutation['mutations']:
        item={k:v for k,v in row.items() if k!='words'}
        item['candidate_sha256']=hashlib.sha256(b''.join(w.to_bytes(4,'big') for w in row['words'])).hexdigest()
        compact['mutations'].append(item)
    write(out/'mutation-report.json',compact)
    summary={'schema':'rsp-equiv-suite/v1','pass':bool(mutation['pass'] and baseline['pass']),
             'seed':1996,'random_tiles_per_target':args.random_tiles,'adversarial_tiles_per_target':59,
             'targets':3,'runs_per_target':2,'engine_state_compared':['DMEM','GPR','vector','ACC48','VCO','VCC','VCE'],
             'references':['gemv_i4.c','student_v1_oracle.c'],'mutation_seed':2205,
             'mutation_count':mutation['generated'],'mutation_rejections':mutation['valid_rejections'],
             'wall_seconds':round(time.monotonic()-start,3),
             'evidence_class':'HOST + EMULATOR; no SC64, GPU, WRX80, or physical timing'}
    write(out/'suite.json',summary)
    print(json.dumps(summary))
    return 0 if summary['pass'] else 1


if __name__=='__main__': raise SystemExit(main())
