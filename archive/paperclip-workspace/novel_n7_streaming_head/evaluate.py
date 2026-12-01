#!/usr/bin/env python3
"""Pruning experiment. Synthetic and trained weight observations stay separate."""
import argparse,json,platform,time
import numpy as np
from harness import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--trained-export');ap.add_argument('--queries',type=int,default=16)
    args=ap.parse_args();lib=library();rng=np.random.default_rng(20261029)
    records=[];timings=[];trained=None;start=time.time()
    for kind in ['random','equal','clustered','winner_cluster','high_bound_low_value','extreme']:
        h,q=make_fixture(kind)
        queries=[q]+[rng.integers(-8191,8192,128,dtype=np.int16) for _ in range(args.queries-1)]
        for block in [32,64,128,256,512]:
            for scheme in [0,1]:
                m=Metadata.build(h,block,scheme)
                # Reuse a given synthetic weight fixture across queries.
                # Winner-cluster was generated for q0, so report that fact.
                for i in range(args.queries):
                    qi=queries[i]
                    rec,_,_=run(lib,m,qi)
                    rec.update(family=kind,query=i,weight_kind='synthetic_16K',designed_query=(i==0))
                    records.append(rec)
    # Real 8K rank-128 weights; synthetic hidden input through the real A, so
    # rank vector correlations induced by A survive. No corpus or teacher.
    if args.trained_export:
        a,b,trained=read_trained_export(args.trained_export)
        hidden=[rng.normal(0,1,512).astype(np.float32) for _ in range(args.queries)]
        queries=[rank_from_hidden(lib,a,x)[0] for x in hidden]
        for block in [8,32,64,128,256,512]:
            for scheme in [0,1]:
                m=Metadata.build(b,block,scheme)
                for i,q in enumerate(queries):
                    rec,_,_=run(lib,m,q)
                    rec.update(family='trained_8K_synthetic_hidden',query=i,weight_kind='trained_8K',designed_query=False)
                    records.append(rec)
                if block==128:
                    timings.append(dict(family='trained_8K_synthetic_hidden',scheme=scheme,block=block,
                                        **benchmark_complete(lib,a,b,hidden[0],m)))
    # Whole-head host timing with shared A/h, on 16K random and a favorable
    # cluster fixture. Bounds are never timed in isolation as a speed claim.
    a=Head(rng.integers(-7,8,(128,512),dtype=np.int8),np.full((16,8),256,np.int64))
    x=rng.normal(0,1,512).astype(np.float32)
    q,_=rank_from_hidden(lib,a,x)
    for family in ['random','aligned_winner_cluster']:
        b,_=make_fixture('random' if family=='random' else 'winner_cluster')
        if family=='aligned_winner_cluster':
            codes=b.codes.copy();codes[8192:8320]=np.where(q>=0,7,-8)
            b=Head(codes,b.scales)
        for scheme in [0,1]:
            m=Metadata.build(b,128,scheme);rec,_,_=run(lib,m,q)
            rec.update(family=family+'_timing_input',query=0,weight_kind='synthetic_16K',designed_query=True);records.append(rec)
            timings.append(dict(family=family,scheme=scheme,block=128,**benchmark_complete(lib,a,b,x,m)))
    summaries=[]
    keys=sorted(set((r['family'],r['block_rows'],r['scheme']) for r in records))
    for family,block,scheme in keys:
        rs=[r for r in records if (r['family'],r['block_rows'],r['scheme'])==(family,block,scheme)]
        summaries.append(dict(family=family,block_rows=block,scheme=scheme,queries=len(rs),
                         mean_skip_fraction=float(np.mean([r['skipped_blocks']/(r['skipped_blocks']+r['scanned_blocks']) for r in rs])),
                         mean_cold_saved_bytes=float(np.mean([r['cold_saved_bytes'] for r in rs])),
                         min_cold_saved_bytes=min(r['cold_saved_bytes'] for r in rs),
                         max_cold_saved_bytes=max(r['cold_saved_bytes'] for r in rs),
                         positive_saving_queries=sum(r['cold_saved_bytes']>0 for r in rs)))
    out=dict(label='HOST + ANALYTIC traffic accounting; UNCLEAN',residuals=RESIDUALS,status='PASS',
             host=platform.platform(),seed=20261029,queries_per_fixture=args.queries,
             trained=trained,records=records,summaries=summaries,timings=timings,
             no_EMU_SIM_PHYS_execution=True,elapsed_s=time.time()-start)
    (HERE/'results/evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('records','summaries')},indent=2))
    for r in summaries:
        if r['block_rows']==128: print(json.dumps(r))

if __name__=='__main__': main()
