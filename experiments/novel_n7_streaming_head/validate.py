#!/usr/bin/env python3
"""Adversarial soundness and full-scan parity suite; fail immediately on mismatch."""
import ctypes as C
import itertools, json, sys, time
import numpy as np
from harness import (HERE, Head, Metadata, make_fixture, library, run, quant, quant_float,
                     ptr, F32, digest, RESIDUALS)

def main():
    lib=library('--sanitize' in sys.argv);rng=np.random.default_rng(1792026)
    totals=dict(queries=0,rows_checked=0,skipped_rows_checked=0,skipped_blocks_checked=0)
    categories={}
    def check(name,h,q,block=128,first=-1,fallback=False):
        for scheme in [0,1]:
            m=Metadata.build(h,block,scheme)
            rec,_,_=run(lib,m,q,first,fallback)
            totals['queries']+=1;totals['rows_checked']+=rec['checked_rows']
            totals['skipped_rows_checked']+=rec['checked_skipped_rows']
            totals['skipped_blocks_checked']+=rec['skipped_blocks']
            categories[name]=categories.get(name,0)+1
    start=time.time()
    for kind in ['random','equal','clustered','winner_cluster','high_bound_low_value','extreme','ties','negative_floor','float_tie']:
        h,q=make_fixture(kind)
        for block in [32,64,128,256,512]: check('16K_'+kind,h,q,block)
    # Cross-block tie with larger ID evaluated first, then lower ID must replace it.
    h,q=make_fixture('ties',256);check('later_tie_first',h,q,128,first=1)
    # Padded tiles and partial final blocks: unused padded rows cannot win.
    for vocab in [1,7,8,9,31,32,33,127,128,129,255,257,16383]:
        rows=(vocab+7)//8*8
        h,q=make_fixture('random',rows,vocab,seed=vocab)
        for block in [8,32,128,256]: check('tile_edges',h,q,block)
    # Exhaustive activation domain in both 64-column groups. Effective weights
    # exercise exact scale/floor boundaries including negative partials.
    codes=np.zeros((24,128),np.int8)
    coords=[0,1,64,65]
    codes[:,coords]=rng.integers(-8,8,(24,4),dtype=np.int8)
    scales=np.array([[1,511],[512,32767],[32767,1]],np.int64)
    h=Head(codes,scales)
    for vals in itertools.product([-2,-1,0,1,2],repeat=4):
        q=np.zeros(128,np.int16);q[coords]=vals
        check('exhaustive_rank_subspace',h,q,8)
    # Fuzz numerical extremes, block sizes, padding, cold fallback and first order.
    for i in range(200):
        vocab=int(rng.integers(1,514));rows=(vocab+7)//8*8
        codes=rng.integers(-8,8,(rows,128),dtype=np.int8)
        scales=rng.choice([1,2,511,512,513,16384,32767],(rows//8,2))
        h=Head(codes,scales,vocab)
        q=rng.integers(-8191,8192,128,dtype=np.int16)
        if i%3==0: q[:]=rng.choice([-8191,-1,0,1,8191],128)
        if i%7==0: q[:]=0
        block=int(rng.choice([8,16,32,64,128,256]));nb=(vocab+block-1)//block
        check('randomized',h,q,block,int(rng.integers(nb)),fallback=(i%11==0))
    for kind in ['equal','winner_cluster','extreme','ties']:
        h,q=make_fixture(kind,256);check('full_scan_fallback',h,q,128,first=1,fallback=True)
    # Quantizer rounding/clipping boundary is shared with the unmodified baseline.
    x=np.zeros(128,np.float32);x[:9]=[8191,-8191,.5,1.5,2.5,-.5,-1.5,-2.5,8190.5]
    q,s=quant_float(lib,x)
    assert s==1 and list(q[:9])==[8191,-8191,0,2,2,0,-2,-2,8190]
    quant_cases=[]
    for name,x in [('zero',np.zeros(128)),('tiny',np.full(128,1e-40)),
                   ('large',np.linspace(-1e30,1e30,128)),('clipped_limits',np.r_[8191.,-8191.,np.zeros(126)])]:
        q,s=quant_float(lib,x);h,_=make_fixture('random',256)
        check('quant_'+name,h,q,32)
        quant_cases.append(dict(name=name,scale=s,min=int(q.min()),max=int(q.max()),q_sha256=digest(q.tobytes())))
    rejected=[]
    def rejects(name,f):
        try: f()
        except (ValueError,AssertionError): rejected.append(name)
        else: raise AssertionError('expected rejection: '+name)
    h,q=make_fixture('random',256);m=Metadata.build(h,128,0);packet=m.packet()
    assert Metadata.load(h,packet).packet()==packet
    rejects('truncated_metadata',lambda:Metadata.load(h,packet[:90]))
    bad=bytearray(packet);bad[-1]^=1
    rejects('metadata_hash',lambda:Metadata.load(h,bytes(bad)))
    # Rehash the forged too-small interval: offline recomputation must reject it.
    import hashlib
    bad=bytearray(packet);bad[96:100]=(0).to_bytes(4,'big');bad[60:92]=hashlib.sha256(bad[96:]).digest()
    rejects('self_rehashed_unsound_metadata',lambda:Metadata.load(h,bytes(bad)))
    h2,_=make_fixture('random',256,seed=180)
    rejects('wrong_head_metadata',lambda:Metadata.load(h2,packet))
    rejects('q_out_of_range',lambda:run(lib,m,np.full(128,8192)))
    rejects('float_rank_codes',lambda:run(lib,m,np.zeros(128,np.float32)))
    rejects('nan_rank_input',lambda:quant_float(lib,np.full(128,np.nan)))
    rejects('inf_rank_input',lambda:quant_float(lib,np.full(128,np.inf)))
    rejects('negative_scale',lambda:Head(h.codes,np.full((32,2),-1)))
    rejects('too_large_scale',lambda:Head(h.codes,np.full((32,2),32768)))
    rejects('zero_scale_nonzero_codes',lambda:Head(h.codes,np.zeros((32,2),np.int64)))
    # A demonstrated baseline ABI boundary, not a certified-skip disagreement.
    h,q=make_fixture('float_tie',256);cq,qa,qs=quant(q)
    floats=np.empty(h.rows,np.float32)
    integer=lib.t64_head_argmax(C.byref(h.matrix),C.byref(cq),None,h.vocab)
    floating=lib.t64_head_argmax(C.byref(h.matrix),C.byref(cq),ptr(floats,F32),h.vocab)
    scores=h.reference(q)
    assert integer==1 and floating==0 and scores[1]>scores[0] and floats[0]==floats[1]
    counterexample=dict(integer_argmax=integer,float_argmax=floating,q6_scores=scores[:2].tolist(),
                        float_logits=floats[:2].tolist(),fixture='make_fixture(float_tie, 256)',
                        significance='Q6 ABI only: integer ordering does not preserve float rounding ties')
    out=dict(label='HOST correctness; UNCLEAN',residuals=RESIDUALS,status='PASS',sanitized='--sanitize' in sys.argv,
             totals=totals,categories=categories,invalid_inputs_rejected=rejected,
             quantization_cases=quant_cases,float_abi_counterexample=counterexample,elapsed_s=time.time()-start)
    p=HERE/'results'/('validation_ubsan.json' if '--sanitize' in sys.argv else 'validation.json')
    p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__': main()
