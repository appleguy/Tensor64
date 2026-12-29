"""Compile production N1 live source in memory and measure retained PI avoidance."""
from collections import Counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from codesign.planner import n1_live_host as live
from codesign.tick_e2e import window_pack


LAYERS = len(live.host.shape.LAYERS)


def verify_ownership(lines, capacity):
    owners, route, stats = {}, {}, Counter()
    for line in lines:
        kind,*fields = line.split(",")
        if kind=="LIVE_ROUTE":
            p,s,*ids = map(int,fields)
            route[p,s]=ids
        elif kind=="LIVE_RETAIN":
            p,s,rank,expert,source,slot,hit,fragments = map(int,fields)
            assert 0 <= slot < capacity and route[p,s][rank]==expert
            assert fragments in (1,2)
            if hit:
                previous, site, who, address=owners[slot]
                assert (previous,site)<(p,s)
                assert (site%LAYERS,who,address)==(s%LAYERS,expert,source)
                stats["hits"]+=1
                stats["prior-token hits"]+=previous<p
                stats["saved fragments"]+=fragments
            else:
                if slot in owners:
                    previous,site,old,_=owners[slot]
                    assert (previous,site)<(p,s) and site%LAYERS==s%LAYERS
                    assert old not in route[p,s]
                assert s<LAYERS
                owners[slot]=(p,s,expert,source)
                stats["fills"]+=1
    return route, stats


def run(image, work):
    host=live.host
    prepared=live.prepare(image,work)
    capacity=15
    kept, normal, oracle, fault, moved = (work/k for k in ("kept","normal","oracle","fault","moved"))
    source=live.source(prepared,retained_slots=capacity)
    host.compile_c(source,image,kept,"-DN1_LIVE_ROUTES")
    host.compile_c(live.source(prepared),image,normal,"-DN1_LIVE_ROUTES")
    host.compile_c((host.HERE/"n1_full_host.c").read_text(),image,oracle)
    prompts=((1,42,110,180,11,37),(1,43,111,181,11,37))
    previous=prefix=()
    for prompt in prompts:
        truth=host.run(oracle,image,prompt)
        direct=host.run(normal,image,prompt)
        cached=host.run(kept,image,prompt)
        route=live.prove_live(cached,truth,prompt)
        assert route == live.prove_live(direct,truth,prompt)
        seen,stats=verify_ownership(cached,capacity)
        assert route==seen and stats["prior-token hits"]>0 and stats["hits"]>stats["prior-token hits"]
        extents,moves,high=live.memory_trace(cached)
        base_extents,base_moves,base_high=live.memory_trace(direct)
        assert sum(k.startswith("retained_") for k in extents)==capacity
        assert high==base_high
        assert len(base_moves)-len(moves)==stats["saved fragments"]
        saved_bytes=sum(m[3] for m in base_moves)-sum(m[3] for m in moves)
        assert saved_bytes==stats["hits"]*extents["retained_0"][1]
        old_sd=[n for n,_,_,_ in base_moves if n]
        new_sd=[n for n,_,_,_ in moves if n]
        assert old_sd==new_sd
        print(prompt,"PI",len(base_moves),"->",len(moves),saved_bytes,"bytes saved",
              dict(stats),"exact logits",2048*len(prompt),flush=True)
        first_token = cached[:next(i for i,line in enumerate(cached) if line.startswith("T,0,"))]
        if previous:
            assert first_token==prefix
            assert all(previous[0,s]==route[0,s] for s in range(live.host.shape.SITES))
            assert any(previous[1,s]!=route[1,s] for s in range(live.host.shape.SITES))
        else:
            shift=65536
            translated=tuple(x+shift for x in live.DEFAULT_WINDOW)
            host.compile_c(live.source(prepared,translated,capacity),image,moved,"-DN1_LIVE_ROUTES")
            shifted=host.run(moved,image,prompt)
            assert live.prove_live(shifted,truth,prompt)==route
            assert verify_ownership(shifted,capacity)==(seen,stats)
            shifted_extents,shifted_moves,shifted_high=live.memory_trace(shifted)
            assert shifted_extents=={k:(base+shift,n) for k,(base,n) in extents.items()}
            assert shifted_moves==[(sd,base+shift,dst+shift,n) for sd,base,dst,n in moves]
            assert shifted_high==high
            print("all retained and transient PI destinations relocated by",shift,flush=True)
        previous,prefix=route,first_token
    try:
        live.source(prepared,(0,sum(size+32 for _,size in base_extents.values())),retained_slots=capacity)
    except window_pack.NoPlacement:
        print("undersized retained grant rejected",flush=True)
    else:
        raise AssertionError("undersized retention grant accepted")
    host.compile_c(source,image,fault,"-DN1_LIVE_ROUTES","-DN1_LIVE_REJECT_ROUTE")
    error=subprocess.run([fault,image,"1"],text=True,capture_output=True)
    assert error.returncode<0 and "expert demand differs from live route" in error.stderr
    print("mutated admitted route rejected",flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("host verification needs assertions")
    with TemporaryDirectory(dir=live.HERE,prefix="verify-") as work:
        run(Path(sys.argv[1]),Path(work))
