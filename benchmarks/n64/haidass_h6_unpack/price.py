"""Eight-lane timing deltas against HVS t and the four pilot masks."""
from math import ceil
from statistics import median


def eight_job(h,bands,curve):
    live={9:bands[9][1]}
    coarse=[]
    for i,(cart,addr,release) in enumerate(bands[10:],10):
        h.require(cart==h.CART+i*h.BAND and h.RING<=addr<=h.END-h.BAND and
                  release<=2*(i-2) and all(abs(addr-x)>=h.BAND for x in live.values()),"W8 lease")
        live[i]=addr
        live.pop(i-2,None)
        # Native transfers retain their actual 66,048 B allowance.
        pieces=list(h.pi_cuts(cart,h.BAND,h.PAGE))
        coarse.append(tuple(h.clocks(n,curve) for _,n in pieces))
    h.require(sum(map(len,coarse))==418,"changed W8 fragments")
    return dict(coarse=coarse,policy="online_band",fine={},fragments_high=433,fragments_low=0)


def lookup(h,bits,w,curve):
    # Each K32 fetch spans the chosen eight-row octet. At most one page
    # seam in each plane. One aligned 16 B read covers the scale.
    size=16*32*bits+16+(w["row"] if bits==6 else 0)
    pieces=20 if bits==6 else 18
    lines=ceil(size*46.875/38.70)
    cost=h.clocks(size,curve)+pieces+lines+8192-4219
    return dict(bytes=size,pieces=pieces,wire=cost)


def estimate(h,linked,inputs):
    curve,donors,bases=inputs["curve"],inputs["donors"],inputs["bases"]
    w=h.workspace(6,inputs["bands"][9][1])
    leases=h.high_leases(w,inputs["bands"][9][1])
    eight=eight_job(h,inputs["bands"],curve)
    rates={key:v["count"] for key,v in linked["issue"].items()}
    native=rates["native"]
    # Preserve the entire old command shell. No SP DMA speedup assumed.
    delta6=rates["six"]-native+8
    delta8=rates["eight"]-native+8
    linear=ceil((49152+1024+512)*46.875/304.5)
    extra_cycles=h.rates(w,donors[0],h.Price())["extra"]
    hz=h.PER_MS

    def compare(job,bits,delta,bound,*,wire=100,serial=False,detail=False):
        # schedule's multiplier is a signed delta to the measured W bracket.
        bill=h.Price(unpack=delta/extra_cycles,bound=bound,wire_pct=wire,serial=serial)
        h.require(h.rates(w,donors[0],bill)["extra"]==delta,"unpack rounding")
        emb=lookup(h,bits,w,curve)
        if bits==0: emb=dict(wire=0,pieces=0)
        rows=[]
        for d in donors:
            base=bases[str(d["id"])]
            r=h.schedule(w,job,d,base,emb,bill,details=detail and d is donors[0])
            if not bits:  # native control has no alternative gather or bias
                r["wall"]-=3072+r["embedding"]
                r["gain"]+=3072+r["embedding"]
                r["embedding"]=0
            rows.append(r)
        keys=("wall","gain","command","screen","fold","guard","embedding","late",
              "high_wire","low_wire","exposed_refine","refine")
        mid={key:median(r[key] for r in rows) for key in keys}
        mid["gain_ms"]=mid["gain"]/hz
        mid["gains"]=[r["gain"] for r in rows]
        if detail: mid["opening_waves"]=rows[0]["trace"][:4]
        return mid

    def limit(job):
        a,b=0,24000
        while a+1<b:
            m=(a+b)//2
            if compare(job,6,m,24)["gain"]>=0: a=m
            else: b=m
        return a

    ref=compare(eight,0,0,0)
    full=compare(eight,8,delta8,8,detail=True)
    metrics=dict(imem=linked["layout"]["imem"],dmem=linked["layout"]["dmem"],
                 bands_checked=linked["checks"]["bands"],partial_rows=linked["checks"]["partial_rows"],
                 chunks_per_arm=linked["checks"]["chunks_per_arm"],
                 words_checked=linked["checks"]["complete_rows"],
                 reference=median(b["wall"] for b in bases.values()),
                 matched_native=ref["wall"],transposed_eight=full["wall"],
                 transpose_only_ms=full["gain_ms"],wire_difference=-ref["high_wire"]+bases["4"]["wired"],
                 issue_difference_6=delta6,issue_difference_8=delta8,sp_extra=linear)
    for key,cost in linked["issue"].items():
        for k in ("instructions","vu","su","cycles","count"):
            metrics[f"{key}_{k}"]=cost[k]
    controls={}
    for key,mask in inputs["masks"].items():
        job=h.make_work(w,mask["runs"],curve,"online_band")
        geometry=h.geometry(job)
        h.require(geometry==mask["plan"],"prior cuts changed")
        main=compare(job,6,delta6,24,detail=True)
        limit_ticks=limit(job)
        sensitivities=dict(no_credit=compare(job,6,8,24),
                           extra_dma=compare(job,6,linear+8,24),
                           slower_wire=compare(job,6,delta6,24,wire=110),
                           serial_refine=compare(job,6,delta6,24,serial=True),
                           expensive_host=compare(job,6,delta6,72),
                           original_unpack=compare(job,6,extra_cycles,24))
        controls[key]=dict(main=main,sensitivity=sensitivities,prior=mask["prior"],
                           plan=geometry,break_even=limit_ticks)
        metrics.update({key+"_gain_ms":main["gain_ms"],key+"_limit":limit_ticks,
                        key+"_packed_over_w8_ms":median(x-y for x,y in zip(main["gains"],full["gains"]))/hz,
                        key+"_over_279_ms":median(x-y for x,y in zip(main["gains"],mask["prior"]))/hz})
        for k,v in sensitivities.items():
            metrics[key+"_"+k+"_ms"]=v["gain_ms"]
    return dict(control=ref,eight=full,six=controls,metrics=metrics,
                trace_keys=["band","pre","command","screen","next_wire","next_observed",
                            "refine_bill","wall"],
                gather_bytes={i:lookup(h,i,w,curve)["bytes"] for i in (6,8)},
                first_high=leases[:4],donors=[d["id"] for d in donors],
                geometry=w)

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.295
