"""Physical ownership and a common causal clock for V8 Q4_K Q/K/O and Q8_0 V.

An input vector is prepared once for Q and K, once again after attention
for O. V sees the normalized FP32 input. A ready time never retires a PI
lease on its own: the CPU must also perform its priced join.
"""
from collections import Counter
from functools import lru_cache
from math import ceil
from operator import itemgetter

from .pi_cuts import pi_cuts
from .v6_stream_price import PINS
from . import v6_position_price as position
from . import v6_k3_window
from . import v6_owned_window, v6_layer_window

START = 0x01980000  # virtual origin for band phase, never an issued address
RETAIN_END = 0x01900000
PROGRAM = (0x01967000,0x019E7000)
AFTER_PROGRAM = 0x019E7400
K2 = 0x02500000
END = 0x02530000
PAGE = 131072
Q4 = 64*3*148
V8 = 64*24*34
ROWS = (("q",12), ("k",4), ("v",4), ("o",12))
BANDS = tuple(f"{role.upper()}{i}" for role,n in ROWS for i in range(n))
_band_addresses = itemgetter(*BANDS)
LAYER = 28*Q4+4*V8
SHAPES = {(2,"q",10):"q2b10",(10,"k",1):"k10b1"}
PRIOR_V = 64*768//32*583//2
CLOCKS = ("qk","softmax","av")


def panel(data, target):
    if data.get("rom_zhash")!=PINS[target] or data.get("evidence")!="MEASURED-PHYS":
        raise ValueError("expected physical "+target)
    return data


def with_router(clock, data, arm="p"):
    """Post-attention FFN norm + scores + top four + probabilities, once.

    The host prior combined the residual add (160 us) and FFN norm
    (215 us). Keep just that add. This does not price the distinct
    pre-attention normalization or any speculative router invocation.
    """
    target=data["target"]
    if (target,arm) not in {("v6-early-router","p"),("v6-router-layout","b"),
                            ("v6-router-layout","s"),("v6-router-layout","p")}:
        raise ValueError("need a physical post-attention arm")
    calls=panel(data,target)["clocks"]["regular"][arm]
    if calls["prob"]<=0 or calls["wall"]<=calls["scores"] or data["hz"]!=46875000:
        raise ValueError("missing post-attention cost")
    return dict(clock,post_route=dict(rom=data["rom_zhash"],arm=arm,router=round(calls["wall"]),
                                     residual_norm=7500,scope="cold regular resident FP32 per row"))


def route_host(clock,host):
    if clock and "post_route" in clock:
        stage=clock["post_route"]
        return dict(host,router=stage["router"],residual_norm=stage["residual_norm"])
    return host


def mapping(start=START):
    """Pad only when the first Q band itself would straddle the page seam."""
    base=start
    offsets=[]
    for _ in range(12):
        if base%PAGE+Q4>PAGE:
            base+=PAGE-base%PAGE
        offsets.append(base)
        base+=LAYER
    if start < START or start%512 or base>END:
        raise ValueError("expanded body crosses retention, guard or prefix ownership")
    return tuple(offsets)


def addresses(placement):
    """Hashable legacy starts or exact Q/K/V/O band origins after JSON transfer."""
    if "origins" in placement:
        return tuple(map(_band_addresses,placement["origins"]))
    return tuple(placement["virtual_bases"])


@lru_cache(None)
def parts(layer, bases=mapping()):
    """No single LEN crosses a 128 KiB page or another owner's bytes."""
    explicit=isinstance(bases[layer],tuple)
    base=bases[layer][0] if explicit else bases[layer]
    spans=[]
    for role,n in ROWS:
        size=V8 if role=="v" else Q4
        for band in range(n):
            # Keep the controller resident. The bottom 14 bands move by
            # exactly four pages. K2 is the sole out-of-order whole band.
            source=base
            if explicit:
                source=bases[layer][len(spans)]
            elif layer==0 and (role=="q" or role=="k" and band<2):
                source-=START-RETAIN_END
            elif layer==0 and role=="k" and band==2:
                source=K2
            pieces=tuple(pi_cuts(source,size,PAGE,cap=65536))
            if (sum(k for _,k in pieces)!=size or any(a%8 or k%8 or
                        a//PAGE!=(a+k-1)//PAGE for a,k in pieces)):
                raise ValueError("bad projection packet")
            spans.append((role,band,pieces))
            base+=size
    if (not explicit and base!=bases[layer]+LAYER) or len(spans[0][2])!=1:
        raise ValueError("first Q is not a valid lifted band")
    return tuple(spans)


def plan(bases=mapping()):
    explicit=bool(bases) and isinstance(bases[0],tuple)
    if explicit:
        if len(bases)!=12 or any(len(row)!=len(BANDS) or any(a%64 for a in row) for row in bases):
            raise ValueError("invalid per-band origins")
    elif (len(bases)!=12 or bases[0]<START or bases[-1]+LAYER>END or
          any(b%512 for b in bases) or any(a+LAYER>b for a,b in zip(bases,bases[1:]))):
        raise ValueError("bad body placement")
    counts=Counter()
    starts=[]
    intervals=[]
    for layer in range(12):
        starts.append(parts(layer,bases)[0][2][0][0])
        for role,_,pieces in parts(layer,bases):
            counts[role]+=len(pieces)
            intervals.extend((a,a+n) for a,n in pieces)
    extents=[]
    for lo,hi in sorted(intervals):
        if (lo<RETAIN_END or hi>END or lo<AFTER_PROGRAM and hi>PROGRAM[0] or
                extents and lo<extents[-1][1]):
            raise ValueError("overlap with another packet, program, retained or lazy prefix")
        if extents and lo==extents[-1][1]:
            extents[-1][1]=hi
        else:
            extents.append([lo,hi])
    if sum(b-a for a,b in extents)!=12*LAYER:
        raise ValueError("incomplete expanded layout")
    return dict(starts=starts,virtual_bases=starts if explicit else list(bases),extents=extents,
                program=list(PROGRAM),k2=bases[0][BANDS.index("K2")] if explicit else K2,
                end=extents[-1][1],bytes=12*LAYER,
                slack_after=END-extents[-1][1],requests=dict(counts),
                holes=extents[-1][1]-extents[0][0]-(AFTER_PROGRAM-PROGRAM[0])-12*LAYER,
                **(dict(origins=[dict(zip(BANDS,row)) for row in bases]) if explicit else {}))


def calibration(body, scale="s", value=None, impl=None, bases=None, *, long_first=False,
                qkv_aligned=False):
    if qkv_aligned:
        if bases is not None:
            raise ValueError("choose either custom bases or the aligned QKV map")
        from .v6_qkv_boundary import aligned
        bases=addresses(dict(origins=aligned(relocate_l0=True)))
    if scale not in ("s","w"):
        raise ValueError("unknown body precision")
    panel(body,"v6-body-scale")
    clocks={k:dict(body["clocks"][k][scale]) for k in ("q2b10","k10b1","o")}
    prep=body["details"]
    # Cold-start serial service at the linked per-group prior. No measured
    # transfer delta is applied to V unless its exact reader is selected.
    v=dict(idle=PRIOR_V, work_delta=0, bytes=V8)
    if value is not None:
        if impl in ("rsp","a12"):
            panel(value,"v6-value-"+impl)
            v=dict(value["clocks"]["regular"])
        else:
            panel(value,"v6-value-q8")
            v=dict(value["clocks"][impl])
    elif impl is not None:
        raise ValueError("missing V calibration")
    clocks["v"]=v
    for name,clock in clocks.items():
        if clock["bytes"]!=(V8 if name=="v" else Q4):
            raise ValueError("wrong matched issue length")
    return dict(clocks=clocks,scale=scale,setup=prep["q2b10"]["prep"]["setup"],
                qk_act=prep["q2b10"]["prep"]["act"],o_act=prep["o"]["prep"]["act"],
                placement=plan(mapping() if bases is None else tuple(bases)),
                value=impl or "linked-583",value_rom=value and value["rom_zhash"],
                long_first=long_first,body_rom=body["rom_zhash"])


VALUE_LAYOUTS = ("native", "stripe32", "scheduled")


def with_decode_value(cal,obs,mode="c"):
    """Use an exact four-chain decode clock, leaving prompt and math identity intact."""
    matched=mode in VALUE_LAYOUTS
    panel(obs,"v6-value-exact-pair" if mode=="scheduled" else
          "v6-value-block" if matched else "v6-value-ordered")
    if (cal["value"]!="t" or "prompt_value" in cal or mode not in ("t","c","s","n",*VALUE_LAYOUTS)
            or obs.get("hz")!=46875000):
        raise ValueError("ordered single-input FP32 V required")
    key={"native":"c","stripe32":"b","scheduled":"x"}.get(mode,mode)
    v=obs["clocks"][key]
    if v["rows"]!=1 or v["bytes"]!=V8 or min(v["idle"],v["active"])<=0:
        raise ValueError("wrong ordered V band")
    return dict(cal,decode_value=dict(mode=mode,rom=obs["rom_zhash"],clock=v))


def with_value_pair(cal,obs,mode="m",copy_MB_s=100):
    """Prefill-only clock. Both arms hold the next PI poll until both rows finish."""
    matched=mode in VALUE_LAYOUTS
    panel(obs,"v6-value-exact-pair" if mode=="scheduled" else
          "v6-value-prompt" if matched else "v6-value-multi")
    if (cal["value"]!="t" or "decode_value" in cal or mode not in ("s","m",*VALUE_LAYOUTS) or copy_MB_s<0
            or obs.get("hz")!=46875000):
        raise ValueError("paired prompt V requires the ordered FP32 reader")
    single,pair={"native":("t","m"),"stripe32":("b","s"),"scheduled":("x","p")}.get(mode,("t",mode))
    for key,rows in ((single,1),(pair,2)):
        c=obs["clocks"][key]
        if c["rows"]!=rows or c["bytes"]!=V8 or min(c["idle"],c["active"])<=0:
            raise ValueError("incompatible prompt V command")
    # Both control and candidate can scatter their final vectors from the
    # cache-disjoint slots. A zero rate requests the direct FP16 handoff
    # sensitivity, with conversion still charged once in rope_and_kv.
    return dict(cal,prompt_value=dict(mode=mode,rom=obs["rom_zhash"],single=obs["clocks"][single],
                     pair=obs["clocks"][pair],copy_MB_s=copy_MB_s,
                     copy_count=ceil(512*46.875/copy_MB_s) if copy_MB_s else 0))


def check_value_layout(prompt, decode):
    """A single immutable V packet layout serves both phases of the request."""
    left,right=((x or {}).get("mode") for x in (prompt,decode))
    if left==right=="scheduled":
        if prompt.get("rom")!=PINS["v6-value-exact-pair"] or decode.get("rom")!=prompt.get("rom"):
            raise ValueError("mismatched scheduled V clocks")
        return
    if left in VALUE_LAYOUTS or right in VALUE_LAYOUTS:
        if (left!=right or prompt.get("rom")!=PINS["v6-value-prompt"]
                or decode.get("rom")!=PINS["v6-value-block"]):
            raise ValueError("mismatched prompt and decode V layouts")


def color_pages(rows):
    """22 pages plus one alignment allowance at the 43-row prompt maximum."""
    pairs=(rows+1)//2
    if not 0<rows<=128:
        raise ValueError("invalid colored workspace")
    # Offset 0x1ec0 modulo 8192, with one shared LUT in the first page.
    regions=((64,3072),(0xc80,1024),(0x10c0,3072),(0x1d40,256),(0x1ec0,256))
    if not all(a+n<=b for (a,n),(b,_) in zip(regions,regions[1:])) or sum(regions[-1])>8192:
        raise ValueError("overlapping V inputs and returns")
    return dict(pairs=pairs,bytes=(pairs+1)*8192,period=8192,phase=0x1ec0,regions=regions)


@lru_cache(None)
def landing_part(layer,bases,role):
    """Physical fragment joined before the SD list. Never share the Q0 lease."""
    if layer==0 or role not in ("v","u","q"):
        raise ValueError("no landing at this layer")
    bands=parts(layer,bases)
    if role=="q":
        # Q1 straddles the seam at phase 1, so reserve Q2 there.
        tag,b,pieces=next(x for x in bands if x[0]=="q" and x[1] and len(x[2])==1)
    else:
        tag,b,pieces=next(x for x in bands if x[:2]==("v",0))
    a,n=pieces[-1]
    if n!={"v":V8,"u":25600,"q":Q4}[role] or (role=="u" and pieces[0][1]!=26624):
        raise ValueError("W8 landing does not match the actual source cut")
    return tag,b,a,n


def projection(cal, layer, pi, rows, qrows, attention, host, *, slots=2, lift=False,
               emit=False, long_first=None, block_wire=False, start_pos=None,landing=None):
    """At most one issued PI. Poll only at CPU boundaries. Full bands fence reuse.

    During prefill each weight band serves all active rows. Q and O can
    skip non-final rows of the last layer, while K and V always serve all.
    An unmatched partial carry transfers no measured interference credit.
    """
    if not 1<=slots<=4 or not 0<=qrows<=rows or rows<1 or len(attention)!=3:
        raise ValueError("invalid projection request")
    if (lift and not qrows) or (not qrows and any(attention)):
        raise ValueError("missing live query")
    kv=cal.get("kv_clock")
    if kv:
        insert,attention=position.window(kv,layer,start_pos,rows,qrows)
    tasks=[]
    if long_first is None:
        long_first=cal.get("long_first",False)
    use_rsp=cal["value"] in ("rsp","a12")
    joint=cal.get("decode_value",{}).get("joint")
    for role,band,pieces in parts(layer,addresses(cal["placement"])):
        n=qrows if role in ("q","o") else rows
        if n:
            pieces=tuple(sorted(pieces,key=lambda x:-x[1])) if long_first else pieces
            tasks.append((role,band,pieces,n))
    wall=Counter()
    stats=Counter()
    owned=v6_owned_window.enabled(cal,layer,slots,long_first,block_wire,landing)
    layer_price=owned and owned.get("layer")
    if owned and (rows!=1 or qrows!=1 or use_rsp or joint or
                  (landing and tasks[16][2]!=((landing[2],landing[3]),))):
        raise ValueError("wrong input or V0 landing for owned projection")
    if landing and (rows!=1 or qrows!=1 or not layer):
        raise ValueError("W8 landing requires an eligible decode layer")
    spans=[]
    waits=[]
    now=0
    # next piece to issue and number of fully joined bands
    first=0
    issued=ready=int(lift)
    current=None
    k=0
    def mark(a,b,who,label):
        if emit and b>a:
            spans.append([a,b,list(who),f"L{layer} {label}"])
    def location(i,role,b):
        if slots==4 and (role,b)==("v",0):
            # Landing 0 only has 28,416 B. A whole V0 or its remaining
            # low piece uses the separate 52,224-byte V buffer.
            return "reserved landing 0x641f00"
        if landing and (role,b)==landing[:2]:
            return "reserved landing"
        return f"slot {i%slots}"
    def cpu(term,ticks,label,who=("cpu",)):
        nonlocal now
        if not ticks:
            return
        wall[term]+=ticks
        mark(now,now+ticks,who,label)
        now+=ticks
    def issue():
        nonlocal issued,current,k,ready
        if current is not None or issued>=len(tasks) or issued>=first+slots:
            return
        if owned and first==0 and issued:
            # First post-entry LEN is the V1 high piece in the grouped loop.
            return
        role,b,seq,_=tasks[issued]
        a,n=seq[k]
        if owned and not k and role=="o" and (owned["arm"]=="f" or b in (4,8)):
            cpu("weight_tags",owned["q"],f"O{b} · 48 metadata lines at Q0 rate")
        if landing==(role,b,a,n):
            # A whole prejoined band takes its normal dispatch opportunity.
            # Do not give the next band a free early issue as well.
            if k or len(seq)!=1 or ready!=issued:
                raise ValueError("unexpected prejoined fragment order")
            stats["landed_bytes"]+=n
            issued+=1
            ready+=1
            return
        lead,wire,join=pi(n)
        offset=a-min(src for src,_ in seq)
        name=f"{role.upper()}{b} part {k+1}/{len(seq)} · {location(issued,role,b)}+{offset} · {n} B"
        cpu("pi_host",lead,name+" issue",("cpu","pi"))
        current=(now,now+wire,join,n,name,issued)
        mark(now,now+wire,("pi",),name+" transfer")
        stats["pi_wire"]+=wire
        stats["pi_reads"]+=1
        stats["pi_bytes"]+=n
        k+=1
        if k<len(seq) and landing==(role,b,*seq[k]):
            # The high-address part is already safe. Release the band only
            # at the real join for its remaining low-address bytes.
            stats["landed_bytes"]+=seq[k][1]
            k+=1
        if k==len(seq):
            issued+=1
            k=0
    def join():
        nonlocal current,now,ready
        _,end,fee,n,name,index=current
        if now<end:
            if emit:
                waits.append(dict(start=now,end=end,resource="cpu",state="blocked",blocked_by="pi",
                        task=f"L{layer} {name}",cause="Outstanding source read",release=end+fee,
                        confidence="modeled issue and observed join gate"))
            wall["pi_exposed"]+=end-now
            now=end
        cpu("pi_host",fee,name+" join",("cpu","pi"))
        if index!=ready:
            raise ValueError("noncontiguous PI release")
        if issued>index:
            ready+=1
        current=None
    def dispatch():
        if current is not None and current[1]<=now:
            join()
        issue()
        if current is not None and block_wire:
            join()
    def host_stage(term,cost,label):
        if cost:
            dispatch()
            cpu(term,cost,label)
    if owned:
        if not layer:
            # No W8 issue here. Explicitly buy the V0 entry and keep it
            # joined in the private slot before doing ordinary Q0 work.
            cpu("weight_tags",owned["v"],"V0 · clean-tag maintenance")
            ((a,n),)=tasks[16][2]
            lead,wire,fee=pi(n)
            # Optional service sensitivity for the first V0 only. It cannot
            # issue into unresolved token setup or overlap the prior token.
            if "entry_wire_pct" in owned:
                wire=round(wire*owned["entry_wire_pct"]/100)
            cpu("pi_host",lead,"V0 private entry issue",("cpu","pi"))
            mark(now,now+wire,("pi",),"V0 private entry transfer")
            if emit:
                waits.append(dict(start=now,end=now+wire,resource="cpu",state="blocked",blocked_by="pi",
                                   task="L0 V0 entry",cause="No preceding W8",release=now+wire+fee,
                                   confidence="modeled serialized preload"))
            now+=wire
            wall["pi_exposed"]+=wire
            stats.update(pi_reads=1,pi_bytes=n,pi_wire=wire)
            cpu("pi_host",fee,"V0 private entry join",("cpu","pi"))
        else:
            stats["landed_bytes"]+=landing[3]
        if not lift:
            cpu("weight_tags",owned["q"],"Q0 · 48 metadata lines before PI")
    host_stage("norm",rows*host["norm"],"normalize")
    host_stage("body_setup",cal["setup"],"Q4 image setup")
    if layer_price:
        if layer_price.get("upload"):
            host_stage("body_setup",layer_price["upload"],"Q4 autonomous IMEM upload and fence")
        host_stage("body_prepare",layer_price["act"],"Q/K input, V copy and writeback")
        host_stage("body_setup",layer_price["const"],"Q4 constants and DMA fence")
    else:
        host_stage("body_prepare",rows*cal["qk_act"],"shared Q/K preparation")
    def attend():
        nonlocal now
        if kv:
            desc={"r":"per-layer phases · FP16","h":"shared phases · FP16",
                  "f":"shared phases · expanded","s":"shared phases · split stores",
                  "t":"shared phases · split stores"}[kv["mode"]]
            host_stage("rope_and_kv",insert,"RoPE and rounded K/V · "+desc)
            if qrows:
                # Each measured call interleaves QK, softmax and AV by group.
                # A diagnostic share is not a dispatch or an observed event.
                dispatch()
                end=now+sum(attention)
                mark(now,end,("cpu",),"grouped attention · "+("paired" if kv["reader"]=="t" else "scalar"))
                wall.update(dict(zip(CLOCKS,attention,strict=True)))
                now=end
                host_stage("body_prepare",qrows*cal["o_act"],"O preparation")
            return
        host_stage("rope_and_kv",rows*host["rope_and_kv"],"RoPE and FP16 K/V append")
        for role,cost in zip(CLOCKS,attention):
            host_stage(role,cost,role)
        if qrows:
            host_stage("body_prepare",qrows*cal["o_act"],"O preparation")
    for i,(role,band,pieces,n) in enumerate(tasks):
        if i<first:  # K3 and V0 were included in the preceding joint interval.
            continue
        if role=="o" and band==0:
            attend()
            if use_rsp:
                host_stage("body_setup",cal["setup"],"restore Q4 for O")
        if use_rsp and role=="v" and band==0:
            host_stage("body_setup",cal["clocks"]["v"]["setup"],"Q8 image setup")
            host_stage("body_prepare",rows*cal["clocks"]["v"]["act"],"prepare grouped V inputs")
        while ready<=i:
            issue()
            if current is None:
                if ready>i:
                    break
                raise ValueError("blocked without an issuable source")
            join()
        if owned and i==0:
            if current is not None or ready!=1 or issued!=1 or k:
                raise ValueError("only Q0 and V0 may be live at grouped entry")
            now=v6_owned_window.play(owned,layer,pi,now,wall,stats,mark,emit)
            if layer_price:
                now=v6_layer_window.play(owned,tasks,pi,now,wall,stats,mark,waits,emit,
                                         layer,start_pos,insert,attention,CLOCKS)
                first=ready=issued=len(tasks)
                continue
            first=20
            ready=issued=21
            continue
        if (joint and current is None and ready==issued==i+1 and k==0
                and v6_k3_window.eligible(tasks,i,landing,slots,block_wire)):
            now=v6_k3_window.play(joint,pi,now,wall,stats,mark,waits,layer,emit)
            first=i+3  # Next consumer is V1. Both halves joined inside play().
            ready=issued=i+4
            continue
        key="v" if role=="v" else SHAPES.get((layer,role,band),"o")
        clock=cal["clocks"][key]
        if role=="v" and "decode_value" in cal:
            if n!=1:
                raise ValueError("decode clock cannot price a prompt sweep")
            clock=cal["decode_value"]["clock"]
        stats["attn8_calls" if role=="v" else "attn4_calls"]+=n
        paired=cal.get("prompt_value") if role=="v" else None
        for r in range(0,n,2 if paired else 1):
            quantity=2 if paired and r+1<n else 1
            if paired:
                clock=paired["pair" if quantity==2 else "single"]
                stats["v_pairs" if quantity==2 else "v_singles"]+=1
            unit=round(clock["idle"])
            dispatch()
            cost=unit
            if current and current[1]>now:
                if current[0]==now and current[3]==clock["bytes"]:
                    cost+=round(clock["work_delta"])
                    stats[key+"_paired"]+=1
                    stats["paired_body_delta"]+=cost-unit
                else:
                    stats["partial_body_overlap"]+=1
            slot=location(i,role,band)
            note=f"{role.upper()}{band} × row {r} · {slot}"
            if role=="v" and use_rsp:
                cpu("attn8",cost,note+(" A12" if cal["value"]=="a12" else " A8")+
                    " activation and FP32 reduce",("cpu","rsp"))
            elif role=="v":
                cpu("attn8",cost,note+(" and next · ordered FP32" if quantity==2 else " ordered FP32"))
                if paired:
                    # Do not insert a poll, extra SD credit or another
                    # half conversion between pairs.
                    cpu("v_scatter",quantity*paired["copy_count"],note+" preserve FP32 output")
                    stats["v_scatter_bytes"]+=quantity*512 if paired["copy_count"] else 0
            else:
                cpu("attn4",cost,note+" exact Q4",("cpu","rsp"))
        first=i+1
    if not qrows:
        attend()
    if current or ready!=len(tasks):
        raise ValueError("stale projection lease")
    host=route_host(cal,host)
    cpu("residual_norm",qrows*host["residual_norm"],
        "residual add" if "post_route" in cal else "residual and norm")
    cpu("router",qrows*host["router"],
        "FFN norm, scores, top four and probabilities" if "post_route" in cal else "route")
    stats["pi_hidden"]=stats["pi_wire"]-wall["pi_exposed"]
    if (sum(wall.values())!=now or stats["pi_hidden"]<0 or
            stats["landed_bytes"]!=(landing[3] if landing else 0) or
            stats["pi_bytes"]+stats["landed_bytes"]!=sum(sum(y for _,y in p) for _,_,p,_ in tasks)-lift*Q4):
        raise ValueError("projection calendar does not close")
    return dict(count=now,wall=wall,stats=stats,spans=spans,waits=waits)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
