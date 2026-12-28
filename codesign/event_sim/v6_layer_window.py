"""Transfer measured joined-input to O11 prices without granting a free poll.

Use the complete lean wall once. The QKV prefix is page-translated, and
the output stream uses the actual long-first fragments and slot lifetimes.
Only a difference of two identical controller models changes the O cost.
No consumer starts until its last PI piece has joined.
"""
from . import v6_owned_window as ow
from .v6_stream_price import PINS


PHASES = ("qkv","handoff","rotary","append_poll","reader","reader_poll","o_prep","prep_poll","o_stream")


def middle(rows, arm):
    """Round cumulative boundaries together so all stages sum to median wall."""
    samples = sorted((s for s in rows if s["arm"] == arm), key=lambda s:s["total"])
    if len(samples) != 4:
        raise ValueError("need four lean observations per arm")
    a, b = samples[1:3]
    out = dict(ids=[a["id"], b["id"]])
    twice = last = 0
    for name in PHASES:
        twice += a[name] + b[name]
        end = (twice+1)//2
        out[name] = end-last
        last = end
    if twice != a["total"] + b["total"]:
        raise ValueError("open physical layer wall")
    out["total"] = last
    for name in ("act","const","q_tags","v_tags"):
        out[name] = (a[name]+b[name]+1)//2
    return out


CURVES = {"context": ("v6-qkv-context", "t", "V6QX"),
          "qd-control": ("v6-qkv-distribution", "q", "V6QD q"),
          "qd-regular": ("v6-qkv-distribution", "r", "V6QD r")}


def context_curve(receipt, mode="context"):
    """Piecewise-linear reader duration only. The 64→65 step is measured."""
    target, group, label = CURVES[mode]
    if (receipt is None or receipt["target"]!=target or
            receipt["rom_zhash"]!=PINS[target] or
            receipt["evidence"]!="MEASURED-PHYS" or receipt["hz"]!=46875000):
        raise ValueError(f"missing physical {label} reader")
    from .v6_context_price import LIVE
    rows=receipt["middle"][group]
    knots=[rows[str(n)]["reader"] for n in LIVE]
    curve=[None]*(LIVE[0]-1)
    for a,b,x,y in zip(LIVE[:-1],LIVE[1:],knots[:-1],knots[1:],strict=True):
        if min(x,y)<=0:
            raise ValueError(f"invalid {label} reader anchors")
        curve.extend(x+((i-a)*(y-x)+(b-a)//2)//(b-a) for i in range(a,b))
    return curve+[knots[-1]]


def install(cal, obs, arm, reader="point", context=None):
    from .v6_projection import addresses, parts
    concurrent=obs["target"]=="v6-qkv-concurrent"
    if (arm not in (("r","c") if concurrent else ("f","r")) or reader not in ("point","ratio",*CURVES) or cal.get("owned")
            or cal.get("kv_clock",{}).get("mode")!="t" or cal.get("decode_value",{}).get("mode")!="scheduled"
            or cal["value"]!="t" or cal["scale"]!="s" or not cal.get("long_first")
            or "prompt_value" in cal or "joint" in cal["decode_value"]):
        raise ValueError("requires aligned scheduled V, paired attention and no other anchor")
    if (obs["evidence"]!="MEASURED-PHYS" or not (concurrent or obs["target"]=="v6-qkv-layer")
            or obs["rom_zhash"]!=PINS[obs["target"]] or obs["hz"]!=46875000
            or (obs["metrics"]["layer"],obs["metrics"]["live"])!=(3,34)):
        raise ValueError("wrong V6QL source")
    d = obs["diagnostic"][arm]
    lean = middle(obs["samples"], arm)
    where = addresses(cal["placement"])
    match = [ow._matches(parts(i, where),d["qkv"]) for i in range(12)]
    transfer = []
    for i in range(12):
        cuts = parts(i,where)[20:]
        transfer.append([[n for _,n in sorted(seq,key=lambda x:-x[1])] for _,_,seq in cuts])
    observed = [(p["band"],p["size"],p["offset"]) for p in d["o_pi"]]
    aligned = [(b,n,a-min(x for x,_ in seq)) for _,b,seq in parts(3,where)[21:]
               for a,n in sorted(seq,key=lambda x:-x[1])]
    if (not all(match) or observed!=aligned or any(s[:4]!=[[ow.Q4]]*4 for s in transfer)
            or any(x["busy"] for x in d["o_pi"][:3])):
        raise ValueError("unsupported QKV phase or output prefix")
    kv=cal["kv_clock"]
    # The V6PA insertion table charges phase construction at the first
    # layer only. The L3 anchor contains no construction in the CASE.
    reference = dict(lean, reader_mode=reader, reader34=sum(kv["attention"][33]),
                     insert34=kv["insert"][33][3], cuts=transfer[3],
                     o_work=[x["work"] for x in d["o"]],
                     src=obs["rom_zhash"], prefix=d["o_pi"][:3])
    if reader in CURVES:
        if arm=="f":
            raise ValueError("V6QX and V6QD use reduced cache maintenance only")
        reference.update(reader_curve=context_curve(context,reader), reader_src=context["rom_zhash"])
    elif context is not None:
        raise ValueError("unexpected context curve")
    spans,wires=ow._pack(d["qkv"],lean["qkv"])
    delta=[0]*12
    for i,key in ((2,"q2b10"),(10,"k10b1")):
        delta[i]=round(cal["clocks"][key]["idle"]-cal["clocks"]["o"]["idle"])
    owned=dict(arm=arm, match=match, lease=obs["lease"]["total"], scale_delta=delta,
               spans=spans,wires=wires,total=lean["qkv"],q=lean["q_tags"],v=lean["v_tags"],
               layer=reference)
    if concurrent:
        if (len(d["qkv"].get("workers",()))!=(16 if arm=="c" else 0) or
                obs["ucode"]["bytes"]!=1376 or obs["ucode"]["total"]<=0):
            raise ValueError("missing concurrent worker pricing")
        owned.update(prefix="V6QC ",concurrent=arm=="c")
        reference.update(upload=obs["ucode"]["total"] if arm=="c" else 0)
    return dict(cal,owned=owned)


def stream(cuts, price, full, pi, *, checkpoints=1, probe_cost=256):
    """Run O0..O11 after the first three future reads have joined.

    The outstanding request can be sampled between calls. A busy sample
    before a non-dependent consumer never waits. The next available band
    cannot overwrite an input while it is still in use.
    """
    if checkpoints not in (1, 2, 4, 8) or probe_cost < 0:
        raise ValueError("invalid O checkpoint schedule")
    now=0
    spans=[]
    ready=4
    active=None
    todo=iter((b,j,n) for b in range(4,12) for j,n in enumerate(cuts[b]))
    head=next(todo,None)
    def add(dt, term, label, who):
        nonlocal now
        if dt < 0:
            raise ValueError("backwards output interval")
        if dt:
            spans.append((now,now+dt,term,label,who))
        now+=dt

    def launch(consumed):
        nonlocal head, active
        if not head or active or head[0]>=consumed+4:
            return
        b,j,n=head
        name=f"O{b} part {j+1}/{len(cuts[b])} · {n} B · slot {b%4}"
        if not j and (full or b in (4,8)):
            add(price["q_tags"],"weight_tags",name+" trailer fence",("cpu",))
        lead, wire, fee = pi(n)
        add(lead,"pi_host",name+" issue",("cpu","pi"))
        spans.append((now,now+wire,"wire",name,("pi",)))
        active=(b,j,now+wire,fee,name)
        head=next(todo,None)

    def poll(consumed, required):
        nonlocal active, ready
        if active and (required or now>=active[2]):
            b,j,stop,fee,name=active
            if stop>now:
                add(stop-now,"pi_exposed",name,())
            add(fee,"pi_host",name+" join",("cpu","pi"))
            if ready!=b:
                raise ValueError("noncontiguous O release")
            if j+1==len(cuts[b]):
                ready+=1
            active=None
        launch(consumed)

    for i, work in enumerate(price["o_work"]):
        while ready<=i:
            if not active:
                raise ValueError("missing output lease")
            poll(i, True)
        poll(i,False)
        label=f"O{i} · zero then Q4 · slot {i%4}"
        for j in range(checkpoints):
            if j and active and head and head[0]<i+4:
                # Same four slots. The in-flight consumer still owns i.
                add(probe_cost,"pi_host",f"O{i} probe",("cpu",))
                poll(i,False)
            add(work*(j+1)//checkpoints-work*j//checkpoints, "attn4",
                label if not j else f"O{i} continue · slot {i%4}",("cpu","rsp"))
        launch(i+1)
    if head or active or ready!=12:
        raise ValueError("incomplete output stream")
    return now, spans


def play(owned, tasks, pi, now, wall, stats, mark, waits, emit, layer, pos, insert, shares, keys):
    price=owned["layer"]
    prefix=owned.get("prefix","V6QL ")
    cuts=[[n for _,n in pieces] for role,b,pieces,_ in tasks[20:]]
    if len(cuts)!=12 or cuts[:4]!=[[ow.Q4]]*4 or any(sum(seq)!=ow.Q4 for seq in cuts):
        raise ValueError("unmatched first output cuts")
    first=now
    def work(ticks,term,who,label):
        nonlocal now
        if ticks<0:
            raise ValueError("negative phase duration")
        if emit and ticks:
            mark(now,now+ticks,who,prefix+label)
        wall[term]+=ticks
        now+=ticks

    # Handoff and the three phase-boundary checkpoints include issue and
    # join costs. Use their observed slice only once. Never move launch
    # before its last consumer. The O1..3 slots previously held V1..3.
    wire=pi(ow.Q4)[1]
    pending=None
    def edge(n,dt,term,what):
        nonlocal pending
        prior=price["prefix"][n-1] if n else None
        nextp=price["prefix"][n] if n<3 else None
        issue=(nextp["len"]-nextp["open"]) if nextp else 0
        clear=(prior["clear"]-prior["join"]) if prior else 0
        if clear+issue>dt:
            # Cumulative phase wall is lean. Diagnostic splits are only
            # an attribution, never extra time.
            clear=round(dt*clear/(clear+issue))
            issue=dt-clear
        work(dt-clear-issue,term,("cpu",),what)
        if pending is not None:
            if now<pending:
                raise ValueError("early O read would defer outside calibrated phase")
            work(clear,"pi_host",("cpu","pi"),f"O{n} checkpoint and release")
        if nextp:
            work(issue,"pi_host",("cpu","pi"),f"O{n+1} issue incl tags")
            pending=now+wire
            stats["pi_wire"]+=wire
            if emit:
                mark(now,pending,("pi",),prefix+f"O{n+1} · slot {n+1} · estimated wire")
    edge(0,price["handoff"],"body_other","QKV published")
    edge(1,price["rotary"]+price["append_poll"]+insert-price["insert34"],
         "rope_and_kv","rotate and split rounded append")
    reader=sum(shares)
    if price["reader_mode"] in CURVES:
        reader=price["reader_curve"][pos]
        if reader is None:
            raise ValueError("measured context starts at live 4")
    elif pos==33:
        reader=price["reader"]
    elif price["reader_mode"]=="ratio" and pos<64:
        reader=round(reader*price["reader"]/price["reader34"])
    if emit:
        origin=CURVES[price["reader_mode"]][2]+" " if price["reader_mode"] in CURVES else prefix
        mark(now,now+reader,("cpu",),origin+"paired attention · live "+str(pos+1))
    ticks=round(reader*shares[0]/sum(shares)),round(reader*shares[1]/sum(shares))
    wall.update(dict(zip(keys,(*ticks,reader-sum(ticks)),strict=True)))
    now+=reader
    edge(2,price["reader_poll"],"pi_host","post-reader dispatch")
    work(price["o_prep"],"body_prepare",("cpu",),"O activation and writeback")
    edge(3,price["prep_poll"],"pi_host","pre-O dispatch")

    base,_=stream(price["cuts"],price,owned["arm"]=="f",pi)
    raw,events=stream(cuts,price,owned["arm"]=="f",pi,
                      checkpoints=owned.get("o_checkpoints",1),probe_cost=owned.get("o_probe_cost",256))
    # Translate only the difference due to cuts. The same factor maps
    # every cumulative boundary into the lean elapsed observation.
    target=price["o_stream"]+raw-base
    def at(t):
        return now+round(t*target/raw)
    for idx,(a,b,term,label,who) in enumerate(events):
        lo,hi=at(a),at(b)
        if hi<=lo:
            raise ValueError("collapsed O event")
        if term=="wire":
            stats["pi_wire"]+=hi-lo
        else:
            wall[term]+=hi-lo
        if emit:
            if term=="pi_exposed":
                successor=events[idx+1]
                if successor[0]!=b or successor[2]!="pi_host" or not successor[3].endswith(" join"):
                    raise ValueError("PI wait lacks its closing join")
                waits.append(dict(start=lo,end=hi,resource="cpu",state="blocked",blocked_by="pi",
                                  task=f"L{layer} {label}",cause="Waiting for complete O input",
                                  release=at(successor[1]),confidence="estimated from matched O service"))
            else:
                mark(lo,hi,who,prefix+label+" · estimated")
    stats.update(pi_reads=sum(map(len,cuts[1:])),pi_bytes=11*ow.Q4,attn4_calls=12,
                 layer_windows=1,output_recut=raw-base,output_anchor=price["o_stream"]-base)
    now+=target
    expected=price["total"]-price["qkv"]+raw-base+insert-price["insert34"]+reader-price["reader"]
    if now-first!=expected:
        raise ValueError("lost ordered layer work")
    return now


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.247
