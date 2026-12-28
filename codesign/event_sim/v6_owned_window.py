"""Transfer the scheduled grouped QKV window only where all its cuts match.

A reservation is distinct from a wire. Lean paired samples set elapsed
time. Diagnostic samples divide that time and bracket internal ownership.
"""
from .v6_stream_price import PINS

PAGE = 131072
Q4 = 28416
V8 = 52224
Q0 = 0x100a0000
V0 = Q0 + 16 * Q4


def _matches(bands, diag):
    # Compare all fragments, not just starting page phases or byte totals.
    base = bands[0][2][0][0]
    delta = base - Q0
    if delta % PAGE or bands[16][2] != ((V0+delta, V8),):
        return False
    actual = sorted((i, start-delta, n) for i, (_, _, pieces) in enumerate(bands[:21])
                    if i not in (0, 16) for start, n in pieces)
    return actual == sorted((p["band"], p["src"], p["size"]) for p in diag["pi"])


def _pack(diag, target):
    """Return exclusive regions plus wires for one calibrated lean window."""
    if len(diag["pi"]) != 24 or diag["busy_joins"] or len(diag["qk"]) != 16 or len(diag["v"]) != 4:
        raise ValueError("expected the complete all-joined V6QO witness")
    spans, wires = [], []

    def shift(t):
        return round(t*target/diag["total"])

    def reserve(a, b, term, resources, name):
        spans.append((shift(a), shift(b), term, resources, name))

    jobs = {w["seg"]:w for w in diag.get("workers",())}
    per_band = {w["band"]:w for w in jobs.values()}
    for q in diag["qk"]:
        i = q["band"]
        label = ("Q" + str(i) if i < 12 else "K" + str(i-12)) + " · scheduled Q4"
        if not jobs:
            reserve(q["start"], q["end"], "attn4", ("cpu","rsp"), label)
            continue
        job=per_band[i]
        group=job["seg"]
        # The worker has exclusive use of the SP until CPU observation.
        # Its clear moment within this reservation is unobserved.
        name=f"V{group//6} · {job['head_groups']} groups with {label}"
        for lo,hi,term,roles,text in (
                ("start","kick","attn4",("cpu","rsp"),label+" submit"),
                ("kick","work_lo","attn4",("cpu","rsp"),label+" setup"),
                ("work_lo","work_hi","attn8",("cpu","rsp"),name+" reserved"),
                ("work_hi","join","attn4",("cpu","rsp"),label+" pre-join"),
                ("join","done","attn4",("cpu","rsp"),label+" status observation"),
                ("done","reduce_end","attn4",("cpu",),label+" ordered reduction")):
            if shift(job[lo])!=shift(job[hi]):
                reserve(job[lo],job[hi],term,roles,text)
    # V cycles within six issue→join windows are measured together. Allocate
    # proportionally and leave the remainder unknown. Never occupy a join.
    for j, v in enumerate(diag["v"]):
        group = diag["pi"][6*j:6*j+6]
        disjoint = {k for k,w in jobs.items() if w["head_groups"]==8}
        space = sum(r["join"]-r["length_at"] for r in group if r["seq"] not in disjoint)
        remaining = v["work"]-sum(w["work"] for k,w in jobs.items() if k//6==j)
        if not 0 < remaining <= space:
            raise ValueError("V work exceeds available intervals")
        done = allocated = 0
        for p in group:
            a,b,c,d = (p[k] for k in ("open","length_at","join","clear"))
            if not 0 <= a < b < c < d <= diag["total"] or p["busy"]:
                raise ValueError("bad PI order")
            band = p["band"]
            name = ("Q"+str(band) if band<12 else "K"+str(band-12) if band<16
                    else "V"+str(band-16) if band<20 else "O0")
            name += f" +{p['offset']} · {p['size']} B → 0x{p['dst']:x}"
            reserve(a,b,"pi_host",("cpu","pi"),name+" issue incl cache")
            reserve(c,d,"pi_host",("cpu","pi"),name+" join through clear")
            wires.append((shift(b),shift(c),p["size"],name))
            if p["seq"] in disjoint:
                continue
            done += c-b
            total = round(remaining*done/space)
            width = total-allocated
            left = b + (c-b-width)//2
            reserve(left,left+width,"attn8",("cpu",),f"V{j} · ordered FP32 group {p['seq']%6+1}/6 estimated")
            allocated=total
    cursor = 0
    result = []
    for a,b,term,who,label in sorted(spans):
        if not cursor <= a < b <= target:
            raise ValueError("overlapping grouped QKV components")
        if cursor < a:
            result.append((cursor,a,"body_other",("host_fixed",),"QKV unassigned gap"))
        result.append((a,b,term,who,label))
        cursor=b
    if cursor < target:
        result.append((cursor,target,"body_other",("host_fixed",),"QKV result handoff"))
    if sum(n for a,b,n,name in wires) != 611328:
        raise ValueError("wrong QKV traffic")
    return result,wires


def install(cal, obs, mode):
    from .v6_projection import addresses, parts
    if (mode not in ("f","r") or cal.get("decode_value",{}).get("mode") != "scheduled"
            or cal["value"] != "t" or cal["scale"] != "s" or not cal.get("long_first")
            or "prompt_value" in cal or "joint" in cal["decode_value"]):
        raise ValueError("need a scheduled ordered FP32 decode with four landings")
    if (obs["evidence"] != "MEASURED-PHYS" or obs["rom_zhash"] != PINS["v6-qkv-owned"]
            or obs["target"] != "v6-qkv-owned" or obs["hz"] != 46875000):
        raise ValueError("wrong QKV clock source")
    diag=obs["diag"][mode]
    origins=addresses(cal["placement"])
    match=[_matches(parts(i,origins),diag) for i in range(12)]
    if not any(match):
        raise ValueError("cannot translate a single QKV window")
    metrics=obs["metrics"]
    price={k:round(metrics[mode+"_"+k]) for k in ("total","v","q")}
    spans,wires=_pack(diag,price["total"])
    # Two real exceptional Q4 scale masks. V6QO uses the common shape.
    # Estimate their incremental cost from V6D without overlapping it twice.
    delta=[0]*12
    for i,key in ((2,"q2b10"), (10,"k10b1")):
        delta[i]=round(cal["clocks"][key]["idle"]-cal["clocks"]["o"]["idle"])
    owned=dict(price, arm=mode, lease=metrics["lease_total"], match=match,
               spans=spans, wires=wires, scale_delta=delta)
    return dict(cal, owned=owned)


def enabled(cal, layer, slots, long_first, blocked, landing):
    owned = cal.get("owned")
    if not owned or slots != 4 or not long_first or blocked or not owned["match"][layer]:
        return None
    if layer and (not landing or landing[:2] != ("v",0) or landing[3] != V8):
        return None
    return owned


def play(owned, layer, pi, now, wall, stats, mark, emit):
    """Keep actual PI fences. Transfer the diagnostic attribution to the lean wall."""
    start = now
    extra = owned["scale_delta"][layer]
    prefix = owned.get("prefix","V6QL " if "layer" in owned else "V6QO ")
    used = False
    for a,b,term,who,label in owned["spans"]:
        end=now+b-a
        if ((layer == 2 and label.startswith("Q10 ·")) or (layer==10 and label.startswith("K1 ·"))) and (
                not owned.get("concurrent") or label.endswith("ordered reduction")):
            end+=extra
            label+=" · V6D scale mask estimate"
            used=True
        if emit:
            mark(now,end,who,prefix+label)
        wall[term]+=end-now
        if owned.get("concurrent") and "rsp" in who:
            stats["qk_reserved"]+=end-now
        now=end
    if now-start != owned["total"]+extra:
        raise ValueError("missing scale clock")
    # Q4 work follows the joined previous read. A delta shifts subsequent
    # wires, never their duration or the prior transfer.
    shift=0
    if used:
        shift=next(b for a,b,t,r,label in owned["spans"]
                   if label.startswith("Q10 ·" if layer==2 else "K1 ·") and
                   (not owned.get("concurrent") or label.endswith("ordered reduction")))
    for a,b,n,label in owned["wires"]:
        left=start+a+(extra if used and a>=shift else 0)
        duration=min(b-a,pi(n)[1])
        if duration <= 0:
            raise ValueError("bad grouped PI interval")
        stats["pi_wire"]+=duration
        if emit:
            mark(left,left+duration,("pi",),prefix+label+" estimated transfer")
    if owned.get("concurrent"):
        stats["qk_adjust"]=stats["qk_reserved"]-wall["attn4"]
    stats.update(attn4_calls=16,attn8_calls=4,pi_reads=24,pi_bytes=611328,owned_windows=1)
    return now


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.227
