"""Matched timing for the complete QKV, rotary, reader and output window.

The PI LEN-to-join spans can hide under a consumer. Only host opens, join
observations, and clears are exclusive. The lean and diagnostic clocks
are distinct runs and setup is outside the prejoined window.
"""
from statistics import median

from .v6_qkv_price import MASK, NBYTES, PAIRS, PER_MS, diagnostic


def span(x, y):
    d = (y - x) & MASK
    if not 0 < d < 2**31:
        raise ValueError("noncausal layer span")
    return d


def observation(c, i, arm, *, diag_first=8):
    t, p, s = c["phase"], c["pre"], c["setup"]
    full = arm == "f"
    if ((c["id"], t["id"], p["id"], s["id"], p["seed"], c["arm"], c["diag"])
            != (i, i, i, i, int(i >= diag_first//2), arm, int(i >= diag_first))
            or (c["qkv_bytes"], c["o_bytes"], c["qkv_lens"], c["o_lens"])
            != (NBYTES, 11*28416, 24, 13)
            or (c["qk_mask"], c["v_mask"], c["o_mask"]) != (65535, 15, 4095)
            or (p["q_lines"], p["v_lines"], c["weight_lines"], c["o_lines"])
            != ((48, 3264, 10560, 528) if full else (48, 512, 0, 96))
            or c["check"] != dict(id=i, raw_bad=0, qkv_bad=0, kv_bad=0, attn_bad=0,
                                  o_bad=0, bytes_bad=0, guard_bad=0, dmem_bad=0, ok=1)
            or [len(c[k]) for k in ("pi", "qk", "v", "o")] != ([37, 16, 4, 12] if i >= diag_first else [0]*4)):
        raise ValueError(f"wrong V6QL ownership or correctness at {i}")
    slices = dict(qkv=span(c["start"], c["qkv_end"]), handoff=span(c["qkv_end"], t["rope"]),
                  rotary=span(t["rope"], t["append"]), append_poll=span(t["append"], t["attention"]),
                  reader=span(t["attention"], t["attention_end"]),
                  reader_poll=span(t["attention_end"], t["prep"]), o_prep=span(t["prep"], t["prep_end"]),
                  prep_poll=span(t["prep_end"], t["o"]), o_stream=span(t["o"], c["end"]))
    total = sum(slices.values())
    if (total != span(c["start"], c["end"]) or total != c["total"] or c["qkv"] != slices["qkv"]
            or total - slices["qkv"] != c["after_qkv"]):
        raise ValueError("layer intervals do not close")
    for obj, names in ((p, ("v", "q", "pi")), (s, ("act", "const", "phase"))):
        if any(obj[k] != span(obj[k+"_lo"], obj[k+"_hi"]) for k in names):
            raise ValueError("bad preparation bracket")
    if (p["v"]+p["q"] != p["maintenance"] or span(p["v_lo"], p["pi_hi"]) != p["total"]
            or p["total"] != p["pi"] + p["maintenance"] + p["gaps"]
            or span(p["pi_hi"], c["start"]) != p["to_case"]):
        raise ValueError("bad preload wall")
    setup = span(s["act_lo"], p["v_lo"])
    fixture_wall = span(s["act_lo"], c["end"])
    gap = setup - sum(s[k] for k in ("act", "const", "phase"))
    if fixture_wall != setup + p["total"] + p["to_case"] + total or gap < 0:
        raise ValueError("bad contiguous setup cost")
    return dict(id=i, arm=arm, seed=p["seed"], **slices, after_qkv=c["after_qkv"], total=total,
                maintenance=p["maintenance"], v_tags=p["v"], q_tags=p["q"], preload_pi=p["pi"],
                preload=p["total"], profile_gap=p["to_case"], act=s["act"], const=s["const"],
                phase=s["phase"], setup_gap=gap, setup=setup, with_maintenance=total+p["maintenance"],
                with_pre=total+p["total"], fixture_wall=fixture_wall)


def raw_jobs(c,worker_arms):
    jobs=[]
    rows=c.get("async_rows",[])
    if len(rows)!=(16 if c["arm"] in worker_arms else 0):
        raise ValueError("wrong number of raw returns")
    segments=(0,2,3,4,8,9,10,11,12,15,16,17,19,21,22,23)
    for band,w in enumerate(rows):
        keys=("start","kick","work_lo","work_hi","join","done","reduce_end")
        times={k:span(c["start"],w[k]) for k in keys}
        a,b,l,h,j,d,r=times.values()
        seg=segments[band]
        disjoint=seg in (0,12,17)
        pi=c["pi"][seg]
        if ((w["id"],w["band"],w["seg"],w["head_groups"])!=(c["id"],band,seg,8 if disjoint else 2)
                or not (jobs[-1]["reduce_end"] if jobs else 0)<a<b<=l<h<=j<d<r<=c["qkv"]
                or (b-a,h-l,d-j,r-d)!=(w["submit"],w["work"],w["wait"],w["reduce"])
                or (disjoint and not span(c["start"],pi["len"])<=a<r<=span(c["start"],pi["join"]))
                or (not disjoint and not r<=span(c["start"],pi["open"]))):
            raise ValueError("worker ownership or raw return")
        jobs.append(dict(w,**times))
    return jobs


def attribute(c,worker_arms=()):
    workers=raw_jobs(c,worker_arms)
    qkv = diagnostic(dict(c, total=c["qkv"], pi=c["pi"][:24]),
                     skip_lines=c["arm"]!="f", workers=workers)
    if workers:
        qkv["workers"]=workers
    parts = dict(open_len=0, busy_join_idle=0, clear_join_idle=0, idle_clear=0, o_work=0)
    pieces, work = [], []
    seen = set()
    for i, p in enumerate(c["pi"][24:], 24):
        b = p["band"] - 20
        row = {k: span(c["qkv_end"], p[k]) for k in ("open","len","join","idle","clear")}
        a, length, j, idle, z = row.values()
        if (p["seq"] != i or not 1 <= b <= 11 or p["bytes"] != p["wr"]+1 or p["status"] & 4
                or not (pieces[-1]["clear"] if pieces else 0) < a < length < j < idle < z < c["after_qkv"]):
            raise ValueError("output PI issue or completion mismatch")
        lines = 48 if b not in seen and (c["arm"]=="f" or b in (4,8)) else 0
        seen.add(b)
        busy = bool(p["status"] & 3)
        parts["open_len"] += length-a
        parts["busy_join_idle" if busy else "clear_join_idle"] += idle-j
        parts["idle_clear"] += z-idle
        pieces.append(dict(row, band=b, offset=p["off"], size=p["bytes"], src=p["src"], dst=p["dst"],
                           ready=p["ready"], busy=int(busy), cache_lines=lines))
    if (sum(p["cache_lines"] for p in pieces) != c["o_lines"] or seen != set(range(1,12))
            or sum(p["size"] for p in pieces) != c["o_bytes"] or sum(p["ready"] for p in pieces) != 11):
        raise ValueError("output payload, readiness or tag visits")
    for b, r in enumerate(c["o"]):
        lo, hi = (span(c["qkv_end"], r[k]) for k in ("lo","hi"))
        if (r["band"] != b or not (work[-1]["end"] if work else 0) < lo < hi <= c["after_qkv"]
                or any((p["band"] == b and p["clear"] >= lo) or
                       (p["band"] == b+4 and p["open"] <= hi) for p in pieces)):
            raise ValueError("output unavailable or overwritten")
        parts["o_work"] += hi-lo
        work.append(dict(band=b, start=lo, end=hi, work=hi-lo))
    for name, a, z in (("rotary","rope","append"), ("reader","attention","attention_end"),
                       ("o_prep","prep","prep_end")):
        parts[name] = span(c["phase"][a], c["phase"][z])
    parts["append_and_other"] = c["after_qkv"] - sum(parts.values())
    if min(parts.values()) < 0:
        raise ValueError("double charge after QKV")
    return dict(id=c["id"], qkv=qkv, o_pi=pieces, o=work, parts=parts,
                busy=sum(p["busy"] for p in pieces), after_qkv=c["after_qkv"])


PROBES={
    "layer":("V6QL","frrfrffrfr","", "Full minus reduced."),
    "concurrent":("V6QC","rccrcrrcrc","c","Serial reduced minus concurrent reduced. V work inside each worker counted once. Upload separate."),
    "wide":("V6QW","cwwcwccwcw","cw","Both concurrent. Two-output V minus four-output V."),
    "reduce":("V6QR","crrcrccrcr","cr","Both concurrent. General reduction minus positive-normal reduction."),
}


def layer(r, *, variant="layer"):
    tag,arms,worker_arms,note=PROBES[variant]
    if (not r.get("timing_usable") or r["terminal"]!=tag+",END,mode=image_c,cases=10,errors=0,restored=1"
            or r["measured_ids"]!=list(range(8)) or r["diagnostic_ids"]!=[8,9] or len(r["cases"])!=10
            or (r["plan"]["layer"], r["plan"]["live"]) != (3, 34)
            or r["preflight"] != dict(raw_words=384, raw_bad=0, guard_bad=0, ok=1)):
        raise ValueError(f"expected complete {tag} live 34 physical receipt")
    lease = r["lease"]
    if (lease["total"] != span(lease["start"], lease["scratch_end"])
            or lease["land"] + lease["scratch"] != lease["total"]
            or (lease["land_lines"], lease["scratch_lines"]) != (14872,1536)):
        raise ValueError("wrong exclusive lease")
    rows = [observation(r["cases"][i], i, arm) for i, arm in enumerate(arms)]
    lean = rows[:8]
    terms = [k for k in lean[0] if k not in ("id","arm","seed")]
    metrics = dict(lease_total=lease["total"], bytes=NBYTES+11*28416, lens=37, layer=3, live=34)
    diag = {c["arm"]: attribute(c,worker_arms) for c in r["cases"][8:]}
    extra={}
    if worker_arms:
        upload=r["ucode"]
        if (upload["bytes"]!=1376 or span(upload["lo"],upload["hi"])!=upload["total"]
                or any(c["async_rows"] for c in r["cases"][:8])):
            raise ValueError("wrong worker upload or diagnostic in lean wall")
        def shape(d):
            return [(p["band"],p["src"],p["dst"],p["size"],p["offset"],p["ready"])
                    for p in d["qkv"]["pi"]+d["o_pi"]]
        if shape(diag[arms[0]])!=shape(diag[arms[1]]):
            raise ValueError("different PI orders")
        for arm in worker_arms:
            workers=diag[arm]["qkv"]["workers"]
            stem="" if len(worker_arms)==1 else arm+"_"
            for k in ("submit","work","wait","reduce"):
                metrics[stem+"async_"+k]=sum(w[k] for w in workers)
            metrics[stem+"same_slot"]=sum(w["head_groups"]==2 for w in workers)
        metrics["upload"]=upload["total"]
        extra["ucode"]=upload
    for arm, d in diag.items():
        subset = [c for c in lean if c["arm"]==arm]
        metrics.update({arm+"_"+k:median(c[k] for c in subset) for k in terms})
        metrics.update({arm+"_diag_"+k:v for k,v in d["parts"].items()})
        metrics[arm+"_diag_o_busy"] = d["busy"]
        metrics[arm+"_diag_qkv_busy"] = d["qkv"]["busy_joins"]
    pairs = [dict(ids=[a,b],seed=lean[a]["seed"],**{k:lean[a][k]-lean[b][k] for k in terms})
             for a,b in PAIRS]
    for k in terms:
        metrics["saved_"+k] = median(p[k] for p in pairs)
    for k in ("total","with_maintenance","with_pre","fixture_wall"):
        metrics["saved_"+k+"_ms"] = metrics["saved_"+k]/PER_MS
        metrics["wins_"+k] = sum(p[k]>0 for p in pairs)
    if len(worker_arms)==1:
        metrics["saved_after_upload"]=metrics["saved_total"]-metrics["upload"]
        metrics["saved_after_upload_ms"]=metrics["saved_after_upload"]/PER_MS
    return dict(lease=lease, metrics=metrics, samples=lean, pairs=pairs, diagnostic=diag, **extra,
                diagnostic_samples=rows[8:], cases=r["cases"], scope=(
                    f"L3 live 34 only. {note} Wall starts with joined Q0/V0. "
                    "Fixture wall includes poison, cache seeds and profile changes, excluded from transfer. "
                    "append_poll includes the PI checkpoint. Diagnostics use a separate clock "
                    "with QKV relative to CASE.start, O relative to qkv_end."))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.247
