"""Measure the three-cut vocabulary window, including the final PI clear.

A join clock is exposed waiting and polling. A busy sample is only a lower
bound on the wire endpoint. No overlap or compute time is counted twice.
"""
from statistics import median


def breakdown(row):
    fields = {k: sum(p[k] for p in row["pi"]) for k in ("issue", "turn", "work", "gaps", "join")}
    fields["clear"] = row["clear"]
    if min(fields.values()) < 0 or sum(fields.values()) != row["wall"]:
        raise ValueError("window does not close")
    work = {}
    for kind in "wf":
        for i, sub in enumerate(row[kind]):
            work[kind+str(i)] = sub["total"]
    if set(work) != {"w0", "w1", "f0", "f1"} or sum(work.values()) != fields["work"]:
        raise ValueError("omitted or repeated CPU or W8 bracket")
    return dict(wall=row["wall"], **fields, **work,
                busy=sum(int(p["saw_busy"]) for p in row["pi"]))


def window(r, pin):
    cases = r["cases"]
    if (not r["timing_usable"] or r["terminal"] != "HVW,END,mode=image_c,cases=12,errors=0,restored=1"
            or "".join(c["arm"] for c in cases) != "odggdoodggdo"
            or any(c["id"] != i or c["warmup"] != (i < 3) or c["check"]["winner"] != 146
                   or not c["check"]["ok"] for i, c in enumerate(cases))):
        raise ValueError("wrong measured HVW plan or checks")
    samples = [breakdown(row) for row in cases]
    groups = [{cases[j]["arm"]: j for j in range(i, i+3)} for i in range(3, 12, 3)]
    clocks = {}
    metrics = dict(hz=46875000, pairs=len(groups), bytes_per_case=132096)
    for arm in "odg":
        steady = [samples[g[arm]] for g in groups]
        clocks[arm] = {k: median(v[k] for v in steady) for k in steady[0]}
        metrics.update({arm+"_"+k: v for k, v in clocks[arm].items()})
        for p in range(3):
            wires = [cases[g[arm]]["pi"][p] for g in groups]
            metrics[f"{arm}_pi{p}_busy"] = sum(int(w["saw_busy"]) for w in wires)
            metrics[f"{arm}_pi{p}_join"] = median(w["join"] for w in wires)
    pairs = {}
    for a, b in ("od", "dg", "og"):
        key = a+"_minus_"+b
        pairs[key] = [dict(ids=[g[a], g[b]], **{
            k: samples[g[a]][k]-samples[g[b]][k] for k in samples[0]}) for g in groups]
        for k in samples[0]:
            metrics[key+"_"+k] = median(x[k] for x in pairs[key])
        metrics[key+"_wins"] = sum(x["wall"] > 0 for x in pairs[key])
        metrics[key+"_ms"] = metrics[key+"_wall"]/46875
    return dict(zhash=pin, cuts=r["cuts"], cases=cases, clocks=clocks, pairs=pairs,
                samples=samples, metrics=metrics, warmup_ids=[0, 1, 2],
                scope="b39 two complete score bands after the first preload. Positive A minus B favors B. "
                      "Independent medians need not close. Use paired walls for local effects.")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.236


def pump_cost(c):
    """Partition CPU-visible work. Busy samples and PI issues are nested observations."""
    bands, tail = c["bands"], c["tail"]
    fields = ("ready", "enqueue", "flush_ticks", "wait_ticks", "invalidate", "fold")
    terms = dict.fromkeys(fields, 0)
    at = lambda t: (t-c["wall0"]) & 0xffffffff
    if len(bands) != 9 or c["wall"] != at(c["wall1"]) or not 0 < c["wall"] < 2**31:
        raise ValueError("wrong nine-band wall")
    for j, b in enumerate(bands):
        if b["band"] != j:
            raise ValueError("wrong band")
        for k, (lo, hi) in zip(fields, (("ready0","ready1"),("submit","queued"),("queued","flush"),
                                       ("wait","done"),("done","inv"),("f0","f1"))):
            if not 0 < b[k] == at(b[hi])-at(b[lo]):
                raise ValueError("inconsistent CPU segment")
            terms[k] += b[k]
        if j < 8 and c["arm"] == "p":
            following = bands[j+1]
            if not at(following["flush"]) < at(b["f0"]) < at(b["f1"]) < at(following["wait"]):
                raise ValueError("fold not inside next band")
        elif not at(b["inv"]) < at(b["f0"]) < at(b["f1"]) < at(tail["ready0"]):
            raise ValueError("invalid serial or terminal fold")
    terms["tail"] = at(tail["ready1"])-at(tail["ready0"])
    terms["clear"] = c["wall"]-at(tail["ready1"])
    terms["other"] = c["wall"] - sum(terms.values())
    if (terms["tail"] != tail["ready"] or terms["clear"] != c["clear"] or min(terms.values())<0
            or len(c["pi"])!=14):
        raise ValueError("incorrect drain or PI count")
    return dict(wall=c["wall"], **terms, last_fold=bands[-1]["fold"],
                busy=sum(int(p["saw_busy"]) for p in c["pi"]),
                pi_issue=sum(p["issue"] for p in c["pi"]))


def pipeline(r, pin):
    """Three mirrored warm pairs, including the last fold and tenth ready band."""
    cases, hand = r["cases"], r["audit_restore"]
    if (not r.get("timing_usable") or r["terminal"] != "HVP,END,mode=image_c,cases=8,errors=0,restored=1"
            or r["boot"]["build"] != "hvp28r2" or r["boot"]["schema"]!=2
            or r["measured_ids"]!=list(range(2,8)) or r["warmup_ids"]!=[0,1]
            or "".join(c["arm"] for c in cases)!="sppsspps"
            or any(c["id"]!=i or c["warmup"]!=(i<2) or c["check"]["winner"]!=1138
                   or not c["check"]["ok"] for i,c in enumerate(cases))
            or (hand["mode"], hand["armed"], hand["ok"]) != ("boot",0,1)
            or hand["tuple"]!=r["image"]["boot"] or hand["pi_irq_before"]!=hand["pi_irq_after"]
            or (hand["pi_before"] | hand["pi_after"]) & 15
            or (hand["fast"]>>16,hand["trace"]>>16)!=(0x5b00,0x0800)
            or r["audit"] != dict(bands=9,dots=18432,scores=1152,raw_bad=0,score_bad=0,band_bad=0,
                                  act_bad=0,guard_bad=0,winner=1138,ok=1)
            or len(r["cuts"])!=14 or sum(c["bytes"] for c in r["cuts"])!=9*66048):
        raise ValueError("wrong corrected HVP audit, plan or clocks")
    samples = [pump_cost(row) for row in cases]
    metrics = dict(hz=46875000, pairs=3, bands=9, pieces=14, bytes=9*66048)
    clocks = {}
    for arm in "sp":
        steady = [samples[c["id"]] for c in cases if c["arm"]==arm and not c["warmup"]]
        clocks[arm] = {k:median(x[k] for x in steady) for k in steady[0]}
        metrics.update({arm+"_"+k:v for k,v in clocks[arm].items()})
    pairs = [dict(ids=[a,b], **{k:samples[a][k]-samples[b][k] for k in samples[0]})
             for a,b in ((3,2),(4,5),(7,6))]
    for k in samples[0]:
        metrics["saved_"+k]=median(p[k] for p in pairs)
    metrics.update(wins=sum(p["wall"]>0 for p in pairs),
                   saved_ms=metrics["saved_wall"]/46875, saved_fraction=median(
                       p["wall"]/samples[p["ids"][0]]["wall"] for p in pairs))
    return dict(zhash=pin, cases=cases, cuts=r["cuts"], audit=r["audit"],
                audit_restore=hand, clocks=clocks, pairs=pairs, samples=samples, metrics=metrics,
                warmup_ids=r["warmup_ids"], scope=(
                    "Nine score bands, band 0 preloaded, band 9 terminal ready. Serial minus pipeline. "
                    "Final fold belongs to fold. PI issue and busy observations are nested. "
                    "Join polling overlaps device work and does not identify physical idle."))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.242
