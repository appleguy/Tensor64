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
