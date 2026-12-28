"""Price the ordered projection from prejoined Q0/V0 to the O0 fence.

Use only lean cases for elapsed. Each diagnostic PI duration spans the
caller's open through its post-join clear. The interior LEN-to-join
interval can contain useful work. It cannot identify physical wire end.
"""
from statistics import median

MASK = 2**32 - 1
PER_MS = 46875
NBYTES = 16 * 28416 + 3 * 52224
PAIRS = ((0, 1), (3, 2), (5, 4), (6, 7))
TERMS = ("open_len", "busy_join_idle", "clear_join_idle", "idle_clear",
         "qk_work", "v_work", "other")


def _check(c, i, arm, diag):
    if (c["id"] != i or c["arm"] != arm or c["diag"] != int(diag)
            or (c["qk_mask"], c["v_mask"], c["o_ready"]) != (65535, 15, 1)
            or c["lens"] != 24 or c["bytes"] != NBYTES
            or any(c[k] not in range(1 + (arm == "l")) for k in ("v1_hit", "v3_hit"))
            or not 0 < c["total"] == ((c["end"] - c["start"]) & MASK) < 2**31
            or c["check"] != dict(id=i, raw_bad=0, qk_bad=0, v_bad=0, bytes_bad=0,
                                  guard_bad=0, dmem_bad=0, ok=1)
            or [len(c[k]) for k in ("pi", "qk", "v")] != ([24, 16, 4] if diag else [0]*3)):
        raise ValueError(f"inconsistent projection {i}")


def diagnostic(case, *, skip_lines=False, workers=()):
    def tick(value):
        return (value - case["start"]) & MASK

    parts = dict.fromkeys(TERMS, 0)
    transfers, qks, values = [], [], []
    seen = set()
    last = 0
    for seq, raw in enumerate(case["pi"]):
        a, b, c, d, e = (tick(raw[k]) for k in ("open", "len", "join", "idle", "clear"))
        band = raw["band"]
        if (not last <= a < b < c < d < e <= case["total"] or raw["seq"] != seq
                or raw["wr"] + 1 != raw["bytes"] or raw["status"] & 4):
            raise ValueError("impossible PI diagnostic")
        last = e
        busy = bool(raw["status"] & 3)
        parts["open_len"] += b-a
        parts["busy_join_idle" if busy else "clear_join_idle"] += d-c
        parts["idle_clear"] += e-d
        lines = 0 if skip_lines or band in seen else (3264 if 16 <= band < 20 else 48)
        seen.add(band)
        transfers.append(dict(seq=seq, band=band, offset=raw["off"], size=raw["bytes"],
                              src=raw["src"], dst=raw["dst"], ready=raw["ready"],
                              open=a, length_at=b, join=c, idle=d, clear=e,
                              busy=int(busy), cache_lines=lines))
    if (sum(p["size"] for p in transfers) != NBYTES or seen != set(range(1, 21)) - {16}
            or sum(p["ready"] for p in transfers) != 19):
        raise ValueError("wrong projection payload or incomplete band")
    for i, raw in enumerate(case["qk"] + case["v"]):
        start, end = tick(raw["lo"]), tick(raw["hi"])
        work = end-start if i < 16 else raw["work"]
        if not (raw["band"] == i and start < end <= case["total"] and 0 < work <= end-start):
            raise ValueError("invalid projection consumer")
        (qks if i < 16 else values).append(dict(band=i, start=start, end=end, work=work))
        parts["qk_work" if i < 16 else "v_work"] += work
    # The same CPU V interval was also inside the autonomous Q/K
    # reservation. Its measured duration belongs only to V in the wall.
    for worker in workers:
        q=qks[worker["band"]]
        value=values[worker["seg"]//6]
        a,b=worker["work_lo"],worker["work_hi"]
        if (not q["start"]==worker["start"]<a<b<worker["reduce_end"]==q["end"]
                or not value["start"]<=a<b<=value["end"]):
            raise ValueError("worker outside its Q/K and V windows")
        q["exclusive"]=q["work"]-(b-a)
        parts["qk_work"]-=b-a
    if workers and any(sum(w["work"] for w in workers if w["seg"]//6==i)>v["work"]
                       for i,v in enumerate(values)):
        raise ValueError("overlapped more than the V work")
    parts["other"] = case["total"] - sum(parts.values())
    if parts["other"] < 0:
        raise ValueError("overlapping diagnostic attribution")
    return dict(id=case["id"], total=case["total"], pi=transfers, qk=qks, v=values,
                parts=parts, busy_joins=sum(p["busy"] for p in transfers),
                lines=sum(p["cache_lines"] for p in transfers))


def _compare(cases, pairs, name, metrics):
    row = []
    for left, right in pairs:
        a, b = cases[left], cases[right]
        row.append(dict(ids=[left, right], saved=a["total"] - b["total"]))
    values = [p["saved"] for p in row]
    for key, value in dict(saved=median(values), saved_ms=median(values)/PER_MS,
                           wins=sum(x > 0 for x in values), losses=sum(x < 0 for x in values),
                           saved_min=min(values), saved_max=max(values),
                           saved_after_first=median(values[1:])).items():
        metrics[name + "_" + key] = value
    return row


def panel(r, *, scheduled=False):
    cases = r["cases"]
    if scheduled:
        prefix = "V6QTS"
        arms, impls = "llllllllttttttttlltt", "bssbsbbsbssbsbbsbsbs"
        contrasts = {"lb_ls": PAIRS, "tb_ts": tuple((a+8, b+8) for a, b in PAIRS)}
        # Physical order is all l followed by all t. Across these two
        # groups report differences of medians, not adjacent pairs.
        across = ("lb_tb", "ls_ts", "lb_ts")
    else:
        prefix = "V6QT"
        arms, impls = "lttltlltlt", [""]*10
        contrasts = {"l_t": PAIRS}
        across = ()
    n = len(arms)
    cut = n*4//5
    if (r["terminal"] != f"{prefix},END,mode=image_c,cases={n},errors=0,restored=1"
            or not r.get("timing_usable") or len(cases) != n
            or r["diagnostic_ids"] != list(range(cut, n)) or r["measured_ids"] != list(range(cut))):
        raise ValueError(f"expected full physical {prefix} capture")
    profiles = {}
    for i, (arm, impl) in enumerate(zip(arms, impls, strict=True)):
        _check(cases[i], i, arm, i >= cut)
        if cases[i].get("impl", "") != impl:
            raise ValueError("unexpected projection implementation")
        profiles.setdefault(arm+impl, []).append(i)
    metrics = dict(bytes=NBYTES, lens=24)
    pairs = {name: _compare(cases, p, name, metrics) for name, p in contrasts.items()}
    diag = {}
    for arm, indices in profiles.items():
        rows = [cases[i] for i in indices[:-1]]
        diag[arm] = d = diagnostic(cases[indices[-1]])
        lean = median(c["total"] for c in rows)
        terms = dict(total=lean, ms=lean/PER_MS, diag_total=d["total"],
                     diag_minus_lean=d["total"]-lean, diag_busy=d["busy_joins"],
                     cache_lines=d["lines"], v1_hits=sum(c["v1_hit"] for c in rows),
                     v3_hits=sum(c["v3_hit"] for c in rows))
        metrics.update({arm+"_"+k: v for k, v in terms.items()})
        metrics.update({arm+"_diag_"+k: v for k, v in d["parts"].items()})
    for name in across:
        a, b = name.split("_")
        diff = metrics[a+"_total"] - metrics[b+"_total"]
        metrics[name+"_medians_saved"] = diff
        metrics[name+"_medians_saved_ms"] = diff/PER_MS
    for a, b in (name.split("_") for name in (*pairs, *across)):
        x, y = diag[a], diag[b]
        for k in TERMS:
            metrics[f"{a}_{b}_diag_{k}"] = x["parts"][k] - y["parts"][k]
        metrics[f"{a}_{b}_diag_total"] = x["total"] - y["total"]
    lean = [{k: c[k] for k in ("id", "arm", "impl", "total", "v1_hit", "v3_hit") if k in c}
            for c in cases if not c["diag"]]
    return dict(metrics=metrics, pairs=pairs, lean=lean, diag=diag,
                scope="Q0 and V0 joined to Q,K,V outputs stored and O0 joined. Synthetic layer 3. "
                      "Diagnostics are separate observations. Busy join to idle bounds the wait.")


def owned_panel(r):
    """One exclusive claim. PRE pays V and Q once even when PI is preissued."""
    cases = r["cases"]
    if (r["terminal"] != "V6QO,END,mode=image_c,cases=10,errors=0,restored=1"
            or len(cases) != 10 or not r.get("timing_usable")
            or r["diagnostic_ids"] != [8,9] or r["measured_ids"] != list(range(8))
            or r["preflight"] != dict(raw_words=384, raw_bad=0, guard_bad=0, ok=1)):
        raise ValueError("need complete physical V6QO and raw preflight")
    lease = r["lease"]
    if ((lease["land_lines"],lease["scratch_lines"]) != (14872,1536)
            or lease["land"] + lease["scratch"] != lease["total"]
            or lease["total"] != ((lease["scratch_end"] - lease["start"]) & MASK)):
        raise ValueError("missing exclusive claim")
    metrics = {"lease_"+k:lease[k] for k in ("land", "scratch", "total")}
    metrics.update(bytes=NBYTES,lens=24)
    lean, diag = [], {}
    for i, arm in enumerate("frrfrffrfr"):
        c = cases[i]
        check = dict(c["check"])
        pre = c["pre"]
        if (c["arm"] != arm or c["out_ready"] != 1 or check.pop("o_meta_bad") != 0
                or pre["id"] != i or pre["seed"] != int(i >= 4)
                or (pre["v_lines"], pre["q_lines"], c["weight_lines"])
                   != ((3264,48,10560) if arm=="f" else (512,48,0))
                or pre["maintenance"] != pre["v"] + pre["q"]
                or pre["total"] != pre["maintenance"] + pre["gaps"] + pre["pi"]
                or any(pre[k] != ((pre[k+"_hi"]-pre[k+"_lo"]) & MASK) for k in ("v","q","pi"))):
            raise ValueError(f"inconsistent ownership or cache charge {i}")
        _check(dict(c,arm="t",v1_hit=0,v3_hit=0,check=check), i, "t", i>=8)
        if i >= 8:
            diag[arm] = diagnostic(c,skip_lines=arm=="r")
        else:
            lean.append(dict(id=i,arm=arm,seed=pre["seed"],total=c["total"],
                             maintenance=pre["maintenance"],v=pre["v"],q=pre["q"],
                             pi=pre["pi"],gaps=pre["gaps"],
                             with_maintenance=c["total"]+pre["maintenance"],
                             with_pre=c["total"]+pre["total"]))
    terms = ("total","v","q","pi","gaps","maintenance","with_maintenance","with_pre")
    for arm in "fr":
        subset = [x for x in lean if x["arm"] == arm]
        for k in terms:
            metrics[arm+"_"+k] = median(x[k] for x in subset)
        d = diag[arm]
        metrics[arm+"_diag_total"] = d["total"]
        metrics[arm+"_diag_busy"] = d["busy_joins"]
        metrics[arm+"_lines"] = d["lines"]
        metrics.update({arm+"_diag_"+k:v for k,v in d["parts"].items()})
    pairs = [dict(ids=[a,b],seed=lean[a]["seed"],**{k:lean[a][k]-lean[b][k] for k in terms})
             for a,b in PAIRS]
    for k in terms:
        metrics["saved_"+k] = median(x[k] for x in pairs)
    for k in ("total","with_maintenance","with_pre"):
        metrics["saved_"+k+"_ms"] = metrics["saved_"+k]/PER_MS
        metrics["wins_"+k] = sum(x[k]>0 for x in pairs)
        for seed in (0,1):
            metrics[f"seed{seed}_saved_{k}"] = median(x[k] for x in pairs if x["seed"]==seed)
    return dict(metrics=metrics,lease=lease,lean=lean,diag=diag,pairs=pairs,
                scope="Scheduled grouped, same output handoff and 24 reads. PRE and one-time clean claim "
                      "are outside CASE. When Q0/V0 PI are priced already, add only PRE maintenance.")


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.227
