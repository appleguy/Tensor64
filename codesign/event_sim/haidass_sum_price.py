"""Nine complete HVS W8 bands, with the next band ready and PI cleared."""
from statistics import median

from .haidass_vocab_price import pump_cost

PIN = "a707b0efe92cbf5b75d52cd0e6c82eeeb0810a375c6ebf9fca3ddbb571de1b9b"
ORDER = "prtptrtrprpt"
ARMS = "prt"
COMPARISONS = ("pr", "rt", "pt")
HZ = 46875000
STEP = 66048
MASK = (1 << 32) - 1


def require(ok, why):
    if not ok:
        raise ValueError(why)


def provenance(r, pin):
    require(pin == PIN and r.get("timing_usable") and r["mode"] == "image_c" and
            r["terminal"] == "HVS,END,mode=image_c,cases=12,errors=0,restored=1"
            and r["boot"]["build"] == "hvs28r1" and r["boot"]["schema"] == 1
            and r["plan"]["arms"] == ORDER and r["warmup_ids"] == [0, 1, 2]
            and r["measured_ids"] == list(range(3, 12)) and len(r["cases"]) == 12,
            "expected accepted HVS receipt")
    require(r["edge"] == dict(raw=2048, sums=128, scores=128, tie=0, raw_bad=0,
                              sum_bad=0, score_bad=0, guard_bad=0, ok=1), "edge audit")
    for a in ARMS:
        hand = r["audit_restore"][a]
        require((hand["arm"], hand["mode"], hand["armed"], hand["ok"]) == (a, "boot", 0, 1)
                and hand["tuple"] == r["image"]["boot"]
                and hand["pi_irq_before"] == hand["pi_irq_after"]
                and not (hand["pi_before"] | hand["pi_after"]) & 15
                and (hand["fast"] >> 16, hand["trace"] >> 16) == (0x5b00, 0x0800), "handback")
        require(r["audit"][a] == dict(arm=a, bands=9, dots=0 if a=="t" else 18432,
                sums=1152 if a=="t" else 0, scores=1152, raw_bad=0, score_bad=0, band_bad=0,
                act_bad=0, guard_bad=0, winner=1138, ok=1), "score audit")
    for i, c in enumerate(r["cases"]):
        check = c["check"]
        require((c["arm"], c["id"], c["warmup"]) == (ORDER[i], i, int(i<3)) and
                (check["dots"], check["sums"]) == ((0,256) if ORDER[i]=="t" else (4096,0))
                and check["winner"] == 1138 and check["ok"] and check["scores"] == 256,
                "case order or result")
    cuts = r["cuts"]
    require(len(cuts) == 14 and sum(t["bytes"] for t in cuts) == 9*STEP, "payload")
    start = 561760 + STEP
    for i, cut in enumerate(cuts):
        require(cut["piece"] == i and cut["cart"] == start
                and cut["band"] == (start-561760)//STEP
                and cut["bytes"] == min(131072-start%131072, STEP-(start-561760)%STEP),
                "wrong PI cut")
        start += cut["bytes"]


def ownership(case, cuts):
    """Bind each input to the previous command, next ready gate and live scale lease."""
    # All three arms use exactly the previous-band schedule of HVP's p case.
    result = pump_cost(dict(case, arm="p"))
    bands, tail = case["bands"], case["tail"]
    at = lambda t: (t - case["wall0"]) & MASK
    last_seen = 0
    rows = []
    prior = [(7284912, 0)]
    for i, b in enumerate(bands):
        target = i + 1
        nxt = bands[target] if target < 9 else tail
        start, end = at(nxt["ready0"]), at(nxt["ready1"])
        require(at(b["ready1"]) < at(b["submit"]) < at(b["inv"]) <= start < end,
                "consumer out of order")
        ops = [x for x in case["pi"] if x["band"] == target]
        require(len(ops) == 1+(i%2 == 0), "wire count")
        addr = cuts[ops[0]["piece"]]["dest"]
        release = max([j+1 for old,j in prior if abs(old-addr) < STEP] or [0])
        prior.append((addr,target))
        lo_total = hi_total = rearm = offset = 0
        lo_busy = hi_busy = 0
        for part,op in enumerate(ops):
            packet = cuts[op["piece"]]
            require(packet["dest"] == addr+offset and packet["band"] == target, "wire layout")
            offset += packet["bytes"]
            first, issued, idle = (at(op[k]) for k in ("begin","len1","idle"))
            busy = at(op["busy_lo"]) if op["saw_busy"] else issued
            require(last_seen <= first < issued <= busy <= idle <= end, "wire clock")
            if not part:
                require(at(b["ready1"]) <= first < issued <= at(b["submit"]) and
                        (not release or at(bands[release-1]["f1"]) <= first), "scale ownership")
            else:
                rearm = issued - last_seen
            last_seen = idle
            lo_total += busy-issued
            hi_total += idle-issued
            lo_busy += max(0,busy-max(issued,start))
            hi_busy += max(0,idle-max(issued,start))
        require(offset == STEP and lo_busy <= hi_busy <= end-start, "wrong input")
        rows.append(dict(target=target,release=release,dest=addr,pieces=len(ops),
                    gate=end-start,late=max(0,last_seen-start),slack=max(0,start-last_seen),
                    lower_ready=lo_busy,upper_ready=hi_busy,rearm=rearm,
                    lower_wire=lo_total,upper_wire=hi_total,
                    command=at(b["inv"])-at(b["submit"])))
    for k in ("late","slack","rearm","lower_ready","upper_ready","lower_wire","upper_wire","command"):
        result[k] = sum(t[k] for t in rows)
    result["late_gates"] = sum(t["late"]>0 for t in rows)
    result["nested"] = result["fold"]-result["last_fold"]
    result["outside"] = result["wall"]-result["command"]-result["last_fold"]-result["late"]
    require(result["outside"]>=0 and result["lower_ready"] <= result["late"] <=
            result["ready"] + result["tail"], "CPU ownership")
    return result, rows


def summed(r, pin):
    provenance(r, pin)
    samples, spans = zip(*(ownership(c,r["cuts"]) for c in r["cases"]))
    ids = [{ORDER[j]:j for j in range(first,first+3)} for first in (3,6,9)]
    metrics = dict(hz=HZ, cases=12, triplets=3, bands=9, pieces=14, bytes=9*STEP)
    clocks, pairs = {}, {}
    for a in ARMS:
        clocks[a] = {k:median(samples[g[a]][k] for g in ids) for k in samples[0]}
        metrics.update({a+"_"+k:v for k,v in clocks[a].items()})
    for a,b in COMPARISONS:
        key = a+"_minus_"+b
        rows = [dict(ids=[g[a],g[b]], **{k:samples[g[a]][k]-samples[g[b]][k]
                                       for k in samples[0]}) for g in ids]
        pairs[key] = rows
        for k in samples[0]:
            metrics[key+"_"+k] = median(t[k] for t in rows)
        metrics[key+"_wins"] = sum(t["wall"]>0 for t in rows)
        metrics[key+"_ms"] = metrics[key+"_wall"]/46875
        metrics[key+"_fraction"] = median(t["wall"]/samples[t["ids"][0]]["wall"] for t in rows)
    return dict(zhash=pin, terminal=r["terminal"], plan=r["plan"], boot=r["boot"],
                image=r["image"], measured_ids=r["measured_ids"],
                cases=r["cases"], profiles=r["profiles"], cuts=r["cuts"],
                audit=r["audit"], audit_restore=r["audit_restore"], edge=r["edge"],
                clocks=clocks, pairs=pairs, samples=samples, ownership=spans, metrics=metrics,
                warmup_ids=r["warmup_ids"], groups=ids,
                scope="HVS Image C measured 9 bands with band 0 prepaid, tenth ready and final clear. "
                "All arms fold the previous band under the current command. Use command + last_fold "
                "+ late + outside or the pump partition, never both. Busy/idle only bound PI settling. "
                "Triplets exclude first uses. A minus B positive favors B.")


# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.268
