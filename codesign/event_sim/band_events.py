"""Compare observed and modeled band events in case-relative Count units.

A band owns its incoming fragments, including any transfer carried under the
previous consumer. A head_read describes the decision to carry. Absence of
that read does not rule out a previously observed release. Raw closes are
diagnostics only. Transfer timestamps retain their producer's semantics.
"""
from math import isfinite


def _interval(span, wall=None):
    if span is None:
        return
    lo, hi = span
    if not (isfinite(lo) and isfinite(hi) and lo <= hi
            and (wall is None or 0 <= lo <= hi <= wall)):
        raise ValueError(f"invalid event interval {span}")


def pi_interval(p):
    """Exclusive PI ownership from earliest issue to join, in case-relative Count."""
    return (p["launch"][0] if p.get("launch") else p["start"], p["end"])


def _duration(span):
    return span[1]-span[0] if span else 0


def validate(case):
    """Check ownership and known releases without filling unknown timestamps."""
    wall = case["wall"]
    if (case["evidence"] not in ("observed", "modeled") or not isfinite(wall)
            or wall <= 0 or not case["clock_hz"] > 0 or not case["bands"]):
        raise ValueError("invalid band trace")
    busy, reads, retired = [], set(), {}
    previous = None
    for i, band in enumerate(case["bands"]):
        if (band["band"] != i or band.get("case", case["case"]) != case["case"]
                or band.get("evidence", case["evidence"]) != case["evidence"]):
            raise ValueError("inconsistent band identity")
        slot, consume, gate = band.get("slot"), band["consume"], band.get("gate")
        for span in (consume, gate, band.get("head_read")):
            _interval(span, wall)
        _interval(band.get("raw"))
        if (previous and consume[0] < previous[1]) or (gate and gate[0] < consume[1]):
            raise ValueError("out-of-order consumer")
        read = band.get("head_read")
        if read is not None:
            if not previous or read[1] > previous[0] or (busy and read[0] < busy[-1][1]):
                raise ValueError("HEAD decision outside the post-join gap")
            reads.add(tuple(read))
        seen, required = band.get("head_seen"), band.get("head_required")
        if seen is not None and required is not None and band["carry"] != (seen >= required):
            raise ValueError("inconsistent HEAD decision")
        if not band["pi"] and band["carry"]:
            raise ValueError("carry without incoming fragment")
        for j, p in enumerate(band["pi"]):
            if p["part"] != j or p["size"] <= 0 or p["carried"] != (j == 0 and band["carry"]):
                raise ValueError("invalid fragment order or carry")
            for span in ((p["start"], p["end"]), p.get("launch"), p.get("join")):
                _interval(span, wall)
            start, end = pi_interval(p)
            if ((p.get("launch") and not start <= p["start"] <= p["launch"][1] <= end)
                    or (p.get("join") and not p["start"] <= p["join"][0] <= p["join"][1] <= end)):
                raise ValueError("bad transfer bounds")
            if busy and start < busy[-1][1]:
                raise ValueError("multiple PI owners")
            if p["carried"] and (not previous or start >= previous[1]):
                raise ValueError("no previous consumer for carried PI")
            if (end > consume[0] or start < retired.get(slot, 0)
                    or (read and start < read[1])):
                raise ValueError("unreleased PI, HEAD or slot")
            busy.append((start, end))
        if slot is not None:
            retired[slot] = consume[1]
        previous = consume
    for p in case.get("poll_spans", ()):
        reads.add((p["lo"], p["hi"]))
    for p in case.get("publications", ()):
        _interval((p["start"], p["end"]), wall)
        if any(p["start"] < end and start < p["end"] for start,end in busy):
            raise ValueError("publication during PI")
    for lo, hi in reads:
        _interval((lo, hi), wall)
        if any(lo < end and start < hi for start, end in busy):
            raise ValueError("HEAD read during PI")
    return case


def costs(case):
    """Partition elapsed wall. Consumer occupancy already includes concurrent PI."""
    totals = dict(consumer=0, gate=0, plain_pi=0, carried_exposed=0)
    previous = None
    for b in case["bands"]:
        totals["consumer"] += _duration(b["consume"])
        totals["gate"] += _duration(b.get("gate"))
        for p in b["pi"]:
            lo, hi = pi_interval(p)
            if p["carried"]:
                overlap = max(0, min(hi, previous[1])-max(lo, previous[0]))
                totals["carried_exposed"] += hi-lo-overlap
            else:
                totals["plain_pi"] += hi-lo
        previous = b["consume"]
    totals["publish"] = sum(p["end"]-p["start"] for p in case.get("publications", ()))
    totals["poll"] = sum(p["hi"]-p["lo"] for p in case.get("poll_spans", ())
                         if p.get("reason") not in ("probe", "mid") and p.get("kind") != 4)
    totals["other"] = case["wall"] - sum(totals.values())
    # These two fields are subtotals. The launch-to-join envelope may also
    # contain host work on either side of the overlapping consumer.
    totals["carry_brackets"] = sum(_duration(p.get("launch"))+_duration(p.get("join"))
                                   for b in case["bands"] for p in b["pi"] if p["carried"])
    totals["exposed_pi"] = totals["plain_pi"] + totals["carried_exposed"]
    return dict(wall=case["wall"], **totals)


def _difference(after, before):
    if after is not None and before is not None:
        return [after[0]-before[1], after[1]-before[0]]


def compare(modeled, observed):
    """Signed observed minus modeled Count. Match work, never match on time."""
    if (modeled["evidence"], observed["evidence"]) != ("modeled", "observed"):
        raise ValueError("expected modeled then observed")
    if modeled["clock_hz"] != observed["clock_hz"]:
        raise ValueError("different Count clocks")
    predicted, actual = costs(validate(modeled)), costs(validate(observed))
    rows, changed = [], []
    for m, o in zip(modeled["bands"], observed["bands"], strict=True):
        for key in ("source", "slot", "head_required"):
            if m.get(key) is not None and o.get(key) is not None and m[key] != o[key]:
                raise ValueError(f"different {key} for band {m['band']}")
        pi = []
        for a, b in zip(m["pi"], o["pi"], strict=True):
            if (a["cart"], a["size"]) != (b["cart"], b["size"]):
                raise ValueError("different fragment geometry")
            pi.append(dict(start=b["start"]-a["start"], end=b["end"]-a["end"]))
        if m["carry"] != o["carry"]:
            changed.append(m["band"])
        rows.append(dict(band=m["band"], pi=pi, carry=[m["carry"], o["carry"]],
                         consumer=_duration(o["consume"])-_duration(m["consume"]),
                         gate=_duration(o.get("gate"))-_duration(m.get("gate")),
                         finish=o["consume"][1]-m["consume"][1],
                         raw=_difference(o.get("raw"), m.get("raw")),
                         read=_difference(o.get("head_read"), m.get("head_read")),
                         poll_minus_raw=[_difference(b.get("head_read"), b.get("raw"))
                                         for b in (m, o)]))
    return dict(modeled=modeled["case"], observed=observed["case"], bands=rows,
                changed=changed, delta={k:actual[k]-v for k,v in predicted.items()})
