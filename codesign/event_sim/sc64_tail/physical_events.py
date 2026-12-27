"""Translate accepted decoded chain cases into observed per-band events."""


from itertools import accumulate

from .analyze_guest import fence


def physical(case):
    evidence = "observed"
    """Return guest Count intervals; absent observations remain None.

    Transfer stamps bound guest operations, not PI pin activity. Consumer spans
    include concurrent PI effects and are not standalone compute prices.
    """
    transfers = case["transfers"]
    addresses = case["buffers"]["addresses"]
    carried = set(case["launch_ids"])
    bands = []
    for band, span in enumerate(case["consumer_spans"]):
        pi = []
        for t in transfers:
            if t["index"] != band:
                continue
            pi.append({"part": t["part"], "cart": t["offset"], "size": t["bytes"],
                       "start": t["start"], "end": t["end"],
                       "launch": [t["launch_lo"], t["launch_hi"]] if "launch_lo" in t else None,
                       "join": [t["join_lo"], t["end"]] if "join_lo" in t else None,
                       "carried": band in carried and t["part"] == 0})
        ram = span.get("ram")
        previous = [t["end"] for t in transfers if t["index"] == band - 1]
        polls = [p for p in case["poll_spans"] if previous and max(previous) <= p["lo"] <= span["start"]] if band % 28 else []
        poll = polls[0] if polls else None
        if poll and (poll.get("reason") not in ("pi", "join") or poll["hi"] > case["consumer_spans"][band - 1]["start"]):
            poll = None
        required = fence(band, list(accumulate(512 * n for n in case["sectors_per_descriptor"]))) if poll else None
        jobs = case.get("trace", {}).get("jobs", [])
        raw = jobs[required - 1].get("endpoint_count") if required and required <= len(jobs) else None
        gate = next((g for g in case.get("gate_spans", []) if g["after"] == band), None)
        bands.append({"case": case["case"], "evidence": evidence, "band": band,
                      "source": span.get("source"), "ram": ram, "slot": addresses.index(ram) if ram in addresses else None,
                      "head_required": required, "head_seen": poll["head"] if poll else None, "head_read": [poll["lo"], poll["hi"]] if poll else None, "raw": raw,
                      "gate": [gate["start"], gate["end"]] if gate else None,
                      "pi": pi, "consume": [span["start"], span["end"]], "carry": band in carried})
    return {"case": case["case"], "evidence": evidence, "origin_count": case["origin_count"],
            "clock_hz": 46875000, "wall": case["total_count"], "bands": bands, "poll_spans": case["poll_spans"],
            "publications": case["publications"], "trace": case.get("trace")}
