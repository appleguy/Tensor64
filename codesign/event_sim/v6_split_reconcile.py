"""Close the b01 L11 row-32 event replay against its fixed-cadence projection."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from .v6_event_cost import fit, observations


def width(span):
    return span[1]-span[0]


def host_prices(ledger):
    """Count direct examples separately from the destination-only fallback."""
    if ledger["mode"] != "image_c" or not ledger["timing_usable"]:
        raise ValueError("expected the measured range clock donor")
    cases = [observations(c) for c in ledger["cases"]]
    clock = fit(cases, continuous=True)
    counts = Counter((a[0], b[0]) for c in cases for a, b in zip(c["rows"], c["rows"][1:]))
    edges = (("read_join", "sync"), ("sync", "read_pi"), ("read_join", "read_pi"),
             ("read_consume", "idle"), ("idle", "idle"), ("read_consume", "sync"), ("idle", "sync"))
    return {a+"->"+b: dict(count=clock.gap(a, b), examples=counts[a, b]) for a, b in edges}


def extract(trace):
    """Keep the L11 rank-3 spans and the CPU waits leading into B110."""
    def many(label, start=0):
        return [[int(a), int(b)] for a, b, _, name in trace["spans"]
                if a >= start and name.startswith("L11 "+label)]

    def one(label, start=0):
        span, = many(label, start)
        return span

    consumer = many("rank 3 · dn6 · band 106 ·")
    start = consumer[0][0]
    b108 = one("Issue B108 ·")
    b109 = one("rank 3 · dn6 · band 109 ·")
    early = [r for r in many("Observed HEAD 417", start) if r[0] < b108[0]]
    late = many("Observed HEAD 417", b109[1])+many("Observed HEAD 418", b109[1])
    waits = [w for w in trace["waits"] if w["task"] == "L11 band 110 needs HEAD 418"]
    retry = {w["blocked_by"]: int(w["end"]-w["start"]) for w in waits}
    low = one("B107 · 12544 B")
    b110 = one("B110 · 26880 B")
    ack = one("PI join · ACK 777216 B", start)
    low_acks = many("PI join · ACK 669696 B", start)
    if not low_acks:
        # The synchronous PI span already includes retirement.
        w, = [w for w in trace["waits"] if w["start"] == low[0] and w.get("ack") == 669696]
        if w["release"] != low[1]:
            raise ValueError("wrong synchronous low ACK")
    return dict(consumer=consumer, high=one("B107 · 14336 B"), low=low,
                probe=many("B106 row 32 · PI clear"), high_ack=one("PI join · ACK 642816 B", start),
                low_ack=low_acks, low_issue=many("Issue B107 · 12544 B"), reads417=early,
                issue108=b108, consumer109=b109, reads110=late,
                sd418=one("HEAD 418 ·"), retry=retry, b110=b110, ack777216=ack,
                readout=int(trace["readout_start"]), ticks=int(trace["ticks"]))


def reconcile(base, row, fixed, host):
    local = fixed["local_clocks"]["nominal"]
    prior = fixed["variants"]["nominal"]
    whole, = base["consumer"]
    first, last = row["consumer"]
    probe, = row["probe"]
    low_ack, = row["low_ack"]
    issue, = row["low_issue"]
    old_join, old_pi = base["reads417"]
    new_join, new_pi = row["reads417"]
    direct, = base["reads110"]
    miss, hit = row["reads110"]
    if (not local["hit"] or base["high"] != row["high"] or base["high"] != fixed["high_wire"]
            or whole != fixed["consumer"] or base["low"] != fixed["low_sync"]
            or base["low_ack"] or base["probe"] or base["low_issue"] or first[0] != whole[0]
            or base["high_ack"][0] != whole[1] or issue != [row["high_ack"][1], last[0]]
            or width(first)+width(last) != width(whole) or width(row["low"]) != width(base["low"])
            or width(row["high_ack"]) != width(base["high_ack"])
            or not (row["high"][1] <= first[1] == probe[0] == local["sample"]
                    and probe[1] == row["high_ack"][0] and row["high_ack"][1] == local["high_join"]
                    and row["low"] == [local["low_len"], local["low_wire_end"]]
                    and last[1] == local["consumer_end"]
                    and low_ack == [max(last[1], row["low"][1]), local["low_join"]])):
        raise ValueError("different PI donor, split consumer or join charges")

    # Local clock already charges high join, both consumer portions and low
    # release. The baseline alone enters a fresh synchronous call after HEAD.
    sync_gap = base["low"][0]-old_join[1]
    gap_delta = (old_pi[0]-base["low"][1]) - (new_pi[0]-new_join[1])
    seam = (whole[1]+width(base["high_ack"])+width(base["low"]))-low_ack[1]
    advance = seam+sync_gap+gap_delta
    if (seam != local["saved"] or [width(old_join), width(old_pi)] != [width(new_join), width(new_pi)]
            or old_join[0]-base["high_ack"][1] != new_join[0]-low_ack[1]
            or any(base[k][0]-row[k][0] != advance for k in ("issue108", "consumer109"))
            or direct[0]-miss[0] != advance):
        raise ValueError("unexplained advance before B110")

    # The three waits partition the first retry gap. They are never added
    # to the gap again. The first attempt samples read_consume, then idle.
    mids = [(a+b)//2 for a, b in (miss, hit)]
    threshold = prior["visible_sample_threshold"]
    idle_gap = hit[0]-miss[1]
    if (base["sd418"] != row["sd418"] or row["sd418"][1] != prior["raw_end"]
            or width(miss) != width(direct) or base["retry"]
            or not mids[0] < threshold <= mids[1] or direct != fixed["nominal_read"]
            or row["retry"] != dict(sd=prior["raw_end"]-miss[1], controller=threshold-prior["raw_end"],
                                    cpu=hit[0]-threshold)
            or sum(row["retry"].values()) != idle_gap or prior["retry_count"] != 1):
        raise ValueError("different SD completion, visibility or HEAD retry")
    gaps = {"read_join->sync": sync_gap, "sync->read_pi": old_pi[0]-base["low"][1],
            "read_join->read_pi": new_pi[0]-new_join[1], "read_consume->idle": idle_gap,
            "idle->idle": prior["retry_debit"]-width(hit), "read_consume->sync": base["b110"][0]-direct[1],
            "idle->sync": row["b110"][0]-hit[1]}
    if any(gap != host[k]["count"] for k, gap in gaps.items()):
        raise ValueError("trace does not match the measured host clock")
    retry = hit[1]-miss[1]
    entry = gaps["read_consume->sync"]-gaps["idle->sync"]
    net = advance-retry+entry
    extra = sync_gap+gap_delta+(prior["retry_debit"]-retry)+entry
    if (prior["net_saved"]+extra != net or base["b110"][1] != fixed["original_b110_join"]
            or base["ack777216"][1] != fixed["original_final_ack"]
            or base["b110"][1]-prior["b110_join"] != prior["net_saved"]
            or base["ack777216"][1]-prior["final_ack_time"] != prior["net_saved"]
            or width(base["b110"]) != width(row["b110"])
            or any(base[k][1]-row[k][1] != net for k in ("b110", "ack777216"))
            or any(base[k]-row[k] != net for k in ("readout", "ticks"))):
        raise ValueError("residual at B110, last ACK or decode end")
    return dict(local_advance=seam, removed_sync_gap=sync_gap, adjacent_read_delta=gap_delta,
                first_read_advance=advance, projected_retry=prior["retry_debit"], first_retry=retry,
                entry_saved=entry, net_debit=retry-entry, projected=prior["net_saved"], actual=net,
                difference=extra, miss_short=threshold-mids[0], retry_margin=mids[1]-threshold,
                work=width(whole), low_slack=last[1]-row["low"][1])


def score(calendar, ledger):
    price = json.loads((calendar.parent/"logical/replay/price.json").read_bytes())
    host = host_prices(ledger)
    readers = {}
    for name in ("a12", "body"):
        pair = []
        for suffix in ("", "+b106"):
            policy = "probe4only611"+suffix
            trace = json.loads((calendar/"signed"/f"trace-{name}-{policy}.json").read_bytes())
            if ((trace["id"], trace["step"], trace["reader"], trace["policy"], trace["hz"])
                    != ("b01", 1, name, policy, price["count_hz"])):
                raise ValueError("wrong signed witness")
            pair.append(extract(trace))
        result = reconcile(*pair, price["checkpoint"][name], host)
        readers[name] = dict(base=pair[0], row32=pair[1], result=result)
    return dict(evidence="SIM-CONDITIONAL", count_hz=price["count_hz"], host=host, readers=readers,
                metrics={name+"_"+k: v for name, r in readers.items() for k, v in r["result"].items()})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("calendar", type=Path)
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    ledger = args.ledger or args.calendar.resolve().parents[5]/"leases/bench/measured/comparison.json"
    print(json.dumps(score(args.calendar, json.loads(ledger.read_bytes())), indent=2, allow_nan=False))


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.162
