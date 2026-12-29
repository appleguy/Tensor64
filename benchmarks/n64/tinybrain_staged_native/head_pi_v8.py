"""Calibrate resident-head successor timing on the final down-active b18 capture."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from codesign.tick_e2e.inventory import Quantity
from head_pi_template import admitted, PACKED_LBA
from head_pi_tick import schedule

CAPACITY = 65536


def linked_geometry(doc):
    """Require one cached virtual address space for all supplied intervals."""
    if not doc["exclusions"]:
        raise ValueError("missing live exclusions")
    for lo, hi in doc["landings"] + doc["exclusions"]:
        if not 0x80000000 <= lo < hi <= 0x80800000:
            raise ValueError("expected cached RDRAM interval")
    return {"landings": doc["landings"], "exclusions": doc["exclusions"]}


def distribute(total, weights):
    """Round at cumulative boundaries to preserve the physical bracket total."""
    size = sum(weights)
    cumulative = previous = 0
    for weight in weights:
        cumulative += weight
        end = round(total*cumulative/size)
        yield end-previous
        previous = end


def calibrate(phase, packets):
    head = phase["operators"]["head"]
    resident = phase["resident"]
    n = len(packets)
    if (resident["ready"] != n or resident["hits"] != n or resident["fills"]
            or resident["hit_bytes"] != sum(p.padded for p in packets)
            or head["sd"] or head["reads"] != n or head["copy"]):
        raise ValueError("requires complete paid and resident head")
    rail = phase["rail"]
    names = ("cache", "arm", "join", "restore")
    controls = dict(zip(names, distribute(head["rail"]-head["pi"], [rail[k] for k in names])))
    split = {k: list(distribute(v, [1]*n)) for k,v in controls.items()}
    split["publish"] = list(distribute(head["reader"]-head["rail"], [1]*n))
    split["consume"] = list(distribute(head["wall"]-head["reader"], [p.rows for p in packets]))
    split["transfer"] = list(distribute(head["pi"], [p.padded for p in packets]))
    split["issue"] = [0]*n  # ordinary issue is included in the measured PI bracket
    return [{key: Quantity(values[i], "cp0_tick", "aggregate_proration", "TBDH phase "+str(phase["i"]))
             for key,values in split.items()} for i in range(n)]


def stream(packets):
    return [{**asdict(p), "cart":p.cart, "lba":PACKED_LBA+p.sector, "slot":i%2,
             "reduce": (p.row+p.rows)%832 == 0 or i == len(packets)-1}
            for i,p in enumerate(packets)]


def check(plan, packets, active):
    spans = {r["event_id"]:r for r in plan["timeline"]}
    waits = []
    for i, packet in enumerate(packets):
        def point(op, edge="end", j=i):
            return spans[f"{j}.{op}"][edge]
        assert point("join","start") >= point("transfer")
        assert point("restore") <= point("publish") <= point("consume","start")
        assert point("release") >= point("final_use") >= point("consume")
        if i:
            assert point("restore",j=i-1) <= point("acquire","start")
            assert point("release",j=i-1) <= point("join","start")
            assert point("release",j=i-1) <= point("consume","start")
            if active:
                assert point("transfer","start") == point("consume","start",i-1)
            else:
                assert point("release",j=i-1) <= point("acquire","start")
        if i >= 2:
            assert point("release",j=i-2) <= point("acquire","start")
        waits.append(max(0,point("transfer")-(point("release",j=i-1)
                         if active and i else point("transfer","start"))))
    assert plan["attribution"]["transfer"]["bytes"] == sum(p.padded for p in packets)
    return sum(waits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("score", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--geometry", type=Path)
    args = parser.parse_args()
    geometry = (linked_geometry(json.loads(args.geometry.read_text())) if args.geometry else
                {"landings":[[0,CAPACITY],[CAPACITY,2*CAPACITY]], "exclusions":[]})
    source, = json.loads(args.score.read_text())["captures"].values()
    result = source["result"]
    packets = admitted()
    data = stream(packets)
    prefill = result["phases"][1]
    assert prefill["resident"]["fills"] == len(data) and prefill["resident"]["hits"] == 0
    evidence = dict(geometry=geometry, symbolic=args.geometry is None, rom=source["rom"],
                    ids=result["ids"], prefill=prefill["ticks"], phases=[], witnesses={})
    for phase in result["phases"][2:]:
        assert phase["projection"]["scans"] == sum(p["reduce"] for p in data)
        prices = calibrate(phase, packets)
        row = dict(phase=phase["i"], measured=phase["ticks"])
        for active, name in ((False,"serial"),(True,"ahead")):
            plan = schedule(data, prices, **geometry, capacity=CAPACITY, active=active,
                            identity=f"head.{phase['i']}.{name}")
            row[name] = plan["critical"]
            row[name+"_wait"] = check(plan, packets, active)
            if phase["i"] == 2:
                evidence["witnesses"][name] = plan
        assert row["serial"] == phase["operators"]["head"]["wall"]
        saved = row["serial"]-row["ahead"]
        assert saved == row["serial_wait"]-row["ahead_wait"]
        row.update(saved=saved, forecast=phase["ticks"]-saved)
        evidence["phases"].append(row)
        print(row)
    hz = result["hz"]
    savings = sum(row["saved"] for row in evidence["phases"])
    evidence["whole_seconds"] = (result["ids"]["total"]-savings)/hz
    evidence["mean_seconds"] = sum(row["forecast"] for row in evidence["phases"])/3/hz
    print("whole",evidence["whole_seconds"],"mean",evidence["mean_seconds"])
    args.out.write_text(json.dumps(evidence,separators=(",",":"))+"\n")


if __name__ == "__main__":
    main()

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
