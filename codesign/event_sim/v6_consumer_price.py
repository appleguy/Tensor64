"""Price a prepared V6 RSP band, keeping overlapped operations and timing bounds apart."""
from argparse import ArgumentParser
import json
from statistics import fmean
import sys

from .sc64_joint_service import MHZ

ROM = "d3a041fbb3577b3d5a8274a05bc4c47ee93264d988d2e7b387c4d603306ee902"
TILES = dict(gup4=48,dn4=16,dn6=16,head6=48)
PARTS = ("in","launch","reduce","wait","out")


def stamped(case):
    tiles = case["stamps"]
    if len(tiles) != case["tiles"]:
        raise ValueError("missing tiles")
    for j,t in enumerate(tiles):
        if (t["tile"] != j or t["id"] != case["id"] or
                not 0 <= t["lo"] <= t["hi"] <= t["launch"]+t["reduce"]+t["wait"]):
            raise ValueError("bad tile identity or completion")
    totals = {key:sum(t[key] for t in tiles) for key in PARTS}
    totals.update(activation_dma=case["act"], final_drain=case["drain"])
    other = case["wall"]-sum(totals.values())
    if other < 0:
        raise ValueError("overlapping host intervals")
    # work bounds are nested in launch+reduce+wait. No sum with CPU reduction.
    return dict(**totals, other=other, wall=case["wall"],
                execution_lo=sum(t["lo"] for t in tiles), execution_hi=sum(t["hi"] for t in tiles),
                busy_seen=sum(t["lo"]>0 for t in tiles),
                reduce_wait_after_first=sum(t["wait"] for t in tiles[1:]))


def score(receipt):
    if (receipt.get("status") != "complete" or receipt.get("evidence") != "physical-capture"
            or receipt.get("target") != "v6-consumer" or receipt.get("state") != "v6-consumer"
            or receipt.get("rom_zhash") != ROM or not receipt.get("readback_verified")
            or not receipt.get("sram_before") or receipt["sram_before"] != receipt.get("sram_after")
            or not receipt["result"].get("timing_usable")):
        raise ValueError("need a verified physical v6cons27 capture")
    data = receipt["result"]
    if len(data["cases"]) != len(TILES)*4 or data["terminal"] != "V6C,END,cases=16,errors=0":
        raise ValueError("incomplete resident panel")
    metrics, costs, cases = {}, {}, {}
    for i,(shape,n) in enumerate(TILES.items()):
        prep = data["preparation"][shape]
        samples = data["cases"][4*i:4*i+4]
        for j,r in enumerate(samples):
            if ((r["id"],r["shape"],r["arm"],r["tiles"]) != (4*i+j,shape,"lssl"[j],n)
                    or not 0 < r["wall"] < 2**31):
                raise ValueError("shape, arm or Count mismatch")
        lean = [r["wall"] for r in samples if r["arm"]=="l"]
        stamps = [stamped(r) for r in samples if r["arm"]=="s"]
        stages = {key:fmean(t[key] for t in stamps) for key in stamps[0]}
        cases[shape] = dict(prep=prep, lean=lean, stamped_mean=stages, stamps=stamps,
                            tiles=n, sp_in=samples[0]["in"], sp_out=samples[0]["out"],
                            first=[r["stamps"][0] for r in samples if r["arm"]=="s"],
                            last=[r["stamps"][-1] for r in samples if r["arm"]=="s"])
        costs[shape] = fmean(lean)
        for kind in ("act","setup","repack"):
            costs[shape+"_"+kind] = prep[kind]
        metrics.update({shape+"_"+key+"_stamped":v for key,v in stages.items()})
        metrics[shape+"_lean_ms"] = fmean(lean)/(1000*MHZ)
        metrics[shape+"_repack_ms"] = prep["repack"]/(1000*MHZ)
        metrics[shape+"_repack_to_lean"] = prep["repack"]/fmean(lean)
        metrics[shape+"_stamp_delta"] = stages["wall"]-fmean(lean)
    metrics.update(costs)
    return dict(evidence="MEASURED-PHYS",rom_zhash=ROM,hz=int(MHZ*1e6),
                timing="CP0 Count, PI idle. Lean includes activation SP DMA and final reduction. "
                       "Extra host prep, setup and repack are separate. Stamped observations include overhead.",
                costs=costs,cases=cases,metrics=metrics)


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(score(json.load(sys.stdin)),allow_nan=False,indent=2))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
