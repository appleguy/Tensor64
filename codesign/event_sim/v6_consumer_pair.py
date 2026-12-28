"""Score matched V6P consumer clocks separately from the observed PI completion.

The last-busy/first-idle interval censors completion. The service clock belongs
to the transfer model. Apply the signed work delta once to carried work only.
"""
import json
from statistics import median
import sys

ROM = "cd229cbb22b9a9ea7304fe6db86d81218d27ceb1578e71061c86c881ad2d1d57"
N = dict(gate4=28416, dn4=18944, dn6=26880, head6=65536)
ORDER = "iaaiaiia"
EDGES = ("start", "work_start", "tail_start", "end")
COUNTS = ("issue", "work", "tail", "total")


def check(row, i, name):
    stamp = row["stamp"]
    edges = [stamp[k] for k in EDGES]
    if (row["id"] != i or stamp["id"] != i or row["shape"] != name
            or row["arm"] != ORDER[i%8] or row["warm"] != int(i%8 == 0)
            or row["bytes"] != (N[name] if row["arm"] == "a" else 0)
            or any(not 0 <= v < 2**32 for v in edges)):
        raise ValueError("wrong paired panel or raw stamp")
    diff = [(b-a) % 2**32 for a,b in zip(edges,edges[1:])]
    if (diff != [row[k] for k in COUNTS[:3]] or sum(diff) != row["total"]
            or not 0 < sum(diff) < 2**31 or min(diff) <= 0):
        raise ValueError("invalid stage partition")
    return row


def compare(idle, active):
    if idle["arm"] != "i" or active["arm"] != "a":
        raise ValueError("pair is not ordered")
    obs = active["pi"]
    if not (obs["first"] & 3 and obs["busy_lo"] < obs["idle_hi"] <= active["total"]):
        raise ValueError("missing physical PI activity")
    work = active["work"]-idle["work"]
    # No poll in the measured work interval. Count only work bounded by BUSY.
    full = bool(obs["last"] & 3)
    lo = max(0, min(active["work"],obs["busy_lo"]-active["issue"]))
    hi = max(0, min(active["work"],obs["idle_hi"]-active["issue"]))
    return dict(ids=[idle["id"],active["id"]], included=not idle["warm"],
                idle=idle["work"], active=active["work"], work_delta=work,
                issue_delta=active["issue"]-idle["issue"],
                tail_delta=active["tail"]-idle["tail"],
                total_delta=active["total"]-idle["total"],
                still_busy=full, work_overlap=[lo,hi],
                completion_after_len=[max(0,obs["busy_lo"]-obs["end"]), obs["idle_hi"]-obs["len"]])


def score(receipt):
    r = receipt["result"]
    if (receipt.get("status") != "complete" or receipt.get("evidence") != "physical-capture"
            or receipt.get("target") != "v6-consumer-count" or receipt.get("state") != "v6-consumer-count"
            or receipt.get("rom_zhash") != ROM or not receipt.get("readback_verified")
            or not receipt.get("sram_before") or receipt["sram_before"] != receipt.get("sram_after")
            or r["terminal"] != "V6P,END,mode=image_c,cases=32,errors=0"
            or not r["timing_usable"] or len(r["cases"]) != 32):
        raise ValueError("need the physical absolute-endpoint panel")
    clocks, details, metrics = {}, {}, {}
    for j,name in enumerate(N):
        raw = [check(r["cases"][i],i,name) for i in range(j*8,j*8+8)]
        pairs = [compare(raw[i],raw[k]) for i,k in ((0,1),(3,2),(5,4),(6,7))]
        steady = pairs[1:]
        columns = {k:median(p[k] for p in steady)
                   for k in ("idle","active","work_delta","issue_delta","tail_delta","total_delta")}
        diffs = [p["work_delta"] for p in steady]
        columns.update(low=min(diffs), high=max(diffs), busy_ends=sum(p["still_busy"] for p in steady),
                       warmup_idle=pairs[0]["idle"], cold_delta=pairs[0]["work_delta"],
                       activation_dma=median(c["act"] for c in raw[2:]),
                       drain=median(c["drain"] for c in raw[2:]))
        clocks[name] = dict(bytes=N[name],**columns)
        details[name] = dict(pairs=pairs, raw=raw, prep=r["preparation"][name], profile=r["profiles"][name])
        metrics.update({name+"_"+k:v for k,v in columns.items()})
    for p,nops in zip(r["count"],(0,1,2,4),strict=True):
        if p["nops"] != nops or p["samples"] != sum(p[k] for k in ("minus1","equal","plus1","other")):
            raise ValueError("bad spacing control")
        metrics[f"gap{nops}_disagree"] = p["samples"]-p["equal"]
    return dict(evidence="MEASURED-PHYS", rom_zhash=ROM, hz=46875000,
                units="Count", clocks=clocks, details=details, metrics=metrics,
                cpu=r["count_cpu"], spacing=r["count"],
                estimator="Median of three complete neighbor pairs, excluding the first idle warm-up and its mate.",
                scope="Signed change in consumer work only for the tested LEN. Terminal residual and setup are separate.")


if __name__ == "__main__":
    print(json.dumps(score(json.load(sys.stdin)), indent=2, allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
