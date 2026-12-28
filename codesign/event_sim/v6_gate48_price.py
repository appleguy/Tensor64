"""Score a V6G48 physical receipt on stdin and supply Gate48Probe arguments."""
import json
from statistics import median
import sys

from .v6_stream_price import C, HZ, deltas
from .v6_pi_lookahead import Gate48Probe


TARGET = "v6-gate48"
PIN = "0e4da18fdb0d9c5bf9910278c5cc1728afc666c38c13feb7a6fa8b049f401059"
# Each triplet lists the uninterrupted, split serial, and checkpoint IDs.
TRIOS = ((0, 1, 2), (5, 4, 3), (7, 6, 8), (10, 11, 9))
TERMS = ("total", "issue", "work", "body", "seam", "tail", "prefix_issue", "cold_entry",
         "prefix_wait", "prefix_join", "prefix_to_suffix", "suffix_issue", "suffix_wait",
         "suffix_join", "release")


def validated(receipt):
    """Reparse raw fields in guest order, independently of serialized JSON key order."""
    from scripts import run_q8_capture as runner
    log = runner.logs.v6_gate48_log
    r = receipt["result"]
    if (receipt.get("target") != TARGET or receipt.get("state") != TARGET
            or receipt.get("status") != "complete" or receipt.get("evidence") != "physical-capture"
            or not receipt.get("readback_verified") or not receipt.get("sram_before")
            or receipt["sram_before"] != receipt.get("sram_after") or receipt.get("rom_zhash") != PIN
            or not r.get("timing_usable") or r["mode"] != "image_c" or r["terminal"] != log.END):
        raise ValueError("expected a complete matched V6G48 Image C receipt")

    lines = []
    def emit(tag, keys, fields):
        lines.append("V6G48," + tag + "," + ",".join(f"{k}={fields[k]}" for k in keys.split()))

    emit("IMAGE", "mode boot tuned fast_raw trace_raw ok", r["image"])
    emit("BOOT", " ".join(log.BOOT), r["boot"])
    emit("PLAN", " ".join(log.PLAN), r["plan"])
    emit("PREP", "repack_act imem", r["prep"])
    for p, row in zip(r["profiles"], r["cases"], strict=True):
        emit("PROFILE", log.PROFILE, p)
        emit("CASE", log.CASE, row)
        emit("STAMP", log.STAMP, row["stamp"])
        emit("PI", log.PI, row["pi"])
        emit("CHECK", log.CHECK, row["check"])
    if log.verify(lines+[r["terminal"]]) != r:
        raise ValueError("stored V6G48 clocks disagree with the raw receipt")
    return r


def fees(u, s, c):
    """Partition one paired sample without moving an idle observation to a wire edge."""
    # The full split work change includes the empty seam once. Remove that
    # seam from the incremental checkpoint callback. On clear, the prefix
    # retirement fee is already in the carry. On busy no switch is attempted.
    branch = c["prefix_wait"] if c["hit"] else c["resume_gap"]
    callback = c["pre_probe"]+c["probe"]+branch
    charge = dict(ids=[u["id"], s["id"], c["id"]], included=bool(c["warm"]), hit=c["hit"],
                  segment=max(0, s["work"]-u["work"]), first_work=c["first_work"],
                  callback=callback, incremental_callback=max(0, callback-s["seam"]),
                  body_extra=max(0, c["body"]-s["body"]))
    charge["probe"] = charge["incremental_callback"]+charge["body_extra"]
    if c["hit"]:
        # Both wire services stay in the solver. If terminal was busy the
        # post-work poll interval mixes wire and CPU observation latency.
        # Only the observed idle-to-end release is then separable.
        to_len = c["prefix_to_suffix"]+c["suffix_issue"]
        retirement = c["suffix_join"]+c["release"]
        charge.update(suffix_to_len=to_len, suffix_lead=to_len+c["resume_gap"],
                      idle_to_release=retirement, terminal_busy=c["terminal_busy"],
                      suffix_join=retirement+(0 if c["terminal_busy"] else c["suffix_wait"]))
    return charge


def clocks(steady, cautious):
    hits = [c for c in steady if c["hit"]]
    if not hits:
        raise ValueError("no retained hit to price a carried suffix")
    high, low = (max, min) if cautious else (median, median)
    # The aggregate of three complete triplets is integral. For two
    # surviving hits round half Count issue and release charges up.
    def cost(rows, key):
        return int(high(r[key] for r in rows)+0.5)
    result = dict(probe=cost(steady, "probe"), segment=cost(steady, "segment"),
                  first_work=low(r["first_work"] for r in steady),
                  suffix_to_len=cost(hits, "suffix_to_len"), suffix_lead=cost(hits, "suffix_lead"),
                  suffix_join=cost(hits, "suffix_join"), band=89)
    Gate48Probe(**result)
    return result


def score(receipt):
    r = validated(receipt)
    rows = r["cases"]
    charges = [fees(rows[u], rows[s], rows[c]) for u,s,c in TRIOS]
    steady = charges[1:]
    metrics = dict(checks=len(charges), hits=sum(c["hit"] for c in charges),
                   steady_hits=sum(c["hit"] for c in steady),
                   steady_deferred=sum(not c["hit"] for c in steady),
                   steady_busy_suffix=sum(c.get("terminal_busy", False) for c in steady),
                   repack_act=r["prep"]["repack_act"], imem=r["prep"]["imem"])
    paired = {}
    # Keep every complete triplet, even if c deferred the suffix.
    for label, left, right in (("u_minus_c", 0, 2), ("s_minus_c", 1, 2), ("s_minus_u", 1, 0)):
        result = deltas(rows, TERMS, [(ids[left], ids[right]) for ids in TRIOS])
        paired[label] = result
        wall = result["median"]["total"]
        low, high = result["ranges"]["total"]
        for name, value in dict(count=wall, ms=wall/C, minimum=low, maximum=high,
                                first=result["pairs"][0]["total"],
                                positive=sum(p["total"] > 0 for p in result["pairs"][1:]),
                                work=result["median"]["work"], body=result["median"]["body"],
                                seam=result["median"]["seam"], tail=result["median"]["tail"]).items():
            metrics[label+"_"+name] = value

    prices = {}
    if metrics["steady_hits"]:
        for name in ("nominal", "cautious"):
            prices[name] = clocks(steady, name == "cautious")
            metrics.update({name+"_"+k:v for k,v in prices[name].items()})
    return dict(evidence="MEASURED-PHYS", target=TARGET, rom_zhash=PIN, hz=HZ, metrics=metrics,
                clocks=prices, plan=r["plan"], details=dict(paired=paired, fees=charges, cases=rows),
                estimator="Positive u−c and s−c mean a checkpoint saving. Positive s−u is slicing cost. "
                          "First triplet separate. Nominal medians include deferrals. Cautious takes the "
                          "largest fees and earliest work boundary. No retained hit means no suffix clock. "
                          "The existing consumer, prefix retirement and both wire prices stay in the solver. "
                          "A busy suffix leaves its final observation lag inseparable from service.")


if __name__ == "__main__":
    print(json.dumps(score(json.load(sys.stdin)), indent=2, allow_nan=False))

# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.200
