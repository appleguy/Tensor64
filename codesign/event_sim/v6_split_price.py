"""Price the signed dn6 split PI checkpoint from one V6CP Image C receipt."""
import json
from math import ceil, floor
from statistics import median
import sys

from .v6_stream_price import C, HZ, deltas


TARGET = "v6-split-checkpoint"
PIN = "a57660736cacd51d3bd272fcd4bfcace046e05207d8070d9c0ee8f36c321a23e"
PAIRS = ((0, 1), (2, 3), (5, 4), (7, 6), (8, 9))  # s minus c
TERMS = ("total", "issue", "work", "body", "seam", "tail")


def observations(receipt):
    # Reuse the offline decoder for order, hit semantics and unsigned Count.
    from scripts import run_q8_capture as runner
    cp = runner.logs.v6_split_checkpoint_log
    r = receipt["result"]
    if (receipt.get("target") != TARGET or receipt.get("state") != TARGET
            or receipt.get("status") != "complete" or receipt.get("evidence") != "physical-capture"
            or not receipt.get("readback_verified") or not receipt.get("sram_before")
            or receipt["sram_before"] != receipt.get("sram_after") or receipt.get("rom_zhash") != PIN
            or not r.get("timing_usable") or r["mode"] != "image_c" or r["image"]["mode"] != "image_c"
            or r["terminal"] != cp.END
            or r["boot"] != cp.BOOT or r["plan"] != cp.PLAN or r["units"] != "Count"):
        raise ValueError("expected a complete matched V6CP Image C physical receipt")
    rows = []
    for i, (arm, c, p) in enumerate(zip(cp.PLAN["arms"], r["cases"], r["profiles"], strict=True)):
        s, pi = c["stamp"], c["pi"]
        cp.check_profile(dict(p, **{"pass": p["id"]}), r["image"], i)
        checks = dict(id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, input_bad=0, pi_bad=0, ok=1)
        if ((c["id"], s["id"], pi["id"], c["arm"], c["warm"]) != (i, i, i, arm, int(i >= 2))
                or (pi["high_wr"], pi["low_wr"], pi["ack_mid"], pi["ack_end"]) != (14335, 12543, 642816, 669696)
                or c["check"] != checks or not cp.timing(c, s, pi, p["window"]).items() <= c.items()):
            raise ValueError(f"wrong V6CP case, guards, ACK or Count at {i}")
        rows.append(dict(id=i, arm=arm, hit=c["hit"], total=c["total"],
                         **{k: c[k] for k in ("issue", "work", "tail", "seam", "first_half", "second_half",
                                              "pre_probe", "probe", "high_join", "low_join", "release",
                                              "terminal_part", "terminal_busy")},
                         body=c["work"]-c["seam"], callback=c["pre_probe"]+c["probe"],
                         to_len=c["high_to_low"]+c["low_issue"],
                         lead=c["high_to_low"]+c["low_issue"]+c["resume_gap"]))
    return rows


def prices(base, checks, controls, cautious):
    """Return a SplitProbe argument dict and its measured and inferred terms."""
    # A busy terminal includes unpriced wire time. Never use it as a join
    # fee after the engine has already taken max(wire, work).
    hits = [c for c in checks if c["hit"]]
    clear = [c for c in hits if not c["terminal_busy"]]
    if not clear:
        raise ValueError("no steady checkpoint hit with an idle low terminal")
    high = max if cautious else median
    low = min if cautious else median
    split = max(0, ceil(high(s["body"] for s in base) - low(u["work"] for u in controls)))
    callback = ceil(high(c["callback"] for c in checks))
    # Hold the donor's consumer budget constant. Charge any extra work
    # observed on hits separately, after overlap, without granting credits.
    extra = max(0, ceil(high(c["body"]-s["body"] for s, c in zip(base, checks, strict=True) if c["hit"])))
    # High retirement is paid by the existing carry. Start low prices at
    # high_join, include the gap to low_issue, and retain final release.
    finish = ceil(high(c["low_join"]+c["release"] for c in clear))
    clock = dict(probe=split+callback, low_to_len=ceil(high(c["to_len"] for c in hits)),
                 low_lead=ceil(high(c["lead"] for c in hits)), low_join=finish+extra,
                 first_work=floor(low(c["first_half"] for c in checks)))
    return clock, dict(split_body=split, callback=callback, extra_hit_body=extra,
                       low_retire_release=finish, clear_low_cases=[c["id"] for c in clear])


def score(receipt):
    rows = observations(receipt)
    paired = deltas(rows, TERMS, PAIRS)
    base = [rows[i] for i, _ in PAIRS[1:]]
    checks = [rows[j] for _, j in PAIRS[1:]]
    controls = rows[10:]
    all_checks = [rows[j] for _, j in PAIRS]
    split = median(c["work"] for c in base) - median(c["work"] for c in controls)
    metrics = dict(checks=len(all_checks), hits=sum(c["hit"] for c in all_checks),
                   steady_hits=sum(c["hit"] for c in checks), first_saved=paired["pairs"][0]["total"],
                   steady_wins=sum(p["total"] > 0 for p in paired["pairs"] if p["included"]),
                   saved_count=paired["median"]["total"], saved_ms=paired["median"]["total"]/C,
                   saved_min=paired["ranges"]["total"][0], saved_max=paired["ranges"]["total"][1],
                   split_work_delta=split, uncut_work=median(c["work"] for c in controls))
    terms, clocks = {}, {}
    for name in ("nominal", "cautious"):
        clocks[name], terms[name] = prices(base, checks, controls, name == "cautious")
        metrics.update({name+"_"+k: v for k, v in clocks[name].items()})
    return dict(evidence="MEASURED-PHYS", target=TARGET, rom_zhash=PIN, hz=HZ,
                details=dict(paired=paired, observations=rows, controls=[10, 11], components=terms),
                metrics=metrics, clocks=clocks,
                estimator="First s/c pair excluded. Nominal uses medians. Cautious combines maximum costs "
                          "with the earliest checkpoint and fastest uncut work. The engine retains high "
                          "join and both wires. Low join includes observed release and any paired hit body "
                          "surcharge. Physical transfer endpoints remain unobserved.")


if __name__ == "__main__":
    print(json.dumps(score(json.load(sys.stdin)), indent=2, allow_nan=False))


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.148
