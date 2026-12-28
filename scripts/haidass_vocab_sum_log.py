"""Verify HVS with the HVP pipelined ordering on two raw arms and one sum arm."""
from collections import deque
from functools import partial

from haidass_row_pair_log import profile, read
from haidass_vocab_pipeline_log import CHECK, GOOD, PLAN as PIPELINE, boot_handoff, cuts, sample
from sc64_crossing_log import image_profile


END = "HVS,END,mode=image_c,cases=12,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="hvs28r1", memory=8388608, schema=1, cases=12)
PLAN = dict(PIPELINE, arms="prtptrtrprpt")
AUDIT = "arm bands " + CHECK.replace("dots ", "dots sums ")
EDGE = dict(raw=2048, sums=128, scores=128, tie=0, raw_bad=0, sum_bad=0, score_bad=0, guard_bad=0, ok=1)
row = partial(read, prefix="HVS")


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HVS")
    boot = row(rows, "BOOT", " ".join(BOOT))
    plan = row(rows, "PLAN", " ".join(PLAN))
    layout = [row(rows, "CUT", "piece band cart dest bytes") for _ in range(14)]
    if boot != BOOT or plan != PLAN or layout != list(cuts()):
        raise ValueError("wrong HVS build, landing or PI cut")
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = profile(rows, "HVS", image, i)
        previous = cases[-1]["wall1"] if cases else None
        cases.append(sample(rows, i, arm, layout, p["window"], previous, prefix="HVS"))
        profiles.append(p)

    # Each implementation must independently restore boot timing and pass
    # the full audit. The timed cases only verify the last two live planes.
    handoff, audit = {}, {}
    for arm in "prt":
        handoff[arm] = boot_handoff(rows, image, supported, arm=arm)
        audit[arm] = row(rows, "AUDIT", AUDIT)
        expected = dict(arm=arm, bands=9, dots=0 if arm == "t" else 18432,
                        sums=1152 if arm == "t" else 0, scores=1152, **GOOD)
        if audit[arm] != expected:
            raise ValueError(f"wrong HVS full audit for {arm}")
    edge = row(rows, "EDGE", " ".join(EDGE))
    if edge != EDGE:
        raise ValueError("wrong HVS signed extremes or tie result")
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HVS records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, cuts=layout, profiles=profiles,
                cases=cases, audit_restore=handoff, audit=audit, edge=edge, warmup_ids=[0, 1, 2],
                measured_ids=list(range(3, 12)), terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.262
