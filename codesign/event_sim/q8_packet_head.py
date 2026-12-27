"""Paired dense-head packet measurements with non-overlapping wall terms.

Consume verified Q8PIPE receipts.  A hit nests a join and a launch inside
the preceding compute interval.  Deduct them from external PI time and
charge the entire probe once.  Positive differences are elapsed savings.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .q8_head_band import TICK_HZ

ORDER = "abccba"
BANDS = 250
BYTES = 104448
SPLITS = 196
PER_MS = TICK_HZ / 1000


def split_case(case, prep):
    b = case["bands"]
    p = {r["band"]: r for r in case["probes"]}
    c = case["counts"]
    if (len(b) != BANDS or len(p) != SPLITS or len(case["probes"]) != SPLITS
            or (c["tile_launches"], c["tile_reads"], c["tile_early"]) != (12000, 12000, 11750)
            or (case["global"]["winner"], case["global"]["ties"],
                case["global"]["value_bits"]) != (15, 125, 0x42c975fc)):
        raise ValueError("incomplete projection")
    wall = Counter(vector=prep, select=c["kernel_count"], activation=c["activation_count"],
                   merge=c["merge"], to_merge=c["merge_gap"], other=c["other"],
                   probe=0, consumer=0, launch=0, fill=0, single=0, first=0,
                   hit_suffix=0, missed_suffix=0)
    cuts = []
    for i, band in enumerate(b):
        parts = band["parts"]
        if (band["band"] != i or len(parts) != 1 + (i in p)
                or sum(x["bytes"] for x in parts) != BYTES):
            raise ValueError("wrong band or partial head")
        probe = p.get(i)
        duration = p[i+1]["hi"] - p[i+1]["lo"] if i+1 in p else 0
        wall["consumer"] += band["compute"] - duration
        wall["probe"] += duration
        first = parts[0]
        wall["launch"] += first["launch"]
        if probe is None:
            wall["fill" if i == 0 else "single"] += first["wait"]
            continue
        second = parts[1]
        busy = probe["result"] == "busy"
        if busy:
            wall["launch"] += second["launch"]
            wall["first"] += first["wait"]
        wall["missed_suffix" if busy else "hit_suffix"] += second["wait"]
        cuts.append(dict(band=i, tile=probe["tile"], hit=not busy,
                         elapsed_from_len=probe["lo"]-first["len_lo"],
                         second_bytes=second["bytes"], second_wait=second["wait"],
                         second_busy=bool(second["join_status"] & 3)))
    total = sum(wall.values())
    if (total != prep + c["through_merge"] + c["activation_count"] + c["kernel_count"]
            or wall["probe"] != c["probe_count"]
            or wall["consumer"] != c["compute_without_probe"]
            or wall["consumer"] + wall["probe"] + c["pi_outside_compute"] + wall["other"]
            != case["total"]):
        raise ValueError("nested join or suffix charged incorrectly")
    return dict(mode=case["mode"], index=case["pass"], sweep=case["total"],
                terms=dict(wall), head=total, hits=sum(item["hit"] for item in cuts),
                unpriced_setup_gap=c["setup_gap"], cuts=cuts)


def contrast(left, right):
    changes = Counter()
    for a, b in zip(left["cuts"], right["cuts"]):
        if a["band"] != b["band"] or a["second_bytes"] != b["second_bytes"]:
            raise ValueError("different page cuts")
        if a["hit"] != b["hit"]:
            changes["recovered" if b["hit"] else "lost"] += 1
    return dict(selected=[left["index"], right["index"]],
                saved=left["head"]-right["head"],
                saved_ms=(left["head"]-right["head"])/PER_MS,
                sweep=left["sweep"]-right["sweep"], recovered=changes["recovered"],
                lost=changes["lost"],
                terms={k: left["terms"][k] - right["terms"][k] for k in left["terms"]})


def score(record, prior=None, reference=None):
    if (record["mode"] != "image_c" or not record["timing_usable"]
            or record["rows"] != 32000 or len(record["cases"]) != len(ORDER)):
        raise ValueError("need six physical sweeps")
    cases = [split_case(c, record["vector_prep"]["total"]) for c in record["cases"]]
    if [(x["index"], x["mode"]) for x in cases] != list(enumerate(ORDER)):
        raise ValueError("expected the packet mirror")
    if prior:
        for case in cases:
            if case["mode"] == "c" and any(t["tile"] != prior["tiles"][t["band"] % 64]
                                           for t in case["cuts"]):
                raise ValueError("packet checkpoint changed since prediction")
    metrics = {}
    for arm in "abc":
        group = [c for c in cases if c["mode"] == arm]
        for name in ("head", "sweep", "hits"):
            metrics[f"{arm}_{name}"] = mean(c[name] for c in group)
        metrics[f"{arm}_ms"] = metrics[f"{arm}_head"]/PER_MS
    pairs = {}
    for name, l, r in (("packet", 0, 1), ("retime", 1, 2), ("combined", 0, 2)):
        pair = [contrast(cases[l], cases[r]), contrast(cases[5-l], cases[5-r])]
        pairs[name] = pair
        for k in ("saved", "saved_ms", "sweep", "recovered", "lost"):
            metrics[f"{name}_{k}"] = mean(p[k] for p in pair)
        for k in pair[0]["terms"]:
            metrics[f"{name}_{k}"] = mean(p["terms"][k] for p in pair)
        metrics[f"{name}_wins"] = sum(p["saved"] > 0 for p in pair)
    if reference is not None:
        base = reference["adjusted"]["with_prep_kernel_activation_and_merge"]
        metrics["prior_adjusted_ms"] = base/PER_MS
        for arm in "abc":
            metrics[f"prior_minus_{arm}_ms"] = base/PER_MS - metrics[f"{arm}_ms"]
    predictions = {}
    if prior:
        for price, models in prior["head"].items():
            for version, rate_groups in models.items():
                test = "b" if version == "control" else "c"
                for rate, rows in rate_groups.items():
                    predicted = mean(row["total_saved_ms"] for row in rows)
                    observed = (metrics["a_sweep"] - metrics[test+"_sweep"])/PER_MS
                    predictions[f"{price}_{version}_{rate}"] = dict(
                        predicted_ms=predicted, measured_ms=observed,
                        residual_ms=observed-predicted, misses=mean(x["misses"] for x in rows),
                        measured_misses=SPLITS-metrics[test+"_hits"])
    return dict(metrics=metrics, cases=cases, pairs=pairs, predictions=predictions,
                scope="Count except _ms. Synthetic 32,000-row projection, same packed PI addresses. "
                      "One preparation, kernel, preload, sweep and global merge. "
                      "Separate prior comparison is across binaries.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "prior", "reference", "metrics"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = score(*(json.loads(f.read_text()) for f in (args.capture, args.prior, args.reference)))
    args.metrics.write_text(json.dumps(result["metrics"], indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
