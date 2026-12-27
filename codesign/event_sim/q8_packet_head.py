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
RETRY_ORDER = "cdeedc"
PATH_ORDER = "fceecf"
FIXED_ORDER = "cdppdc"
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
        next_check = p.get(i+1)
        duration = next_check["hi"] - next_check["lo"] if next_check else 0
        if next_check and "initial" in next_check:
            initial = next_check["initial"]
            if not (initial["result"] == "busy" and initial["hi"] < next_check["lo"]
                    and initial["tile"] < next_check["tile"]):
                raise ValueError("invalid first observation for retry")
            duration += initial["hi"] - initial["lo"]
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
        if "initial" in probe:
            first_check = probe["initial"]
            cuts[-1].update(initial_tile=first_check["tile"],
                            initial_elapsed=first_check["lo"] - first["len_lo"],
                            retry_cost=probe["hi"] - probe["lo"])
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
    for a, b in zip(left["cuts"], right["cuts"], strict=True):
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


def layout_contrasts(control, cases):
    """Hold the schedule and pass ordinal fixed across the two links.

    A change in consumer speed can create or remove a retry. Match by the
    initial checkpoint, then price both observations at their actual cost.
    """
    results = []
    for before, after in zip(control["cases"], cases, strict=True):
        if (before["index"], before["mode"]) != (after["index"], after["mode"]):
            raise ValueError("layout comparison changed arm or order")
        row = contrast(before, after)
        for a, b in zip(before["cuts"], after["cuts"], strict=True):
            if a.get("initial_tile", a["tile"]) != b.get("initial_tile", b["tile"]):
                raise ValueError("layout comparison changed checkpoint")
        if sum(row["terms"].values()) != row["saved"]:
            raise ValueError("unbalanced layout comparison")
        results.append(dict(row, mode=after["mode"]))
    return results


def fixed_splits(cases, tables):
    """Match each transfer by incoming band. No retry or ranking by hit count."""
    keys = {"c":"control", "d":"alternate_single", "p":"primary"}
    rows = []
    for columns in zip(*(case["cuts"] for case in cases), strict=True):
        band = columns[0]["band"]
        row = dict(band=band, residue=band % 64, second_bytes=columns[0]["second_bytes"])
        for case, cut in zip(cases, columns, strict=True):
            mode = case["mode"]
            if ("initial_tile" in cut or cut["tile"] != tables[keys[mode]][band % 64]
                    or cut["band"] != band or cut["second_bytes"] != row["second_bytes"]):
                raise ValueError("fixed checkpoint or geometry mismatch")
            row.setdefault(mode, []).append(cut)
        rows.append(row)
    return rows


def score(record, prior=None, reference=None, *, retry=False, path=False, fixed=None, layout_control=None):
    if sum((path, retry, fixed is not None)) > 1 or (layout_control is not None and not retry):
        raise ValueError("different control schedules")
    order = FIXED_ORDER if fixed is not None else PATH_ORDER if path else RETRY_ORDER if retry else ORDER
    followup = retry or path or fixed is not None
    if (record["mode"] != "image_c" or not record["timing_usable"]
            or record["rows"] != 32000 or len(record["cases"]) != len(order)):
        raise ValueError("need six physical sweeps")
    cases = [split_case(c, record["vector_prep"]["total"]) for c in record["cases"]]
    if [(x["index"], x["mode"]) for x in cases] != list(enumerate(order)):
        raise ValueError("expected the packet mirror")
    if fixed is not None:
        splits = fixed_splits(cases, fixed)
    elif (retry or path) and prior:
        for case in cases:
            primary, second = prior["plans"][dict(c="control", f="control", d="single", e="retry")[case["mode"]]]
            for cut in case["cuts"]:
                residue = cut["band"] % 64
                used = "initial_tile" in cut
                if (primary[residue] != cut.get("initial_tile",cut["tile"])
                        or (used and second[residue] != cut["tile"])
                        or (not used and not cut["hit"] and second[residue])):
                    raise ValueError("unexpected first or second checkpoint")
    elif prior:
        for case in cases:
            if case["mode"] == "c" and any(t["tile"] != prior["tiles"][t["band"] % 64]
                                           for t in case["cuts"]):
                raise ValueError("packet checkpoint changed since prediction")
    metrics = {}
    for arm in order[:3]:
        group = [c for c in cases if c["mode"] == arm]
        for name in ("head", "sweep", "hits"):
            metrics[f"{arm}_{name}"] = mean(c[name] for c in group)
        metrics[f"{arm}_ms"] = metrics[f"{arm}_head"]/PER_MS
        if followup:
            extra = [cut for c in group for cut in c["cuts"] if "initial_tile" in cut]
            metrics[f"{arm}_retries"] = len(extra)/len(group)
            metrics[f"{arm}_retry_hits"] = sum(p["hit"] for p in extra)/len(group)
            metrics[f"{arm}_retry_cost"] = sum(p["retry_cost"] for p in extra)/len(group)
            for term in ("hit_suffix","missed_suffix","consumer","probe"):
                metrics[f"{arm}_{term}_ms"] = mean(c["terms"][term] for c in group)/PER_MS
            metrics[f"{arm}_suffix_ms"] = sum(metrics[f"{arm}_{term}_ms"]
                                               for term in ("hit_suffix","missed_suffix"))
    pairs = {}
    names = ("single","retry","combined") if retry else ("packet","retime","combined")
    comparisons = dict(zip(names, ((0,1),(1,2),(0,2)), strict=True))
    if fixed is not None:
        comparisons = {"single": (0,1), "primary": (1,2), "combined": (0,2)}
    if path:
        # Positive fast is c minus f at the same C checkpoints. Positive
        # retime is f minus e, including any new observation and callback.
        comparisons = {"fast": (1,0), "retime": (0,2), "combined": (1,2)}
    for name, (l,r) in comparisons.items():
        pair = [contrast(cases[l], cases[r]), contrast(cases[5-l], cases[5-r])]
        pairs[name] = pair
        for k in ("saved", "saved_ms", "sweep", "recovered", "lost"):
            metrics[f"{name}_{k}"] = mean(p[k] for p in pair)
        for k in pair[0]["terms"]:
            metrics[f"{name}_{k}"] = mean(p["terms"][k] for p in pair)
        metrics[f"{name}_wins"] = sum(p["saved"] > 0 for p in pair)
    if followup and reference is not None:
        for arm in order[:3]:
            for old in ("a","c"):
                metrics[f"prior_{old}_minus_{arm}_ms"] = reference["metrics"][old+"_ms"]-metrics[arm+"_ms"]
    elif reference is not None:
        base = reference["adjusted"]["with_prep_kernel_activation_and_merge"]
        metrics["prior_adjusted_ms"] = base/PER_MS
        for arm in "abc":
            metrics[f"prior_minus_{arm}_ms"] = base/PER_MS - metrics[f"{arm}_ms"]
    predictions = {}
    if followup and prior:
        baseline = "f" if path else "c"
        if fixed is not None:
            forecast = (("control", "c"), ("single", "d"), ("primary_only", "p"))
            scenarios = prior["old_reference_replay"]["frozen_fast"]
        else:
            forecast = (("control", "f"), ("retry", "e")) if path else (
                ("control", "c"), ("single", "d"), ("retry", "e"))
            scenarios = prior["heldout"]["results"]
        for price, plans in scenarios.items():
            for plan, arm in forecast:
                p = plans[plan]
                measured = (metrics[baseline+"_sweep"]-metrics[arm+"_sweep"])/PER_MS
                predictions[f"{price}_{plan}"] = dict(
                    predicted_ms=p["saved_ms"], measured_ms=measured,
                    residual_ms=measured-p["saved_ms"], hits=p["hits"],
                    measured_hits=metrics[arm+"_hits"], retries=p["retries"],
                    measured_retries=metrics[arm+"_retries"], suffix_ms=p["suffix_ms"],
                    measured_suffix_ms=metrics[arm+"_suffix_ms"])
    elif prior:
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
    result = dict(metrics=metrics, cases=cases, pairs=pairs, predictions=predictions,
                  scope="Count except _ms. Synthetic 32,000-row projection, same packed PI addresses. "
                        "One preparation, kernel, preload, sweep and global merge. "
                        "Separate prior comparison is across binaries.")
    if fixed is not None:
        result["fixed_splits"] = splits
    if layout_control is not None:
        rows = result["layout"] = layout_contrasts(layout_control, cases)
        for arm in RETRY_ORDER[:3]:
            matched = [row for row in rows if row["mode"] == arm]
            tag = f"layout_{arm}_"
            metrics[tag+"head_saved_ms"] = mean(r["saved_ms"] for r in matched)
            metrics[tag+"consumer_saved_per_tile"] = mean(r["terms"]["consumer"] for r in matched) / 12000
            for key in matched[0]["terms"]:
                metrics[tag+key+"_saved_ms"] = mean(r["terms"][key] for r in matched) / PER_MS
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retry", action="store_true", help="score the CDEEDC checkpoint experiment")
    p.add_argument("--path", action="store_true", help="score matched control paths in FCEECF order")
    p.add_argument("--fixed", type=Path, help="frozen checkpoint tables for CDPPDC, one probe per split")
    p.add_argument("--layout-control", type=Path, help="earlier CDEEDC score before relocating data")
    for name in ("capture", "prior", "reference", "metrics"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = score(*(json.loads(f.read_text()) for f in (args.capture, args.prior, args.reference)),
                   retry=args.retry, path=args.path,
                   fixed=json.loads(args.fixed.read_text()) if args.fixed else None,
                   layout_control=json.loads(args.layout_control.read_text()) if args.layout_control else None)
    args.metrics.write_text(json.dumps(result["metrics"], indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
