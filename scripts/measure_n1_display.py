#!/usr/bin/env python3
"""Replay original N1 ABBA captures and derive measured comparisons for tracking.

Read evidence in place. Use score_n1_slots separately to compare the *frozen*
planner. This path uses only the console observations. The screen treatment
is a separate session, with its own return to idle.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

if __package__:
    from . import n1_display_log as log
    from . import run_n1_display as driver
else:
    import n1_display_log as log
    import run_n1_display as driver

FIELDS = ("token_ticks", "cart_bytes", "dma_ticks", "busy_ticks", "bursts")
ORDER = (62, 60, 60, 62)


def read_boot(path, target, previous, baseline):
    raw = (path / "usb.log").read_bytes()
    capture = (path / "capture.json").read_bytes()
    entry = json.loads(capture)
    size, pin = driver.PINS[target]
    if not (entry["schema"] == driver.LABEL and entry["status"] == "complete"
            and entry["phase"] == "done" and entry["start"] == previous
            and entry["target"] == entry["state"] == target
            and entry["terminal"] == driver.DONE.decode() and entry["readback_verified"]
            and entry["rom_bytes"] == size and entry["rom_zhash"] == pin
            and entry["revision"]["transport"] == driver.TRANSPORT
            and entry["sram_before"] == entry["sram_after"]):
        raise ValueError(f"incomplete or mismatched boot at {path}")
    identity = {k: entry[k] for k in ("serial", "sram_before", "firmware", "revision")}
    if baseline is not None and identity != baseline:
        raise ValueError(f"transport, firmware, operator revision or SRAM changed at {path}")
    result = driver.verify(target, raw)
    if result != entry["result"]:
        raise ValueError(f"receipt differs from raw replay at {path}")
    meta = dict(arm=target, image=pin, directory=path.name, finished=entry["updated_utc"],
                capture_zhash=driver.digest(capture), usb_zhash=driver.digest(raw))
    return result, meta, identity


def fixed_placement(boot):
    """The VI width and arm label may differ across display treatments."""
    return dict(vi={k: v for k, v in boot["vi"].items() if k != "width"},
                place={k: v for k, v in boot["place"].items() if k != "arm"},
                allocated=boot["slots"]["allocated"], kept=boot["kept"], sd=boot["sd"],
                borrowed=[{k: v for k, v in s.items() if k != "active"}
                          for s in boot["slot_map"]])


def average(rows):
    stats = {k: mean(row[k] for row in rows) for k in FIELDS}
    return dict(**stats, ms=stats["token_ticks"] / log.COUNT_PER_MS)


def difference(left, right):
    return average([{k: right[k] - left[k] for k in FIELDS}])


def contrast(control, treatment):
    """All positions count equally. No independence assumptions about steps."""
    return dict(mean=difference(control["mean"], treatment["mean"]),
                steps=[dict(pos=l["pos"], **difference(l, r))
                       for l, r in zip(control["steps"], treatment["steps"], strict=True)])


def matched(display, boots):
    if tuple(b["arm"] for b in boots) != tuple(f"{display}{n:03}" for n in ORDER):
        raise ValueError("expected 62/60/60/62 in one display mode")
    if any(fixed_placement(b) != fixed_placement(boots[0]) for b in boots):
        raise ValueError("allocation, VI origin, media map or borrowed slots changed")
    pairs = [log.compare(boots[0], boots[1]), log.compare(boots[3], boots[2])]
    # Compare repeats too. compare() checks matched token identity and logit CRC.
    repeats = [log.compare(boots[0], boots[3]), log.compare(boots[1], boots[2])]
    modes = {}
    for i in (0, 1):
        a, b = boots[i], boots[3 - i]
        steps = [dict(pos=l["pos"], runs=[l["ms"], r["ms"]], **average([l, r]))
                 for l, r in zip(a["samples"], b["samples"], strict=True)]
        modes[str(ORDER[i])] = dict(arm=a["arm"], mean=average(steps), steps=steps,
                                    repeat_ms=[a["mean_ms"], b["mean_ms"]],
                                    repeat_delta_ms=repeats[i]["delta_mean_ms"])
    return dict(modes=modes, width=boots[0]["vi"]["width"],
                pair_ms=[pair["delta_mean_ms"] for pair in pairs],
                penalty=contrast(modes["62"], modes["60"]))


def measure(root, displays):
    baseline = None
    groups, evidence, metrics = {}, {}, {}
    for display in displays:
        stem = display.lower()
        previous, boots, sources = "idle", [], []
        for i, n in enumerate(ORDER):
            arm = f"{display}{n:03}"
            directory = root / f"{stem}-hw" / f"{i}-{arm}"
            boot, meta, baseline = read_boot(directory, arm, previous, baseline)
            previous = arm
            sources.append(meta)
            boots.append(boot)
        _, restored, _ = read_boot(root / f"{stem}-idle", "idle", previous, baseline)
        evidence[display] = dict(boots=sources, idle=restored)
        group = matched(display, boots)
        group["layout"] = fixed_placement(boots[0])
        groups[display] = group
        for k, value in group["modes"].items():
            for metric in ("ms", "cart_bytes", "bursts", "dma_ticks", "busy_ticks"):
                metrics[f"{stem}{k}_{metric}"] = value["mean"][metric]
        for metric in ("ms", "cart_bytes", "bursts"):
            metrics[f"{stem}_60_minus_62_{metric}"] = group["penalty"]["mean"][metric]
        for i, elapsed in enumerate(group["pair_ms"]):
            metrics[f"{stem}_pair_{i}_ms"] = elapsed

    comparison = dict(evidence="physical", sample_start=6, sample_end=63,
                      oracle_zhash=log.ORACLE_ZHASH, samples_per_boot=58,
                      counts_per_ms=log.COUNT_PER_MS, groups=groups)
    if set(groups) == {"P", "W"}:
        same = groups["P"]["layout"] == groups["W"]["layout"]
        comparison["matched_across_displays"] = same
        # Keep both valid within-display experiments even if placement moved.
        if same:
            screen = {k: contrast(groups["P"]["modes"][k], groups["W"]["modes"][k])
                      for k in ("60", "62")}
            comparison["wide_minus_padded"] = screen
            for k, value in screen.items():
                metrics[f"at_{k}_wide_minus_padded_ms"] = value["mean"]["ms"]
    metrics.update(boots=4 * len(groups), measured_tokens=4 * 58 * len(groups),
                   matched_token_and_logit_crc=4 * 64 * len(groups))
    identity = dict(study="n1-display-slots-" + "".join(displays),
                    code=baseline["revision"], evidence="physical",
                    operator="tensor64-hw", log_path=str(root),
                    firmware=baseline["firmware"], receipt=evidence,
                    oracle=log.ORACLE_ZHASH, order=ORDER)
    return comparison, metrics, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of p-hw, p-idle, w-hw and w-idle")
    parser.add_argument("--displays", choices=("P", "W", "PW"), default="PW")
    parser.add_argument("--out", type=Path, help="new directory for the shared console tracker")
    parser.add_argument("--task", help="managed work ID for tracking")
    args = parser.parse_args()
    if args.out and not args.task:
        parser.error("provide --task with --out")
    data, metrics, identity = measure(args.root.resolve(), args.displays)
    if args.out:
        args.out.mkdir()
        for name, value in (("comparison", data), ("tracking-metrics", metrics),
                            ("tracking-identity", dict(identity, task=args.task)),
                            ("tracking-artifacts", {"comparison": "comparison.json"})):
            (args.out / f"{name}.json").write_text(json.dumps(
                value, allow_nan=False, indent=2) + "\n")
    print(json.dumps(metrics, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
