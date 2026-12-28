"""Replay band-local traversal, retaining the .343 linked trace and workload."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import audit, model_layout, POLICIES  # noqa: E402

COUNTERS = ("weight", "input", "output", "dirty_evictions", "dirty_remaining")


def run(binary, old_score):
    _, _, layers = model_layout()
    profiles = Counter(
        (kind, first, 23-first, tensors[kind] % 512)
        for layer, (_, tensors) in enumerate(layers)
        for kind in "qko"
        for first in (22 if layer == 11 and kind != "k" else 0,)
    )
    scenarios = list(profiles)
    scenarios.extend((k, 0, n, skip) for k, first, _, skip in profiles
                     if first == 0 for n in (1, 2))
    scenarios = list(dict.fromkeys(scenarios))
    order = [(0, 1)] + [(p, w) for w in (1, 4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 0)
                        for p in (1, 2)]
    lines = subprocess.check_output([binary], text=True, input="".join(
        " ".join(map(str, profile)) + "\n" for profile in scenarios)).splitlines()
    if len(lines) != len(scenarios)*len(order):
        raise ValueError("incomplete replay")
    totals = {}
    results = []
    for i, line in enumerate(lines):
        kind, *fields = line.split(",")
        first, n, p, w, *counts = map(int, fields)
        profile = scenarios[i//len(order)]
        if (kind, first, n) != profile[:3] or (p, w) != order[i % len(order)]:
            raise ValueError(f"unexpected replay row: {line}")
        name = f"{POLICIES[p]}-{w or 'whole'}"
        tally = dict(zip(COUNTERS, counts, strict=True))
        matches = profiles[profile]
        summary = totals.setdefault(name, Counter())
        for key, value in tally.items():
            summary[key] += matches*value
        results.append(dict(tensor=kind, first=first, inputs=n, skip=profile[3],
                            treatment=name, prefill_uses=matches, **tally))

    for policy in POLICIES:
        observed = totals[f"{policy}-1"]
        expected = old_score["prefill"][policy]
        for name in ("weight", "input", "output", "dirty_evictions"):
            if observed[name] != expected["writebacks" if name == "dirty_evictions" else name]:
                raise ValueError(f".343 control changed: {policy} {name}")
    for profile in scenarios:
        kind, first, n, skip = profile
        selected = [r for r in results if (r["tensor"], r["first"], r["inputs"], r["skip"]) == profile]
        if n == 1 and any(any(r[k] != selected[0][k] for k in COUNTERS) for r in selected):
            raise ValueError("nonidentity singleton")
        if n == 2 and any(any(a[k] != b[k] for k in COUNTERS)
                          for a, b in zip(selected[1::2], selected[2::2], strict=True)):
            raise ValueError("nonidentity 2-input pair")

    for summary in totals.values():
        summary["fills"] = summary["weight"] + summary["input"] + summary["output"]
        summary["lines_charged"] = summary["fills"] + summary["dirty_evictions"] + summary["dirty_remaining"]
        summary["line_bytes_charged"] = 16*summary["lines_charged"]
    best = min(totals, key=lambda arm: totals[arm]["lines_charged"])
    return dict(classification="SIM-UNVALIDATED linked data-line replay, no timing",
                best=best, prefill=totals, profiles=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay", type=Path)
    parser.add_argument("scalar_listing", type=Path)
    parser.add_argument("pair_listing", type=Path)
    parser.add_argument("spacing_score", type=Path)
    parser.add_argument("host_log", type=Path)
    args = parser.parse_args()
    audit(args.scalar_listing, args.pair_listing)
    result = run(args.replay.resolve(), json.loads(args.spacing_score.read_text()))
    match = re.fullmatch(r"Q4BANDS,END,cases=(\d+),words=(\d+),errors=0\n", args.host_log.read_text())
    if not match or tuple(map(int, match.groups())) != (120, 473088):
        raise ValueError("wrong host receipt")
    result["host"] = dict(cases=int(match[1]), exact_words=int(match[2]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
