"""Verify the projected data reference order and replay the archived prefill shape."""
import argparse
from collections import Counter
import json
import re
import subprocess
from pathlib import Path

from codesign.event_sim.v8_sd_answer import model_layout

KINDS = ("weight", "input", "output")
POLICIES = ("scalar", "adjacent", "spaced")


def memory(path, lo, hi):
    pattern = r"^\s*([0-9a-f]{8}):\s+[0-9a-f]{8}[ \t]+(lbu|lwc1)[ \t]+[^,]+,([^\s]+)"
    return [(m[2], m[3]) for line in path.read_text().splitlines()
            if (m := re.match(pattern, line)) and lo <= int(m[1], 16) < hi]


def audit(scalar, paired):
    expected_scalar = ([("lbu", f"{j}(a2)") for j in range(4)] +
                       [("lwc1", f"{4*j}(a1)") for j in range(4)])
    expected_pair = ([("lbu", f"{j}(a0)") for j in range(4)] +
                     [("lwc1", f"{4*j}({reg})") for j in range(4)
                      for reg in ("v1", "a1")])
    for path, windows, expected in (
        (scalar, ((0x8001aa00, 0x8001aacc), (0x8001ab58, 0x8001ac24)), expected_scalar),
        (paired, ((0x8000eb30, 0x8000ec40), (0x8000ecd8, 0x8000ede8)), expected_pair),
    ):
        for lo, hi in windows:
            if memory(path, lo, hi) != expected:
                raise ValueError(f"linked memory order changed at {lo:x}")


def run(cache, builds):
    _, _, layers = model_layout()
    profiles = Counter()
    for layer, (_, tensors) in enumerate(layers):
        for kind in "qko":
            first = 22 if layer == 11 and kind != "k" else 0
            profiles[kind, first, 23-first, tensors[kind] % 512] += 1
    scenarios = list(profiles)
    scenarios += [(kind, 0, n, profile[3]) for kind in "qko" for n in (1, 2)
                  for profile in scenarios[:len(profiles)]
                  if profile[0] == kind and profile[1] == 0]
    scenarios = list(dict.fromkeys(scenarios))
    rows = subprocess.check_output([cache], text=True, input="".join(
        " ".join(map(str, p)) + "\n" for p in scenarios)).splitlines()

    prefill = {policy: Counter() for policy in POLICIES}
    results = []
    for i, line in enumerate(rows):
        kind, *values = line.split(",")
        first, n, policy, *fields = map(int, values)
        inputs = scenarios[i//3]
        if (kind, first, n) != inputs[:3] or policy != i%3 or len(fields) != 16:
            raise ValueError(f"unexpected replay row {line}")
        minimum, fills = (dict(zip(KINDS, v)) for v in (fields[:3], fields[3:6]))
        evictions = {a: dict(zip(KINDS, fields[7+j*3:10+j*3])) for j, a in enumerate(KINDS)}
        if any(fills[k] < minimum[k] for k in KINDS) or sum(sum(v.values()) for v in evictions.values()) > sum(fills.values()):
            raise ValueError("inconsistent fill counts")
        mode = POLICIES[policy]
        count = profiles[inputs]
        for name, value in {**fills, "writebacks": fields[6]}.items():
            prefill[mode][name] += count * value
        results.append(dict(tensor=kind, first=first, inputs=n, skip=inputs[3],
                            policy=mode, prefill_uses=count, cold_minimum=minimum,
                            fills=fills, evict_victim_by_incoming=evictions,
                            dirty_evictions=fields[6]))
    if len(results) != len(scenarios)*3:
        raise ValueError("incomplete replay")
    for kind in "qko":
        for n in (1, 2):
            subset = [r for r in results if r["tensor"] == kind and r["first"] == 0 and r["inputs"] == n]
            expected = subset[0 if n == 1 else 1]
            if any(subset[2][key] != expected[key] for key in ("fills", "dirty_evictions")):
                raise ValueError("spaced single/two-input identity failed")
    return dict(classification="SIM-UNVALIDATED linked data-line replay, no timing",
                linked=builds, prefill=prefill, profiles=results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("scalar_listing", type=Path)
    parser.add_argument("pair_listing", type=Path)
    args = parser.parse_args()
    audit(args.scalar_listing, args.pair_listing)
    builds = {"scalar": ".316", "pair": ".341"}
    print(json.dumps(run(args.cache.resolve(), builds), indent=2))


if __name__ == "__main__":
    main()
