"""Compare useful CPU, RSP and PI service in the same five visible-token spans."""

import json
from fractions import Fraction

from physical import digest, hexid, index, need

RESOURCES = ("cpu", "rsp", "pi")


def measure(folder, physical):
    path = folder / "utilization.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    need(
        data["schema"] == "t64.useful-ns.v1"
        and data["boots_sha256"] == digest(folder / "boots.json")
        and hexid(data["collector_sha256"]),
        "utilization capture",
    )
    rows = index(data["prompts"])
    spans = physical["timed_spans"]
    need(rows.keys() == spans.keys(), "utilization prompt mismatch")
    samples = {}
    for key, row in rows.items():
        span = spans[key]
        elapsed = span["elapsed_ns"]
        need(
            row["boot_id"] == span["boot_id"]
            and type(row["elapsed_ns"]) is int
            and row["elapsed_ns"] == elapsed
            and set(row["active"]) == set(RESOURCES),
            "utilization window",
        )
        samples[key] = {}
        for unit, intervals in row["active"].items():
            last = active = 0
            need(isinstance(intervals, list) and intervals, "missing active resource")
            for a, b in intervals:
                need(
                    type(a) is type(b) is int and last <= a < b <= elapsed,
                    "overlapping or out-of-bounds useful intervals",
                )
                last = b
                active += b - a
            samples[key][unit] = Fraction(active, elapsed)
    return data["collector_sha256"], samples


def compare_use(root, candidate, control):
    a = measure(root / "candidate", candidate)
    b = measure(root / "control", control)
    if not a or not b:
        return {"available": False, "improved": False}
    need(a[0] == b[0], "different utilization collectors")
    # Equal prompt weight. No double-counting within a resource, no invented
    # conversion between a unit of CPU time and a unit of PI service.
    by_boot = {k: {u: a[1][k][u] - b[1][k][u] for u in RESOURCES} for k in a[1]}
    delta = {u: sum(d[u] for d in by_boot.values()) / len(by_boot) for u in RESOURCES}
    # Descriptive only. A longer run or a single unusually busy boot can
    # make the mean look better. Name the omitted pair that reverses it.
    def better(changes):
        return min(changes.values()) >= 0 and max(changes.values()) > 0

    omissions = {
        prompt: {
            unit: (delta[unit] * len(by_boot) - row[unit]) / (len(by_boot) - 1)
            for unit in RESOURCES
        }
        for prompt, row in by_boot.items()
    }
    return {
        "available": True,
        "improved": better(delta),
        "sensitive_to_omitting": sorted(
            k for k, d in omissions.items() if better(d) != better(delta)
        ),
        "leave_one_pair_out_pp": {
            u: [float(f(d[u] for d in omissions.values()) * 100) for f in (min, max)]
            for u in RESOURCES
        },
        "mixed": min(delta.values()) < 0 < max(delta.values()),
        "mean_change_pp": {k: float(v * 100) for k, v in delta.items()},
        "per_prompt_pp": {
            k: {u: float(d * 100) for u, d in dif.items()} for k, dif in by_boot.items()
        },
        "scope": "Only a consistent useful-work gain clears automatic screening. Review mixed tradeoffs, counter validity and timing uncertainty separately.",
    }
