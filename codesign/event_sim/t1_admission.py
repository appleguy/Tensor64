"""Compare a causal two-per-layer residence floor with packed frequency admission."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

from .sc64_joint.t1_ordered import Arena, schedule
from .t1_packed import NATIVE_ZHASH, PAGE, Pool, SECTOR, layout, model_geometry, pad, placement, replay


class LayerFloor(Pool):
    """Favor the first two residents in each layer, using only current demand."""

    def choose(self, key, protected):
        if key in self.live or self.empty:
            return super().choose(key, protected)

        layer = key[0]
        occupancy = Counter(k[0] for k in self.live)
        below_floor = occupancy[layer] < 2
        candidates = [
            k for k in self.live
            if k not in protected
            and (occupancy[k[0]] > 2 or (k[0] == layer and not below_floor))
        ]
        if not candidates:
            return None
        victim = min(candidates, key=self.visits.__getitem__)
        if below_floor or self.visits[key] > self.visits[victim]:
            return self.live.pop(victim)
        return None


def read_json(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return json.load(stream)


def run(tape, forecast, mib, factory, expected=None):
    model = layout("q4-head")
    ref = model_geometry(model, mib, 3)
    fixed = pad(ref["fixed_media_B"] - ref["retained_head_B"], SECTOR)
    arena = Arena(placement(mib, fixed, ref["expert_media_B_by_layer"]))
    rows = []
    layer_totals = defaultdict(Counter)
    pending = []

    def wave(leases, blocks, cost, pools, free):
        size = sum(b.payload for b in blocks)
        delta = schedule(leases, blocks)
        if (delta["covered_jobs"], delta["covered_B"], delta["checked_pi"]) != (
            cost["demand_jobs"], cost["demand_B"], cost["pi_fragments"]
        ):
            raise ValueError("ordered wave changed bytes or fragments")
        delta["held_to_join"] = arena.joined(leases, size, pools, free)
        layer = leases[0].key[0]
        depth = sum(lease.ready_B == size for lease in leases)
        if depth != cost["hits"] or sum(lease.ready_B == PAGE for lease in leases)*PAGE != cost["useful_B"]:
            raise ValueError("HEAD grant disagreement")
        pending.append((layer, depth, delta, cost))

    def observe(case, stop, label, charge):
        row = Counter(charge)
        later = label.startswith("later:")
        for layer, depth, delta, cost in pending:
            row.update(delta)
            if later:
                for group in ("all", stop):
                    layer_totals[group, layer].update({
                        f"depth{depth}": 1, "hits": depth,
                        "first_hit": int(depth >= 1), "second_hit": int(depth >= 2),
                        "fourth_hit": int(depth == 4),
                        "pi_idle_s": delta["pi_idle_s"], "extra_s": delta["extra_s"],
                        "sd_B": cost["demand_B"] + cost["issued_B"],
                    })
        pending.clear()
        row["ordered_s"] = row["floor_s"] + row["extra_s"]
        row["fees_s"] = row["grant_s"] + row["seam_s"]
        if later:
            row["miss_before"] = int(row["floor_s"] > 1.2)
            row["miss_after"] = int(row["ordered_s"] > 1.2)
            row["new_miss"] = row["miss_after"] - row["miss_before"]
        record = dict(case=case, stop=stop, position=label, **row)
        if expected is not None and record != expected[len(rows)]:
            raise ValueError(f"ordered baseline drift at {case} {label}")
        rows.append(record)

    base = replay(tape, forecast, mib, kind="q4-head", observe=observe, observe_wave=wave,
                  pool_factory=factory)
    if expected is not None and len(rows) != len(expected):
        raise ValueError("ordered baseline cohort size drift")
    metadata = {k: base[k] for k in ("geometry", "rdram", "startup")}
    metadata["layers"] = {g: [layer_totals[g, n] for n in range(12)] for g in ("all", "lf", "cap")}
    return metadata, rows


def paired(base, candidate):
    cohorts = defaultdict(Counter)
    for a, b in zip(base, candidate, strict=True):
        fields = ("case", "position", "stop", "positions", "pi_B", "setup_s")
        if any(a[k] != b[k] for k in fields):
            raise ValueError("paired workload, PI bytes or setup changed")
        phase = b["position"].split(":")[0]
        for cohort in ("all", b["stop"]):
            c = cohorts[cohort, phase]
            for k, value in b.items():
                if isinstance(value, (int, float)):
                    c[k] += value
                    c["delta_" + k] += value - a.get(k, 0)
            delta = b["ordered_s"] - a["ordered_s"]
            if phase == "later":
                c["faster" if delta < -1e-12 else "slower" if delta > 1e-12 else "tied"] += 1
    result = defaultdict(dict)
    for (group, phase), totals in cohorts.items():
        mean = {k: value/totals["positions"] for k, value in totals.items()
                if k.endswith(("_s", "_B"))}
        if phase == "later":
            mean["causal_margin_s"] = 1.2 - mean["ordered_s"]
            mean["head_serial_margin_s"] = 1.2 - mean["head_serial_s"]
        result[group][phase] = dict(mean=mean, totals=totals)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordered", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tape, forecast = (json.loads(sys.stdin.readline()) for _ in range(2))
    if forecast["native_zhash"] != NATIVE_ZHASH or len(tape["cases"]) != 64:
        raise ValueError("wrong route tape")
    archive = read_json(args.ordered / "positions.json.gz")
    scenarios, ledger, metrics = {}, {}, {}
    for mib in (48, 56):
        frozen = archive[f"{mib}-q4-head"]
        base, control = run(tape, forecast, mib, Pool, expected=frozen)
        print(f"{mib}: exact .333 control reproduced ({len(control)} positions)", flush=True)
        challenger, candidate = run(tape, forecast, mib, LayerFloor)
        identity_fields = ("geometry", "rdram", "startup")
        if any(base[k] != challenger[k] for k in identity_fields):
            raise ValueError("challenger placement drift")
        for name, metadata, rows in (("control", base, control), ("floor2", challenger, candidate)):
            key = f"{mib}-{name}"
            cohorts = paired(control, rows)
            scenarios[key] = dict(**metadata, cohorts=cohorts)
            ledger[key] = rows
            for group, phases in cohorts.items():
                for phase, data in phases.items():
                    for field, value in data["mean"].items():
                        metrics[f"{mib}_{name}_{group}_{phase}_{field}"] = value
            print(key, *(round(cohorts[g]["later"]["mean"]["ordered_s"], 6)
                         for g in ("all", "lf", "cap")), flush=True)
    with gzip.open(args.out / "positions.json.gz", "wt") as stream:
        json.dump(ledger, stream, separators=(",", ":"))
    (args.out / "score.json").write_text(json.dumps(dict(scenarios=scenarios, metrics=metrics), indent=2)+"\n")


if __name__ == "__main__":
    main()
