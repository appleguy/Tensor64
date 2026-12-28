"""Bounded replay of the saved b01 native gate48 witness."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby
import json
from pathlib import Path
from unittest.mock import patch

from . import v6_early_slates as early
from .v6_consumer_hook import PricedClock
from .v6_pi_lookahead import Gate48Probe

POLICY = "ringvalue611+row32.lookup__all"
TARGET = (11, 89)
PROVISIONAL = Gate48Probe(283, 38, 76, 196, 0)
PI_ID = ("band", "part", "cart", "size", "dest", "slot", "required_head", "ack")
LAYER_ID = ("keys", "service_keys", "service_to_logical", "depths", "first_early",
            "first_demand", "early_jobs", "prefix_owners", "terminal_window",
            "controller_count", "body_wrap_count")
JOB_ID = ("rank", "key", "head", "file_sector", "sectors", "cart")


@dataclass(frozen=True)
class Calibration:
    clock: Gate48Probe
    first_ratio: tuple[int, int] | None = None
    absolute_first: bool = False

    def __post_init__(self):
        if self.first_ratio is not None:
            first, whole = self.first_ratio
            if type(first) is not int or type(whole) is not int or not 0 < first < whole:
                raise ValueError("row48 ratio needs measured positive first and whole work")

    def on_clock(self, timing, band, size):
        if self.absolute_first:
            return self.clock
        first = None
        if self.first_ratio:
            num, den = self.first_ratio
            # NativeClock.carry also records a dispatch. This is only pricing.
            first = PricedClock.carry(timing, band, size)[2]*num//den
        return replace(self.clock, first_work=first)


def select_probe(rows, layer, calibration, timing, *, all_seams=False):
    if not all_seams and layer != TARGET[0]:
        return None
    if not all_seams:
        return calibration.on_clock(timing, TARGET[1], 17408)
    if calibration.absolute_first:
        raise ValueError("absolute work belongs only to the exact gate48 witness")
    # The engine takes a constant bracket. All candidates use the same native
    # gate4 carry clock for the same 17,408-B transfer.
    matches = replace(calibration.clock, band=None)
    sites = [band for band in range(len(rows)-1) if matches.matches(band, rows[band+1][1])]
    if not sites:
        return None
    if calibration.first_ratio is None:
        return replace(matches, first_work=None)
    first = {calibration.on_clock(timing, band, 17408).first_work for band in sites}
    if len(first) != 1:
        raise ValueError("row48 calibrated work differs across packed candidates")
    return replace(matches, first_work=first.pop())


def replay(donor, calibration=None, all_seams=False):
    """Use the already-bound native one-position history in early.STATE."""
    case, row32 = early.configuration(POLICY)
    _, order, fills = early.schedule_parts(POLICY)
    layer = 0
    records = []
    read_prices = {}
    original = early.p.simulate
    exporter = early.broad.native_trace

    def simulate(*args, **kwargs):
        timing = kwargs["timing"]
        if kwargs["detail"]:
            read_prices[layer] = (timing.gap("read_join", "read_consume"), timing.read["consume"])
        if calibration is not None:
            packed = kwargs["packed"]
            plan = select_probe(packed.rows, layer, calibration, timing, all_seams=all_seams)
            if plan is not None:
                kwargs["gate48_probe"] = plan
        return original(*args, **kwargs)

    def capture(result, detail, *args, **kwargs):
        nonlocal layer
        out = exporter(result, detail, *args, **kwargs)
        records.append(dict(checks=detail.get("gate48", []), stats=detail["stats"],
                            visibility=detail["visibility"], recheck=read_prices[layer]))
        layer += 1
        return out

    with (patch.object(early.p, "simulate", side_effect=simulate),
          patch.object(early.broad, "native_trace", side_effect=capture)):
        result = early.visits(case, donor, ["b01"], row32, order, fills)
    return result["trace"], records, result["fills"]


def comparable(a, b, fields):
    return [tuple(row[k] for k in fields) for row in a] == [
        tuple(row[k] for k in fields) for row in b]


def work_order(trace):
    rows = (tuple(e.get("args", (e.get("band"), e.get("shape"))))
            for e in trace["events"] if e["kind"] == "consume")
    # A checkpoint can divide a consumer in two while its order stays fixed.
    return [key for key, _ in groupby(rows)]


def summarize_layer(old, new, baseline, trial):
    if (any(old.get(k) != new.get(k) for k in LAYER_ID)
            or not comparable(old["pi"], new["pi"], PI_ID)
            or not comparable(old["demand_jobs"], new["demand_jobs"], JOB_ID)):
        raise ValueError("replay changed work ownership, address, or traffic")
    if not comparable(old["publications"], new["publications"],
                      ("tail_before", "tail_after", "release")):
        raise ValueError("replay changed the release plan")
    for trace in (old, new):
        if (sum(trace["timing"]["shares"].values()) != trace["count"]
                or any(p["head"] < p["required_head"] for p in trace["pi"])):
            raise ValueError("unclosed trace or unobserved PI")
        if [band for band, _ in work_order(trace)] != list(range(112)):
            raise ValueError("incomplete consumer work")
    if work_order(old) != work_order(new):
        raise ValueError("replay changed the consumer sequence")

    joins = []
    for before, after in zip(old["pi"], new["pi"], strict=True):
        if before["overlap"] != after["overlap"] or before["head"] != after["head"]:
            joins.append(dict(band=before["band"], part=before["part"],
                              old=before, new=after))
    return dict(layer=old["layer"], count_saved=old["count"]-new["count"],
                counts=[old["count"],new["count"]],
                final_ack_saved=old["pi"][-1]["joined"]-new["pi"][-1]["joined"],
                checks=trial["checks"], exposure_added=trial["stats"].get("exposed", 0)
                -baseline["stats"].get("exposed", 0), changed_joins=joins)


def lost_b110(layer, record):
    """Locate the exact visibility edge and the last ordinary read before B109."""
    piece, = (p for p in layer["pi"] if p["band"] == 110)
    b109, = (p for p in layer["pi"] if p["band"] == 109)
    consume = next(e for e in layer["events"] if e["kind"] == "consume" and
                   (e.get("band") == 109 or e.get("args", [None])[0] == 109))
    job, = (j for j in layer["demand_jobs"] if j["head"] == piece["required_head"])
    before = [r for r in layer["head_reads"] if r["end"] <= consume["start"]]
    read = before[-1]
    sample = (read["start"]+read["end"])//2
    entry, cost = record["recheck"]
    next_start = read["end"]+entry
    prev, = (j for j in layer["demand_jobs"] if j["head"] == piece["required_head"]-1)
    return dict(carry=piece["overlap"], need=piece["required_head"], ready=read["head"],
                post=job["published"], sd_start=job["service"][0], raw=job["service"][1],
                previous_sd_end=prev["service"][1], visibility=record["visibility"],
                sample=sample, sample_margin=sample-job["visible"],
                prior_join=b109["joined"], consumer_start=consume["start"],
                read_end=read["end"], recheck_cost=entry+cost,
                recheck_sample=next_start+cost//2, recheck_end=next_start+cost,
                recheck_margin=next_start+cost//2-job["visible"],
                in_band_read=[r for r in layer["head_reads"]
                              if consume["start"] <= r["start"] < piece["joined"]])


def assess(donor, calibrations, repeated):
    baseline, raw, first = replay(donor)
    result = {}
    for name, calibration in calibrations.items():
        treatment, records, fills = replay(donor, calibration, repeated)
        if first != fills:
            raise ValueError("first fills changed")
        layers = [summarize_layer(a, b, x, y) for a, b, x, y in zip(
            baseline, treatment, raw, records, strict=True)]
        a, b = baseline[11], treatment[11]
        pre, post = raw[11], records[11]
        counters = Counter(
            "clear" if c["idle"] else "busy" for rec in records for c in rec["checks"])
        saved = sum(row["count_saved"] for row in layers)
        missing_site = None
        if repeated:
            missing_site = [[p for p in t[7]["pi"] if p["band"] == 85]
                            for t in (baseline, treatment)]
        result[name] = dict(count_saved=saved if counters["clear"] else min(0,saved),
                            simulated_count_saved=saved, l7_b85=missing_site,
                            checks=dict(counters), layers=layers,
                            l11=dict(b110=[lost_b110(a, pre), lost_b110(b, post)],
                                     reads=[a["head_reads"], b["head_reads"]],
                                     waits=[a["wait_groups"], b["wait_groups"]],
                                     demand=[a["demand_jobs"], b["demand_jobs"]],
                                     shares=[a["timing"]["shares"], b["timing"]["shares"]],
                                     seams=[[p for p in t["pi"] if 89 <= p["band"] <= 90]
                                            for t in (a, b)]))
    return result


def physical_clocks(receipt):
    if (receipt["evidence"], receipt["target"], receipt["hz"]) != (
            "MEASURED-PHYS", "v6-gate48", 46_875_000):
        raise ValueError("wrong gate48 source")
    plan = receipt["plan"]
    if (plan["cut"], plan["rows"], plan["cols"], plan["prefix"], plan["suffix"]) != (
            48, 64, 768, 17408, 11008):
        raise ValueError("wrong gate48 shape")
    if not receipt["metrics"]["steady_hits"]:
        return {}
    by_id = {case["id"]: case for case in receipt["details"]["cases"]}
    ratios = []
    for pair in receipt["details"]["fees"]:
        if pair["included"]:
            stamp = by_id[pair["ids"][0]]["stamp"]
            ratios.append(Fraction(pair["first_work"], stamp["work_end"]-stamp["work_start"]))
    ordered = sorted(ratios)
    n = len(ordered)
    middle = (ordered[(n-1)//2]+ordered[n//2])/2
    result = {}
    for name, ratio in (("nominal", middle), ("cautious", ordered[0])):
        clock = Gate48Probe(**receipt["clocks"][name])
        result[name+"_ratio"] = Calibration(clock, (ratio.numerator, ratio.denominator))
        result[name+"_absolute"] = Calibration(clock, absolute_first=True)
    return result


def run(root, reader, donors, calibrations, repeated):
    data, archive = early.inputs(root, reader, 53715, [POLICY], 1, False, panel4=True,
                                 folded=True, decode_value="stripe32" if reader == "body" else None)

    class InlinePool:
        def __init__(self, workers):
            if workers != 1:
                raise ValueError("this adapter replays one position serially")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def imap_unordered(self, function, jobs):
            return map(function, jobs)

    def requested(task):
        label, donor = task
        early.STATE["scored"]["b01"] = early.STATE["scored"]["b01"][:2]
        return label, donor, assess(donor, calibrations, repeated)

    # Shared execute validates the full saved cohort identity before the
    # test adapter selects b01. No other position is scheduled.
    with (patch.object(early, "schedule", requested),
          patch.object(early, "DONORS", donors),
          patch.object(early.multiprocessing, "get_context",
                       return_value=type("Inline", (), {"Pool": InlinePool})),
          archive.open("rb") as stream):
        return early.execute(data, stream)["policies"][POLICY]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--reader", choices=("a12", "body"), action="append")
    cli.add_argument("--donor", choices=early.DONORS, action="append")
    cli.add_argument("--all-seams", action="store_true")
    cli.add_argument("--provisional", action="store_true")
    cli.add_argument("--score", type=Path)
    args = cli.parse_args()
    if not args.provisional and args.score is None:
        cli.error("specify a calibration")
    readers = args.reader or ("a12", "body")
    donors = tuple(args.donor or early.DONORS)
    clocks = {"provisional": Calibration(PROVISIONAL)} if args.provisional else {}
    if args.score is not None:
        clocks.update(physical_clocks(json.loads(args.score.read_text())))
    if args.all_seams:
        clocks = {name: plan for name, plan in clocks.items() if not plan.absolute_first}
    result = ({"physical": "no retained checkpoint hits; zero overlap credit"} if not clocks else
              {reader: run(args.root, reader, donors, clocks, args.all_seams) for reader in readers})
    args.out.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
