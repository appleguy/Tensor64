"""Reprice frozen projection releases with the observed ABBA cost partition."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from math import ceil
from pathlib import Path
from statistics import mean

from . import v6_projection_overlap as prior
from .v6_projection_score import score, ticks
from .v6_window import ring_cuts


PANEL = prior.PROFILE
PERIOD = prior.IDLE_COUNT + prior.POLL
MS = prior.MS
PAGE = prior.PAGE
CAPACITY = prior.RING_SLOTS


@dataclass(frozen=True)
class Transfer:
    choose: float
    prepare63: float
    dma_each: float
    tail: float
    wrap_gap: float
    switch_extra: float
    pressure: float
    after_merge_extra: float
    merge_extra: float
    confirmed_extra: float
    poll_lo_without_pressure: float
    read: float
    complete_by: float
    tail_write: float

    def stage(self, n, start, flat=False):
        wrap = len(ring_cuts(start, n)) - 1
        prepare = self.prepare63 if flat else self.prepare63 * n / CAPACITY
        return prepare + n * self.dma_each + self.tail + wrap * self.wrap_gap


def calibrate(capture, timing, geometry, archived):
    measured = score(capture, timing, geometry)
    if measured != archived:
        raise ValueError("physical score differs from accepted receipt")
    bands = []
    for arm, row, pair in zip(capture["projection"][1:3], measured["rows"][1:3],
                              measured["pairs"], strict=True):
        phase = arm["cross"]
        parts = pair["parts"]
        cross = row["cross"]
        if cross["first_ready"] != CAPACITY or cross["reads"] != 1 or pair["changed_hits"]:
            raise ValueError("need full list at first legal poll and matched PI hits")
        first = ticks(phase["stage0_lo"], phase["stage0_hi"])
        second = ticks(phase["stage1_lo"], phase["stage1_hi"])
        gap = ticks(phase["stage0_hi"], phase["stage1_lo"])
        tail = ticks(phase["stage1_hi"], phase["post_hi"])
        observation = cross["read_and_drain"]
        bands.append(Transfer(parts["choose"], parts["prepare"], (first + second) / CAPACITY,
                              tail, gap, parts["switch"],
                              pair["phases"]["sweep"], parts["observe"] - observation,
                              parts["merge"], pair["phases"]["confirmed"],
                              cross["first_lo"] - pair["phases"]["sweep"], observation,
                              cross["complete_by"], ticks(phase["post_lo"], phase["post_hi"])))
    return bands, measured


def split_pages(n, split, leading):
    """Split exactly min(split,n) pages in place into two 128-sector descriptors."""
    split = min(n, split)
    groups = [(0.5, 0.5)] * split
    whole = [(1.0,)] * (n - split)
    ordered = groups + whole if leading else whole + groups
    batch = [sectors for page in ordered for sectors in page]
    return batch[:CAPACITY], batch[CAPACITY:]


def service(calendar, pieces, rate, extra_ms):
    pages = sum(pieces)
    whole = int(pages)
    nominal = prior.repeated_media(calendar, whole)
    if pages > whole:
        nominal += (prior.repeated_media(calendar, whole + 1) - nominal) * (pages - whole)
    fluid = pages * PAGE / (1000 * rate * MS) if rate else 0
    # Per fragmented page, charge half the incremental locality fee to
    # each half-descriptor, wherever it lands.
    return max(nominal, fluid) + pieces.count(.5) * extra_ms / (2 * MS)


@dataclass(frozen=True)
class Scenario:
    rate: float | None = None
    split: int = 0
    leading: bool = False
    fragment_ms: float = 0
    start: int = 19
    flat_preparation: bool = False
    charge_post_delta: bool = True
    right_edge: bool = False
    pressure_scale: float = 1
    censored_prefix: bool = False


def list_cost(n, calibration, calendar, old, scenario):
    """Return Count correction relative to the frozen prepublication cost."""
    if not n:
        return dict(delta=calibration.choose - old["chooser"], stage=0, retries=0,
                    spills=0, post_delta=0, media=0, poll_lo=None, head=None,
                    new=calibration.choose, slack=None)
    first, rest = split_pages(n, scenario.split, scenario.leading)
    rate, fee = scenario.rate, scenario.fragment_ms
    media = service(calendar, first, rate, fee)
    if scenario.censored_prefix:
        if rest or scenario.split:
            raise ValueError("observed prefix model requires the unsplit transport sequence")
        # Latest compatible completion, conditional on removing A/F suffix
        # jobs without moving the first jobs or their service.
        media = calibration.complete_by - calibration.tail_write
    pressure = calibration.pressure * scenario.pressure_scale
    poll_lo = calibration.poll_lo_without_pressure + pressure
    # The read's internal sampling point is unresolved. Use the beginning
    # for the default pricing and permit the end as an alternate model.
    edge = poll_lo + (calibration.read if scenario.right_edge else 0)
    retries = max(0, ceil((media - edge) / PERIOD))
    head = poll_lo + retries * PERIOD + calibration.read
    stage = calibration.stage(len(first), scenario.start, scenario.flat_preparation)
    pre = calibration.choose + stage + calibration.switch_extra
    obs = calibration.read + calibration.after_merge_extra + retries * PERIOD
    if rest:
        start = scenario.start + len(first)
        stage2 = calibration.stage(len(rest), start, scenario.flat_preparation)
        media2 = service(calendar, rest, rate, fee)
        # Second list is serialized after successful observation of list one.
        # Optimistically begin polling at the second TAIL. Round to legal retries.
        wait = ceil(max(0, media2 - (calibration.read if scenario.right_edge else 0)) / PERIOD)
        obs += stage2 + wait * PERIOD + calibration.read
        head += stage2 + wait * PERIOD + calibration.read
    post = calibration.confirmed_extra if scenario.charge_post_delta else 0
    new = pre + pressure + obs + calibration.merge_extra
    old_wrap = prior.RING_WRAP * (len(ring_cuts(scenario.start, n)) - 1)
    previous = old["chooser"] + old["post8"] * ceil(n / 8) + old["poll"] + old_wrap
    return dict(delta=new-previous, stage=stage, retries=retries, spills=len(rest),
                post_delta=post, media=media, poll_lo=poll_lo, head=head, new=new + post,
                slack=poll_lo-media)


def cutoff(predicate, lo, hi):
    """Find the lowest passing rate within the bracket, or no crossing."""
    if not predicate(hi):
        return None
    if predicate(lo):
        return lo
    for _ in range(24):
        mid = (lo + hi) / 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    return hi


def analyze(root):
    def read(file):
        return json.loads((root / file).read_text())

    bench = prior.EARLY / "search/projection/bench"
    horizon, depth = read(prior.HORIZON), read(prior.DEPTH)
    geometry, timing = read(bench / "geometry.json"), read(bench / "timing.json")
    bands, measured = calibrate(read(bench / "measured/comparison.json"), timing, geometry,
                                read(bench / "measured/score.json"))
    example = prior.witness(horizon)
    if (example["jobs"] != 57 or example["retained"] != 6 or
            (example["fold"], example["step"]) != (geometry["fold"], geometry["step"]) or
            [(x["slot"], x["jobs"]) for x in geometry["saved"][0]["cuts"]] != list(example["cuts"])):
        raise ValueError("natural publication changed")
    calendar = read(prior.JUMP)["media"]["j"][PANEL]["8"]
    old = dict(chooser=timing["pre_choose"], post8=horizon["head"][PANEL]["8"][0]["post"],
               poll=horizon["head"][PANEL]["63"][0]["poll"])
    if (8 * old["post8"] + prior.RING_WRAP != timing["stage63_including_wrap"] or
            prior.repeated_media(calendar, 57) != example["window"]["raw"]):
        raise ValueError("frozen prefix price changed")
    steps = horizon["steps"][PANEL]
    counts = Counter(s["reads"] for s in steps) + Counter(s["terminal"] for s in steps if s["terminal"])
    if len(steps) != 535 or counts != {int(k): v for k, v in horizon["retained_loads"].items()}:
        raise ValueError("publication panel changed")
    replay = depth["step_gain_count_vs_fixed8"]
    fixed, retained = replay["fixed"][PANEL], replay["retained"][PANEL]
    if retained["2"] != [s["gain"] for s in steps]:
        raise ValueError("mismatched depth and horizon panels")
    contrasts = [r-f for r, f in zip(retained["4"], fixed["4"], strict=True)]
    lift = [r4-r2 for r4, r2 in zip(retained["4"], retained["2"], strict=True)]
    example_idx = next(i for i, s in enumerate(steps) if (s["fold"], s["step"]) ==
                       (example["fold"], example["step"]))

    def evaluate(scenario, details=False):
        by_count = {n: [list_cost(n, p, calendar, old, scenario) for p in bands]
                    for n in counts}
        cost = {n: mean(row["delta"] for row in rows) for n, rows in by_count.items()}
        post = {n: mean(row["post_delta"] for row in rows) for n, rows in by_count.items()}
        changes = [cost[s["reads"]] + post[s["reads"]] +
                   (cost[s["terminal"]] if s["terminal"] else 0) for s in steps]
        margins = [(g - delta) * MS for g, delta in zip(contrasts, changes, strict=True)]
        overall = dict(margin_ms=mean(margins), losing_tokens=sum(x < 0 for x in margins))
        if not details:
            return overall
        folds = {}
        for i in sorted({s["fold"] for s in steps}):
            ids = [j for j, row in enumerate(steps) if row["fold"] == i]
            reads = [steps[j]["reads"] for j in ids]
            folds[i] = dict(tokens=len(ids), reads=[min(reads), max(reads)],
                            mean_reads=mean(reads), histogram=dict(sorted(Counter(reads).items())),
                            terminal=steps[ids[-1]]["terminal"],
                            frozen_ms=mean(contrasts[j] for j in ids)*MS,
                            margin_ms=mean(margins[j] for j in ids),
                            losing_tokens=sum(margins[j] < 0 for j in ids))
        return dict(**overall, scenario=asdict(scenario), folds=folds,
                    late=[sum(counts[n] for n, rows in by_count.items() if rows[i]["retries"])
                          for i in range(len(bands))],
                    spilled=sum(c for n, c in counts.items() if n + min(n, scenario.split) > CAPACITY),
                    witness=by_count[57], full=by_count[63],
                    witness_margin_ms=margins[example_idx],
                    mean_correction_ms=mean(changes)*MS,
                    mean_depth2_vs_fixed8_ms=mean(s["gain"]-c for s,c in zip(steps,changes,strict=True))*MS)

    floor = measured["metrics"]["min_mb_s"]
    af = Scenario()
    cases = {"af": af, "af_flat_prepare": replace(af, flat_preparation=True),
             "af_ring0": replace(af, start=0), "af_ring63": replace(af, start=63),
             "af_no_post_delta": replace(af, charge_post_delta=False),
             "observed_floor": replace(af, rate=floor),
             "censored_prefix": replace(af, right_edge=True, censored_prefix=True),
             "12p5": replace(af, rate=12.5), "10p3": replace(af, rate=10.3),
             "floor_right_edge": replace(af, rate=floor, right_edge=True),
             "af_prior_pressure": replace(af, pressure_scale=timing["sweeps"][0]["pressure"] /
                                                          mean(p.pressure for p in bands)),
             "floor_split1": replace(af, rate=floor, split=1),
             "floor_split8": replace(af, rate=floor, split=8),
             "12p5_split8": replace(af, rate=12.5, split=8)}
    results = {name: evaluate(case, True) for name, case in cases.items()}
    if any(abs(x["new"]-pair["added"]) > 1e-6
           for x, pair in zip(results["af"]["full"], measured["pairs"], strict=True)):
        raise ValueError("63-job measured partition does not close")
    thresholds = {}
    for haircut, chooser_ms in ((0, 0), (0, 1), (.25, 1), (.5, 1)):
        label = f"discount_{haircut}_chooser_{chooser_ms}"
        reservation = haircut*mean(lift)*MS + chooser_ms
        thresholds[label] = dict(
            reserved_ms=reservation,
            minimum_rate=cutoff(lambda r: evaluate(replace(af, rate=r))["margin_ms"] >= reservation, 8, 16),
            combinations={})
        for rate in (floor, 12.5):
            for leading in (False, True):
                for fragment_ms in (0, 2):
                    key = f"{rate:.2f}_{'leading' if leading else 'trailing'}_{fragment_ms}ms"
                    candidates = ((n, evaluate(replace(af, rate=rate, split=n, leading=leading,
                                                       fragment_ms=fragment_ms)))
                                  for n in range(64))
                    crossing = next(((n, r["margin_ms"]-reservation) for n,r in candidates
                                     if r["margin_ms"] < reservation), None)
                    thresholds[label]["combinations"][key] = crossing
    per_prompt_rate = {i: cutoff(lambda r: evaluate(replace(af, rate=r), True)["folds"][i]["margin_ms"] >= 0,
                                 8, 16) for i in results["af"]["folds"]}
    return dict(witness=example, old=old, per_prompt_minimum_rate=per_prompt_rate, calibration=[asdict(p) for p in bands],
                measured=measured["metrics"], frozen_margin_ms=mean(contrasts)*MS,
                retained_depth_lift_ms=mean(lift)*MS, counts=dict(counts),
                cases=results, thresholds=thresholds,
                scope="Timing transfer only. Completion censored; fragmentation sensitivity preserves paid payload and saved usefulness.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(analyze(parser.parse_args().evidence), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
