"""Reprice only the frozen v6 retained-list projection and observed HEAD handoff."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from math import ceil
from pathlib import Path
from statistics import mean

from .image_c_sd import EXPERT_BYTES, PI_PAGE_BYTES, RING_SLOTS
from .image_c_sd_gate import IDLE_COUNT
from .projection_tick import TICK_HZ
from .v6_window import ring_cuts

MS = 1000 / TICK_HZ
PAGE = PI_PAGE_BYTES
POLL = 350
VISIBLE = 200
RING_WRAP = 350
PROFILE = "resident1"
EARLY = Path("console-cycle-20261227")
HORIZON = EARLY / "search/horizon/search.json"
DEPTH = EARLY / "search/depth/search.json"
JUMP = EARLY / "v6/early-window/measured/score.json"
BANK = EARLY / "prefetch/bank-test"
RAM = 8 << 20


@dataclass(frozen=True)
class Sweep:
    ticks: int
    pi: tuple
    cpu_end: int

    def covered(self, start, end):
        return sum(max(0, min(end, hi) - max(start, lo)) for lo, hi in self.pi)

    def metrics(self):
        gaps = [b[0] - a[1] for a, b in zip(self.pi, self.pi[1:])]
        return dict(sweep=self.ticks, pi_count=len(self.pi), pi_brackets=self.covered(0, self.ticks),
                    max_internal_gap=max(gaps), last_pi_join=self.pi[-1][1],
                    tail_after_join=self.ticks - self.pi[-1][1], after_last_compute=self.ticks - self.cpu_end)


def read_sweeps(capture):
    sweeps = []
    for case in capture["cases"]:
        if case["mode"] != "adjusted":
            continue
        bands = case["bands"]
        parts = [p for b in bands for p in b["parts"]]
        pi = tuple((p["launch_lo"], p["join_hi"]) for p in parts)
        if (not case["ok"] or len(bands) != 250 or len(pi) != 446
                or any(not 0 <= a < b <= case["total"] for a, b in pi)
                or any(a[1] > b[0] for a, b in zip(pi, pi[1:]))
                or sum(p["bytes"] for p in parts) != 250 * 104448):
            raise ValueError("need the accepted full adjusted projection brackets")
        sweeps.append(Sweep(case["total"], pi, bands[-1]["compute_hi"]))
    if len(sweeps) != 2:
        raise ValueError("need both adjusted passes")
    return sweeps


def independent_prices(capture, bank, score):
    """Transfer a positive-only observed launch/wait sensitivity, not a PI coefficient."""
    names = ("serial0", "overlap1", "overlap2", "serial3")
    if (tuple(c["case"] for c in capture["cases"]) != names or
            not capture["trace_usable"] or not bank["trace_usable"]):
        raise ValueError("expected the matched independent passes")
    prices = []
    guards = []
    for serial, overlap in ((0, 1), (3, 2)):
        a, b = [capture["cases"][i] for i in (serial, overlap)]
        aa, bb = a["dense"]["bands"], b["dense"]["bands"]
        if len(aa) != 64 or len(bb) != 64 or b["poll_total"] != 1:
            raise ValueError("different dense/poll schedule")
        deltas = []
        for x, y in zip(aa, bb, strict=True):
            if [(p["offset"], p["bytes"]) for p in x["parts"]] != [
                    (p["offset"], p["bytes"]) for p in y["parts"]]:
                raise ValueError("independent arms issued different PI work")
            deltas.append(y["launch"] + y["wait"] - x["launch"] - x["wait"])
        guards.append(b["first_poll"] - b["dense_end"])
        pi = sum(p["join_hi"] - p["launch_lo"] for band in bb for p in band["parts"])
        charge = sum(max(0, x) for x in deltas)
        prices.append(dict(pair=[a["case"], b["case"]], dense_delta=b["dense_count"]-a["dense_count"],
                           signed_pi_launch_wait=sum(deltas), positive_pi_launch_wait=charge,
                           pi_brackets=pi, pressure=charge/pi))
    if {c["case"] for c in bank["cases"]} != {r["case"] for r in score["runs"]}:
        raise ValueError("bank capture differs from its accepted score")
    poll_width = [p["hi"]-p["lo"] for c in bank["cases"] for p in c["polls"]]
    guards += [c["first_poll"]-c["dense_end"] for c in bank["cases"]]
    if min(guards) < 0 or max(poll_width) > POLL:
        raise ValueError("expected dense-idle polling within the accepted per-read price")
    return dict(pairs=prices, pressure=max(x["pressure"] for x in prices), guard=max(guards),
                poll_width_range=[min(poll_width), max(poll_width)],
                bank_dense_delta_ms={name: row["mean"]["dense"] for name,row in score["contrast"].items()},
                bank_wait_delta_ms={name: row["mean"]["wait"] for name,row in score["contrast"].items()},
                bank_last_raw_to_observed_ms=[
                    min(r["actual"]["observation_lag"] for r in score["runs"] if r["case"][1] == "4"),
                    max(r["actual"]["observation_lag"] for r in score["runs"] if r["case"][1] == "4")],
                bank_final_poll_tail_ms=[
                    min(r["actual"]["after_dense"] for r in score["runs"] if r["case"][1] == "4"),
                    max(r["actual"]["after_dense"] for r in score["runs"] if r["case"][1] == "4")])


def repeated_media(calendar, jobs):
    if not 0 <= jobs <= RING_SLOTS:
        raise ValueError("one publication needs an empty ring entry")
    groups, rest = divmod(jobs, len(calendar))
    return groups * calendar[-1] + (calendar[rest - 1] if rest else 0)


@dataclass(frozen=True)
class Scenario:
    pressure: float = 0
    guard: int = 0
    starts_late: int = 0
    rate_mb_s: float | None = None
    archived_stress: int = 0
    defer_publication: bool = False


def handoff(sweep, media, jobs, scenario, post_ticks=0):
    """Use Count from sweep start. No cart control or expert PI in the sweep."""
    if jobs == 0:
        return dict(extra=0, projection=0, retries=0, handoff_extra=0, slack=None)
    moved_post = post_ticks if scenario.defer_publication else 0
    publication = sweep.ticks + moved_post if scenario.defer_publication else 0
    if scenario.rate_mb_s is not None:
        media = max(media, ceil(jobs * PAGE / scenario.rate_mb_s * TICK_HZ / 1e6))
    if scenario.archived_stress:
        level = scenario.archived_stress
        raw = ceil(2 * level / MS) + ceil(media * (1 + level * .1))
        pressure = ceil(min(media * (1 + level * .1), sweep.covered(0, sweep.ticks)) * level * .01)
    else:
        begin = publication + scenario.starts_late
        raw = begin + media
        pressure = ceil(sweep.covered(begin, raw) * scenario.pressure)
    # Move the already charged descriptor/doorbell budget across the sweep.
    # It appears in the handoff timestamps, but enters the token wall once.
    visible = raw + VISIBLE
    sweep_end = sweep.ticks + pressure
    first_poll = max(sweep_end, publication) + scenario.guard
    period = POLL + IDLE_COUNT
    retries = max(0, ceil((visible-first_poll) / period))
    first_success = first_poll + retries * period
    observed = first_success + POLL
    return dict(publication=publication, raw=raw, visible=visible, first_poll=first_poll,
                successful_poll=first_success, observed=observed, projection=pressure,
                retries=retries, slack=sweep_end-visible, handoff_extra=observed-sweep_end-POLL,
                moved_post=moved_post, extra=observed-sweep.ticks-POLL-moved_post)


def witness(horizon):
    """Validate the saved placement/ownership witness without using it to choose jobs."""
    saved = horizon["trace"]
    trace = saved["profiles"][PROFILE]
    head, next_layer = trace["events"][:2]
    fixed, old, write = ([p["cart"] for p in trace[name]]
                         for name in ("static", "retained", "early"))
    post = trace["reusable"]
    base = 0x02e60000
    end = 0x03800000
    expected = list(range(base, end, PAGE))
    cuts = ring_cuts(head["first"], len(write))
    if (len(fixed) != 6 or len(old)+len(write) != 63 or len(post) != 8
            or sorted(fixed+old+write+post) != expected
            or sorted(fixed) != expected[:6] or sorted(post) != expected[-8:]
            or sorted(old+write) != expected[6:-8]
            or not trace["cold_scratch"][1] <= base or len(write) > RING_SLOTS
            or [list(c) for c in cuts] != head["cuts"]
            or head["first"]+len(write) != head["observed"]
            or head["observed"]+len(post) != next_layer["post_input_head"]
            or [list(c) for c in ring_cuts(head["observed"], len(post))] != next_layer["cuts"]):
        raise ValueError("saved ring or cart witness changed")
    pi = trace["first_layer_pi"]
    if any(sum(p["size"] for band in k["bands"] for p in band) != EXPERT_BYTES for k in pi):
        raise ValueError("saved routed PI footprint changed")
    ram = horizon["summary"]["retain"]["rdram"]
    if not 0 < ram <= RAM:
        raise ValueError("frozen working set exceeds RDRAM")
    return dict(fold=saved["fold"], step=saved["step"], jobs=len(write), retained=len(old),
                fixed=len(fixed), post_input=len(post), cart=[base,end], scratch=trace["cold_scratch"],
                rdram=ram, spare=RAM-ram, posted_dma_bytes=[16*n for _,n in cuts], cuts=cuts,
                first=head["first"], observed=head["observed"], next_head=next_layer["post_input_head"],
                first_layer_drained=next_layer["drained"], hot=[dict(key=k["key"], pages=k["hot"]) for k in pi],
                pi_fragments=sum(len(band) for k in pi for band in k["bands"]),
                retained_post_count=trace["window"]["post"], wrap_count=RING_WRAP,
                window=trace["window"])


def summarize(steps, costs, example, depth_pair):
    exposed = [costs[s["reads"]]["extra"] + costs[s["terminal"]]["extra"] for s in steps]
    gains = [s["gain"]-x for s,x in zip(steps, exposed, strict=True)]
    depth = [value-x for value,x in zip(depth_pair, exposed, strict=True)]
    late = sum(bool(costs[n]["retries"]) for s in steps for n in (s["reads"], s["terminal"]))
    idx = next(i for i,s in enumerate(steps) if (s["fold"],s["step"]) == (example["fold"],example["step"]))
    return dict(mean_gain_ms=mean(gains)*MS, mean_depth4_vs_fixed4_ms=mean(depth)*MS,
                mean_extra_ms=mean(exposed)*MS, p95_extra_ms=sorted(exposed)[ceil(.95*len(steps))-1]*MS,
                slower=sum(g<0 for g in gains), late_lists=late, witness_gain_ms=gains[idx]*MS,
                witness=costs[example["jobs"]], full_list=costs[63])


def analyze(root):
    def read(path):
        return json.loads((root / path).read_text())
    horizon, depth = read(HORIZON), read(DEPTH)
    full = read("pi-full-resident-measured/comparison.json")
    sweeps = read_sweeps(full)
    sweep = sweeps[0]
    prices = independent_prices(read("pi-sd-mixed-measured/comparison.json"),
                                read(BANK / "measured/comparison.json"), read(BANK / "measured/score.json"))
    donors = read(JUMP)
    calendar = donors["media"]["j"][PROFILE]["8"]
    example = witness(horizon)
    if (len(calendar) != 8 or sorted(set(calendar)) != calendar
            or repeated_media(calendar, example["jobs"]) != example["window"]["raw"]
            or horizon["head"][PROFILE]["63"][0]["raw"] != repeated_media(calendar, 63)):
        raise ValueError("frozen A/F service-price identity changed")
    steps = horizon["steps"][PROFILE]
    counts = Counter(s["reads"] for s in steps) + Counter(s["terminal"] for s in steps if s["terminal"])
    expected = {int(n): count for n,count in horizon["retained_loads"].items()}
    # A zero in the terminal field is also the non-terminal sentinel.
    if (len(steps) != 535 or sum(counts.values()) != 542 or counts != expected):
        raise ValueError("retained load histogram or terminal charges changed")
    replay = depth["step_gain_count_vs_fixed8"]
    if replay["retained"][PROFILE]["2"] != [s["gain"] for s in steps]:
        raise ValueError("depth comparison is not paired with the frozen horizon")
    depth_pair = [a-b for a,b in zip(replay["retained"][PROFILE]["4"],
                                     replay["fixed"][PROFILE]["4"], strict=True)]
    measured = Scenario(pressure=prices["pressure"], guard=prices["guard"])
    scenarios = {
        "frozen": Scenario(),
        "archived_plus20": Scenario(archived_stress=2),
        "transferred_pi": measured,
        **{f"launch_slip_{m}ms": Scenario(measured.pressure, measured.guard, ceil(m/MS))
           for m in (150,225,250)},
        **{f"scattered_{str(r).replace('.','_')}_mb_s": Scenario(measured.pressure, measured.guard,
                                                               rate_mb_s=r)
           for r in (16,14,12.5,10.3)},
        "scattered_14_with_50ms_slip": Scenario(measured.pressure, measured.guard, ceil(50/MS), 14),
        "deferred_until_sweep_return": Scenario(guard=measured.guard, defer_publication=True),
    }
    outcomes = {}
    post_per_eight = horizon["head"][PROFILE]["8"][0]["post"]
    for name, scenario in scenarios.items():
        costs = {n: handoff(sweep, repeated_media(calendar, n), n, scenario,
                            post_ticks=ceil(n/8)*post_per_eight) for n in counts}
        if name == "archived_plus20" and any(
                s["gain"]-costs[s["reads"]]["extra"]-costs[s["terminal"]]["extra"] != s["gain_20"]
                for s in steps):
            raise ValueError("archived stress comparison changed")
        outcomes[name] = dict(scenario=asdict(scenario), **summarize(steps, costs, example, depth_pair))
    return dict(witness=example, full_projection_count=full["adjusted"]["with_prep_kernel_activation_and_merge"],
                sweeps=[s.metrics() for s in sweeps], independent=prices, outcomes=outcomes,
                donors=dict(calendar=calendar, eight_job_stage_and_post=[
                    x["stage"]+x["post"] for x in donors["cases"] if x["jobs"] == 8]),
                panel=dict(steps=len(steps), publications=sum(counts.values()),
                           descriptors=sum(n*count for n,count in counts.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="existing image-c-sd-overlap evidence root")
    args = parser.parse_args()
    print(json.dumps(analyze(args.evidence), indent=2))


if __name__ == "__main__":
    main()
