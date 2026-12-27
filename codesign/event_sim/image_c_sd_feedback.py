"""Opt-in image C transport feedback sensitivity fitted to zero-background cases."""

import argparse
import json
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from itertools import accumulate
from math import ceil, isfinite
from pathlib import Path

from . import image_c_sd as sd

JOBS = sd.EXPERT_BYTES // sd.JOB_BYTES
IDLE_COUNT = sd.ticks(50)
SECTOR_BYTES = 512
SHORT_SECTORS = sd.JOB_BYTES // SECTOR_BYTES
DESCRIPTOR_CASES = {
    "short16": (SHORT_SECTORS,) * JOBS,
    "natural_band": tuple(size // SECTOR_BYTES for size in sd.EXPERT_BANDS),
    "uniform204": (204,) * 12,
}


@dataclass(frozen=True)
class EffectiveCosts:
    initial_publish: int
    refill_base: float
    refill_per_job: float
    poll: int
    idle: int
    iteration: int
    first_advance: int
    job_spacing: float

    def publish(self, sent, jobs):
        if sent == 0:
            return self.initial_publish - round((sd.RING_SLOTS - jobs) * self.refill_per_job)
        return round(self.refill_base + self.refill_per_job * jobs)


@dataclass(frozen=True)
class PIHostOccupancy:
    """Replace the generic PI setup and add host work on ordinary PI turns."""

    setup: int
    acknowledge: int
    turn_gap: int

    def __post_init__(self):
        if any(type(value) is not int or value < 0
               for value in (self.setup, self.acknowledge, self.turn_gap)):
            raise ValueError("expected nonnegative integer host occupancy Counts")


def fit_no_background(sample, *, poll_phase=0.5):
    """Estimate effective runnable progress, not the card's completion timestamps."""
    if (sample["background_bytes"] != 0 or sample["head_batches"] != JOBS
            or not 0 <= poll_phase <= 1):
        raise ValueError("fit requires zero background, singleton HEAD and poll phase in [0, 1]")
    initial = sample["first_published"]
    poll = round(sample["observe"] / sample["polls"])
    # No-bg HEAD batches contain one descriptor. The initial endpoint also
    # includes case entry, so this division only approximates split refills.
    single = (sample["issue"] - initial) / (JOBS - sd.RING_SLOTS)
    per_job = (initial - single) / (sd.RING_SLOTS - 1)
    band_parts = sum(
        len(tuple(sd._bench_parts(sd.BENCH_SCRATCH_OFFSET + sum(sd.EXPERT_BANDS[:i]), size)))
        for i, size in enumerate(sd.EXPERT_BANDS)
    )
    idle_count = sample["polls"]
    if not sd.BENCH_CASES[sample["case"]]:
        # One trailing burst is a useful approximation to the work that
        # follows the last outstanding-HEAD poll in the no-bg band control.
        idle_count -= band_parts - 1
    iteration = max(0, round((sample["other"] - idle_count * IDLE_COUNT)
                             / (idle_count + band_parts)))
    first = sample["first_head"] - initial
    first -= round(poll_phase * (IDLE_COUNT + poll + iteration))
    return EffectiveCosts(initial, single - per_job, per_job, poll, IDLE_COUNT, iteration,
                          first, (sample["final_head"] - sample["first_head"]) / (JOBS - 1))


def simulate(cost, *, full_bundle, background_burst, background_bytes=sd.BENCH_BACKGROUND_BYTES,
             consumer_count_per_equivalent=0, consumer_ticks=None, join_mode="legacy",
             overlap_cpu_count=0, overlap_pi_count=0, join_control_count=0, host_occupancy=None,
             descriptor_sectors=DESCRIPTOR_CASES["short16"], fixed_descriptor_count=0):
    """Run publish, one PI or idle slot, poll, then ready-band CPU service.

    Paired modes can launch one background request before CPU service and poll
    after both operations finish. The card service law is shared across modes.
    """
    if background_burst not in (16*1024, 32*1024, sd.PI_CHUNK_BYTES):
        raise ValueError("expected background burst of 16, 32 or 64 KiB")
    if (type(background_bytes) is not int or not 0 <= background_bytes <= sd.BENCH_BACKGROUND_BYTES
            or background_bytes % background_burst):
        raise ValueError("expected whole background bursts totaling at most 2 MiB")
    if type(consumer_count_per_equivalent) is not int or consumer_count_per_equivalent < 0:
        raise ValueError("expected nonnegative Count per 128×768 equivalent")
    if consumer_ticks is not None and consumer_count_per_equivalent:
        raise ValueError("use either per-band consumer Counts or the equivalent-size proxy")
    if join_mode not in ("legacy", "serial", "overlap"):
        raise ValueError("expected legacy, serial or overlap scheduling")
    if any(type(n) is not int or n < 0
           for n in (overlap_cpu_count, overlap_pi_count, join_control_count)):
        raise ValueError("expected nonnegative join sensitivity Counts")

    cuts, consumers_by_band = sd._layout(sd.EXPERT_BANDS, consumer_ticks)
    if (any(type(n) is not int or not 1 <= n <= 256 for n in descriptor_sectors)
            or sum(descriptor_sectors) * SECTOR_BYTES != sd.EXPERT_BYTES):
        raise ValueError("descriptors must cover the expert in units of 1 to 256 sectors")
    if (not isfinite(fixed_descriptor_count)
            or not 0 <= fixed_descriptor_count < cost.job_spacing):
        raise ValueError("fixed descriptor cost must be below the fitted short-job service")
    descriptor_ends = tuple(accumulate(n * SECTOR_BYTES for n in descriptor_sectors))
    needed = [len(descriptor_ends) if full_bundle else bisect_left(descriptor_ends, cut) + 1
              for cut in cuts]
    per_sector = (cost.job_spacing - fixed_descriptor_count) / SHORT_SECTORS
    if consumer_count_per_equivalent:
        # 64×768 gate/up is half an equivalent. 64×512 down is one third.
        consumers_by_band = tuple(
            ceil(consumer_count_per_equivalent / (2 if size == sd.GATE_BAND_BYTES else 3))
            for size in sd.EXPERT_BANDS
        )
    bursts = [
        (band, part, size)
        for band, (start, end) in enumerate(zip([0] + cuts[:-1], cuts))
        for part, (_, size) in enumerate(sd._bench_parts(sd.BENCH_SCRATCH_OFFSET + start, end - start))
    ]
    reached, heads, publications, expert, background, consumers = [], [], [], [], [], []
    ready, joined_background = [], []
    now = observed = next_expert = bg_sent = polls = issue_count = observe_count = 0
    empty_polls = batch_polls = last_join_end = 0
    setup = host_occupancy.setup if host_occupancy else 0
    ack = host_occupancy.acknowledge if host_occupancy else 0
    turn_gap = host_occupancy.turn_gap if host_occupancy else 0

    def pi_service(size):
        if host_occupancy is None:
            return sd._price_pi(size)
        return sd.ticks(size / sd.IMAGE_C_PI_MB_S)

    def poll():
        nonlocal now, observed, polls, observe_count, empty_polls, batch_polls
        if observed < len(reached):
            polls += 1
            observe_count += cost.poll
            now += cost.poll
            after = bisect_right(reached, now)
            empty_polls += after == observed
            batch_polls += after > observed + 1
            heads.extend([now] * (after - observed))
            observed = after

    while observed < len(descriptor_ends) or next_expert < len(bursts) or bg_sent < background_bytes:
        if now:
            now += cost.iteration
        sent = len(reached)
        jobs = min(len(descriptor_ends) - sent, sd.RING_SLOTS - (sent - observed))
        if jobs:
            before = now
            price = cost.publish(sent, jobs)
            issue_count += price
            now += price
            publications.append((sent, jobs, before, now))
            origin = max(now, reached[-1]) if reached else now
            if sent == 0:
                origin += cost.first_advance - cost.job_spacing
            if descriptor_sectors == DESCRIPTOR_CASES["short16"]:
                reached.extend((now + cost.first_advance + i * cost.job_spacing if sent == 0
                                else origin + (i + 1) * cost.job_spacing) for i in range(jobs))
            else:
                for sectors in descriptor_sectors[sent:sent + jobs]:
                    origin += fixed_descriptor_count + sectors * per_sector
                    reached.append(origin)

        completed_band = None
        if next_expert < len(bursts):
            band, part, size = bursts[next_expert]
            need = needed[band]
        if next_expert < len(bursts) and observed >= need:
            end = now + setup + pi_service(size) + ack
            expert.append((band, part, size, now, end))
            now = end + turn_gap
            next_expert += 1
            if next_expert == len(bursts) or bursts[next_expert][0] != band:
                completed_band = band
                ready.append(end)
        elif bg_sent < background_bytes:
            end = now + setup + pi_service(background_burst) + ack
            background.append((now, end))
            now = end + turn_gap
            bg_sent += background_burst
        else:
            now += cost.idle

        poll()
        if completed_band is not None and consumers_by_band[completed_band]:
            start = now
            service = consumers_by_band[completed_band]
            if join_mode != "legacy" and bg_sent < background_bytes:
                overlap = join_mode == "overlap"
                pi_end = now + setup + pi_service(background_burst)
                if overlap:
                    start += setup
                    service += overlap_cpu_count
                    pi_end += overlap_pi_count
                else:
                    start = pi_end + ack
                span = (now, pi_end)
                background.append(span)
                joined_background.append(span)
                bg_sent += background_burst
                now = max(pi_end, start + service) + join_control_count + (ack if overlap else 0)
                last_join_end = now
            else:
                now = start + service
            consumers.append((start, start + service))
            if join_mode != "legacy":
                poll()

    return {
        "first_pi_start": expert[0][-2],
        "background_before_first_pi": sum(end <= expert[0][-2] for _, end in background),
        "first_ready": ready[0],
        "last_ready": ready[-1],
        "first_head": heads[0],
        "seventh_head": heads[6],
        "final_head": heads[-1],
        "issue_count": issue_count,
        "observe_count": observe_count,
        "polls": polls,
        "empty_polls": empty_polls,
        "batch_polls": batch_polls,
        "total": now,
        "consumer_spans": consumers,
        "band_ready_ticks": ready,
        "expert_pi": expert,
        "background_pi": background,
        "joined_background": joined_background,
        "last_join_end": last_join_end,
        "publish_spans": publications,
        "observed_ticks": heads,
    }


def predictions(comparison, consumer_count):
    """Freeze controls across the four zero-bg fits and three idle poll phases."""
    samples = comparison["samples"]
    results = []
    metrics = ("first_pi_start", "background_before_first_pi", "first_ready", "last_ready",
               "seventh_head", "final_head", "issue_count", "observe_count", "polls", "total")
    for source in samples:
        if source["background_bytes"]:
            continue
        for phase in (0, 0.5, 1):
            cost = fit_no_background(source, poll_phase=phase)
            arms = []
            cases = [(0, 64, 0)] + [
                (sd.BENCH_BACKGROUND_BYTES, kib, service)
                for kib in (16, 32, 64) for service in (0, consumer_count)
            ]
            for background_bytes, kib, service in dict.fromkeys(cases):
                for full in (False, True):
                    run = simulate(cost, full_bundle=full, background_burst=kib*1024,
                                   background_bytes=background_bytes,
                                   consumer_count_per_equivalent=service)
                    arms.append(dict(full_bundle=full, background_bytes=background_bytes,
                                     background_kib=kib, consumer_count_per_equivalent=service,
                                     **{key: run[key] for key in metrics}))
            results.append(dict(source=source["case"], poll_phase=phase, costs=asdict(cost), arms=arms))
    if not results:
        raise ValueError("expected zero-background receipts")
    return dict(evidence="SIM-EFFECTIVE-ZERO-BACKGROUND-FIT", count_hz=sd.TICK_HZ, fits=results)


def checksum_predictions(comparison, counts, *, background_sweep=False, host_occupancy=None):
    """Pair identical transport arms with and without calibrated CPU checksum work."""
    if len(counts) == 2:
        counts = tuple(counts[0] if size == sd.GATE_BAND_BYTES else counts[1]
                       for size in sd.EXPERT_BANDS)
    _, counts = sd._layout(sd.EXPERT_BANDS, counts)
    if not any(counts):
        raise ValueError("expected a nonzero calibrated consumer span")
    metrics = ("first_pi_start", "background_before_first_pi", "first_ready", "last_ready",
               "seventh_head", "final_head",
               "issue_count", "observe_count", "polls", "empty_polls", "batch_polls", "total")
    fits = []
    for source in comparison["samples"]:
        if source["background_bytes"]:
            continue
        for phase in (0, 0.5, 1):
            cost = fit_no_background(source, poll_phase=phase)
            arms = []
            cases = (((0, 32), (1 << 20, 32), (3 << 19, 32), (2 << 20, 32))
                     if background_sweep else ((0, 64), (sd.BENCH_BACKGROUND_BYTES, 16),
                                               (sd.BENCH_BACKGROUND_BYTES, 32),
                                               (sd.BENCH_BACKGROUND_BYTES, 64)))
            for bg, kib in cases:
                for full in (False, True):
                    control, checked = [
                        simulate(cost, full_bundle=full, background_burst=kib*1024,
                                 background_bytes=bg, consumer_ticks=work, host_occupancy=host_occupancy)
                        for work in (None, counts)
                    ]
                    arm = dict(
                        background_bytes=bg, background_kib=kib, full_bundle=full,
                        control={key: control[key] for key in metrics},
                        checksum={key: checked[key] for key in metrics},
                        delta={key: checked[key] - control[key] for key in metrics},
                        control_band_ready_ticks=control["band_ready_ticks"],
                        control_head_ticks=control["observed_ticks"],
                        checksum_band_ready_ticks=checked["band_ready_ticks"],
                        checksum_head_ticks=checked["observed_ticks"],
                        checksum_consumer_spans=checked["consumer_spans"],
                    )
                    if background_sweep:
                        arm["control_completion"] = completion(control)
                        arm["checksum_completion"] = completion(checked)
                    arms.append(arm)
            fits.append(dict(source=source["case"], poll_phase=phase, costs=asdict(cost), arms=arms))
    if not fits:
        raise ValueError("expected zero-background receipts")
    result = dict(evidence="SIM-FROZEN-CHECKSUM-RESPONSE", count_hz=sd.TICK_HZ,
                  resident_consumer_ticks=counts, total_consumer_count=sum(counts), fits=fits)
    if host_occupancy is not None:
        result.update(evidence="SIM-HOST-OCCUPANCY-SENSITIVITY", host_occupancy=asdict(host_occupancy))
    return result


def completion(run):
    """Partition case wall after the final expert PI, checksum and paired join."""
    end = max(run["last_ready"], run.get("last_join_end", 0))
    if run["consumer_spans"]:
        end = max(end, run["consumer_spans"][-1][-1])
    tail = [(start, stop) for start, stop in run["background_pi"] if start >= end]
    busy = sum(stop - start for start, stop in tail)
    return dict(expert_or_consumer_end=end, tail_background_requests=len(tail),
                tail_background_pi_count=busy, tail_other_count=run["total"] - end - busy)


def overlap_controls(comparison, counts, *, host_occupancy=None):
    """Matched post-band scheduling with 2 MiB background at 32 KiB."""
    if len(counts) == 2:
        counts = tuple(counts[0] if size == sd.GATE_BAND_BYTES else counts[1]
                       for size in sd.EXPERT_BANDS)
    _, counts = sd._layout(sd.EXPERT_BANDS, counts)
    if not all(counts):
        raise ValueError("expected nonzero CPU service for every band")

    fits = []
    for source in comparison["samples"]:
        if source["background_bytes"]:
            continue
        for phase in (0, 0.5, 1):
            cost = fit_no_background(source, poll_phase=phase)
            arms = {}
            for name, mode, cpu, pi, common in (
                ("legacy", "legacy", 0, 0, 0), ("serial", "serial", 0, 0, 0),
                ("overlap", "overlap", 0, 0, 0),
                ("overlap_pi_10000", "overlap", 0, 10_000, 0),
                ("overlap_cpu_5000", "overlap", 5_000, 0, 0),
                ("overlap_cpu_15000", "overlap", 15_000, 0, 0),
                ("overlap_cpu_30000", "overlap", 30_000, 0, 0),
                ("serial_join_500", "serial", 0, 0, 500),
                ("overlap_join_500", "overlap", 0, 0, 500),
            ):
                run = simulate(cost, full_bundle=False, background_burst=32*1024,
                               consumer_ticks=counts, join_mode=mode, overlap_cpu_count=cpu,
                               overlap_pi_count=pi, join_control_count=common,
                               host_occupancy=host_occupancy)
                keys = ("total", "first_ready", "last_ready", "final_head", "polls", "empty_polls",
                        "observe_count", "issue_count", "background_before_first_pi")
                arms[name] = dict(completion(run), **{key: run[key] for key in keys},
                                  joined_requests=len(run["joined_background"]),
                                  overlap_cpu_count_per_join=cpu, overlap_pi_count_per_join=pi,
                                  join_control_count_per_join=common)
            fits.append(dict(source=source["case"], poll_phase=phase, arms=arms))
    if not fits:
        raise ValueError("expected zero-background receipts")
    result = dict(evidence="SIM-FROZEN-PAIRED-CHECKSUM-PI-OVERLAP", count_hz=sd.TICK_HZ,
                  resident_consumer_ticks=counts, fits=fits)
    if host_occupancy is not None:
        result.update(evidence="SIM-HOST-OCCUPANCY-SENSITIVITY", host_occupancy=asdict(host_occupancy))
    return result


def descriptor_controls(comparison, *, fixed_counts=(0, 6000, 12000)):
    """Explore SD command amortization with unchanged expert bytes and PI cuts."""
    cuts, _ = sd._layout(sd.EXPERT_BANDS, None)
    layouts = {}
    for name, sectors in DESCRIPTOR_CASES.items():
        ends = list(accumulate(sectors))
        fences = [bisect_left(ends, cut // SECTOR_BYTES) for cut in cuts]
        layouts[name] = dict(sectors=sectors, band_jobs=[i + 1 for i in fences],
                             overread_sectors=[ends[i] - cut // SECTOR_BYTES
                                               for i, cut in zip(fences, cuts)])
    fits = []
    for sample in comparison["samples"]:
        if sample["background_bytes"]:
            continue
        for phase in (0, 0.5, 1):
            cost = fit_no_background(sample, poll_phase=phase)
            for fixed in fixed_counts:
                arms = {}
                for name, sectors in DESCRIPTOR_CASES.items():
                    arms[name] = {}
                    for full in (False, True):
                        run = simulate(cost, full_bundle=full, background_burst=32*1024,
                                       background_bytes=0, descriptor_sectors=sectors,
                                       fixed_descriptor_count=fixed)
                        fields = ("first_pi_start", "first_ready", "final_head", "total",
                                  "issue_count", "observe_count", "polls", "band_ready_ticks",
                                  "observed_ticks")
                        arms[name]["full_bundle" if full else "per_band"] = dict(
                            **{key: run[key] for key in fields}, bursts=len(run["expert_pi"]),
                            publication_batches=len(run["publish_spans"]))
                fits.append(dict(source=sample["case"], poll_phase=phase,
                                 fixed_descriptor_count=fixed, arms=arms))
    if not fits:
        raise ValueError("expected zero-background receipts")
    return dict(evidence="SIM-DESCRIPTOR-AMORTIZATION-SENSITIVITY", count_hz=sd.TICK_HZ,
                layouts=layouts, fits=fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path, help="verified scripts/q8_sd_replay.py summary")
    consumers = parser.add_mutually_exclusive_group()
    consumers.add_argument("--consumer-count", type=int, default=0,
                           help="synchronous CPU occupancy per 128×768 equivalent")
    consumers.add_argument("--checksum-counts", type=int, nargs="+", metavar="COUNT",
                           help="calibrated gate/up and down Counts, or 28 calibrated band Counts")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--background-sweep", action="store_true",
                          help="price a 32 KiB stream at 0, 1, 1.5 and 2 MiB, including its tail")
    controls.add_argument("--overlap-controls", action="store_true",
                          help="compare paired serial and concurrent 32 KiB background after checksum bands")
    controls.add_argument("--descriptor-controls", action="store_true",
                          help="compare SD descriptor distributions with unchanged PI cuts")
    parser.add_argument("--pi-host-counts", type=int, nargs=3, metavar=("SETUP", "ACK", "TURN"),
                        help="sensitivity replacing PI setup and adding host gap on ordinary PI turns")
    args = parser.parse_args()
    if (args.background_sweep or args.overlap_controls) and args.checksum_counts is None:
        parser.error("optional controls require --checksum-counts")
    if args.pi_host_counts is not None and args.checksum_counts is None:
        parser.error("--pi-host-counts requires --checksum-counts")
    host = PIHostOccupancy(*args.pi_host_counts) if args.pi_host_counts is not None else None
    comparison = json.loads(args.comparison.read_text())
    if args.descriptor_controls:
        if args.checksum_counts is not None or args.consumer_count:
            parser.error("descriptor controls use the zero-consumer transport fixture")
        print(json.dumps(descriptor_controls(comparison), indent=2))
        return
    if args.overlap_controls:
        print(json.dumps(overlap_controls(comparison, args.checksum_counts,
                                          host_occupancy=host), indent=2))
        return
    result = (checksum_predictions(comparison, args.checksum_counts,
                                   background_sweep=args.background_sweep, host_occupancy=host)
              if args.checksum_counts is not None else predictions(comparison, args.consumer_count))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
