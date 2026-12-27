"""Opt-in Tick model for image C cold-expert release and PI contention."""

import argparse
import json
from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path

from .projection_tick import PI_SETUP_US, TICK_HZ
from .resource_dag import Task, schedule_tasks

EXPERT_BYTES = 1_253_376
GATE_BAND_BYTES = 52_224
DOWN_BAND_BYTES = 34_816
EXPERT_BANDS = (GATE_BAND_BYTES,) * 16 + (DOWN_BAND_BYTES,) * 12
JOB_BYTES = 16 * 512
RING_SLOTS = 63
PI_CHUNK_BYTES = 64 * 1024
IMAGE_C_PI_MB_S = 51.5
PROBE_JOBS = 16
PROBE_OBSERVED_US = 12_625


def ticks(us):
    if not isfinite(us) or us < 0:
        raise ValueError("expected finite nonnegative microseconds")
    return ceil(us * TICK_HZ / 1e6)


@dataclass(frozen=True)
class Costs:
    """Nonnegative Count service inputs, with serialized register/PI access."""

    media: int
    issue_per_job: int
    kick: int
    observe: int
    idle_poll: int

    def __post_init__(self):
        if any(type(cost) is not int or cost < 0 for cost in vars(self).values()):
            raise ValueError("expected nonnegative integer Count service")
        if not self.media or not self.idle_poll:
            raise ValueError("media and idle poll cadence must be positive")


def _bursts(size):
    while size:
        burst = min(PI_CHUNK_BYTES, size)
        yield burst
        size -= burst


def _price_pi(size):
    return ticks(PI_SETUP_US + size / IMAGE_C_PI_MB_S)


def _layout(bands, consumer_ticks):
    cuts = []
    for size in bands:
        if type(size) is not int or size <= 0:
            raise ValueError("bands must have positive byte lengths")
        cuts.append((cuts[-1] if cuts else 0) + size)
    if not cuts or cuts[-1] != EXPERT_BYTES:
        raise ValueError("bands must cover the entire expert")
    if consumer_ticks is not None and (
        len(consumer_ticks) != len(cuts)
        or any(type(c) is not int or c < 0 for c in consumer_ticks)
    ):
        raise ValueError("expected nonnegative consumer Count per band")
    return cuts, (0,) * len(cuts) if consumer_ticks is None else consumer_ticks


def compare(costs, *, bands=EXPERT_BANDS, background_bytes=0,
            consumer_ticks=None):
    """Replay full-bundle and observed-band fences on identical byte cuts.

    PI is nonpreemptive. Prioritize eligible expert PI over independent
    background PI, and sample head only between PI bursts or on idle polls.
    Consumer service, when supplied, is sequential with two staging slots.
    """
    cuts, consumers = _layout(bands, consumer_ticks)
    if type(background_bytes) is not int or background_bytes < 0:
        raise ValueError("expected nonnegative background bytes")
    return {
        "evidence": "SIM-UNVALIDATED",
        "count_hz": TICK_HZ,
        "expert_bytes": EXPERT_BYTES,
        "sectors": EXPERT_BYTES // 512,
        "jobs": EXPERT_BYTES // JOB_BYTES,
        "usable_ring_slots": RING_SLOTS,
        "band_end_bytes": cuts,
        "background_bytes": background_bytes,
        "consumer_priced": consumer_ticks is not None,
        "full_bundle": _schedule(costs, bands, cuts, consumers, background_bytes, True),
        "per_band": _schedule(costs, bands, cuts, consumers, background_bytes, False),
        "unpriced": [
            "consumer compute" if consumer_ticks is None else "additional consumer contention",
            "measured target media variance and retries", "PI restore and page handling",
            "destination/cache preparation and RDRAM contention", "integration setup and teardown",
        ],
    }


def _schedule(costs, bands, cuts, consumers, background_bytes, full_bundle):
    total = EXPERT_BYTES // JOB_BYTES
    background = iter(_bursts(background_bytes))
    bg_chunk = next(background, 0)
    media_done, issue_done, observed_at = [], [], []
    issue_spans, poll_spans, expert_pi, background_pi = [], [], [], []
    ready, consumer_start, consumer_end = [], [], []
    needed_jobs = [total if full_bundle else ceil(cut / JOB_BYTES) for cut in cuts]
    now = observed = band = 0
    expert_chunks = iter(_bursts(bands[0]))
    exp_chunk = next(expert_chunks)
    while observed < total or band < len(cuts) or bg_chunk:
        count = min(total - len(media_done), RING_SLOTS - (len(media_done) - observed))
        if count:
            start = now
            now += costs.kick + costs.issue_per_job * count
            issue_spans.append((start, now, count))
            tail = max(now, media_done[-1] if media_done else 0)
            for _ in range(count):
                issue_done.append(now)
                tail += costs.media
                media_done.append(tail)
        can_fetch = (band < len(cuts) and observed >= needed_jobs[band]
                     and (band < 2 or consumer_end[band - 2] <= now))
        if can_fetch:
            end = now + _price_pi(exp_chunk)
            expert_pi.append((now, end, exp_chunk))
            now = end
            exp_chunk = next(expert_chunks, 0)
            if not exp_chunk:
                ready.append(now)
                start = max(now, consumer_end[-1] if consumer_end else 0)
                consumer_start.append(start)
                consumer_end.append(start + consumers[band])
                band += 1
                if band < len(cuts):
                    expert_chunks = iter(_bursts(bands[band]))
                    exp_chunk = next(expert_chunks)
        elif bg_chunk:
            end = now + _price_pi(bg_chunk)
            background_pi.append((now, end, bg_chunk))
            now = end
            bg_chunk = next(background, 0)
        elif observed < total:
            now += costs.idle_poll
        elif band < len(cuts):
            now = consumer_end[band - 2]
        if observed < len(media_done):
            start = now
            # Sample immediately when the register read ends; refills see
            # only the completed prefix returned by that read.
            now += costs.observe
            done = bisect_right(media_done, now)
            poll_spans.append((start, now, done - observed))
            observed_at.extend([now] * (done - observed))
            observed = done
    return {
        "first_band_observed": observed_at[ceil(cuts[0] / JOB_BYTES) - 1],
        "bundle_observed": observed_at[-1],
        "band_sd_observed": [observed_at[ceil(cut / JOB_BYTES) - 1] for cut in cuts],
        "consumer_data_ready": ready,
        "consumer_start_known_work": consumer_start,
        "consumer_end_known_work": consumer_end,
        "known_wall": max(now, consumer_end[-1]),
        "issue_spans": issue_spans,
        "issue_done": issue_done,
        "media_done": media_done,
        "observed_at": observed_at,
        "poll_spans": poll_spans,
        "expert_pi": expert_pi,
        "background_pi": background_pi,
    }


def replay_observed(observed_ticks, *, bands=EXPERT_BANDS,
                    consumer_ticks=None):
    """Compare fences with externally observed descriptor visibility held fixed.

    Ticks share one origin. This diagnostic does not reschedule the historical
    polls or infer media service from observation. Streaming PI must be
    supplied as new downstream work, separate from the recorded observation.
    """
    cuts, consumers = _layout(bands, consumer_ticks)
    if (len(observed_ticks) != EXPERT_BYTES // JOB_BYTES
            or any(type(t) is not int or t < 0 for t in observed_ticks)
            or any(a > b for a, b in zip(observed_ticks, observed_ticks[1:]))):
        raise ValueError("expected one nondecreasing observed Count tick per descriptor")
    band_ready = [observed_ticks[ceil(cut / JOB_BYTES) - 1] for cut in cuts]
    result = {
        "evidence": "SIM-UNVALIDATED", "count_hz": TICK_HZ,
        "band_end_bytes": cuts, "band_sd_observed": band_ready,
        "bundle_observed": observed_ticks[-1],
        "consumer_priced": consumer_ticks is not None,
        "unpriced": ["counterfactual polling and refill", "PI contention and cache service"]
        + (["consumer compute"] if consumer_ticks is None else []),
    }
    for policy in ("full_bundle", "per_band"):
        tasks = []
        for i, size in enumerate(bands):
            deps = (f"pi.{i - 1}",) if i else ()
            if i >= 2:
                deps += (f"consumer.{i - 2}",)
            release = observed_ticks[-1] if policy == "full_bundle" else band_ready[i]
            tasks.append(Task(f"pi.{i}", sum(map(_price_pi, _bursts(size))), ("pi",), deps, release))
            consumers_before = (f"consumer.{i - 1}",) if i else ()
            tasks.append(Task(f"consumer.{i}", consumers[i], ("consumer",),
                              (f"pi.{i}",) + consumers_before))
        schedule = schedule_tasks(tasks, {"pi": 1, "consumer": 1})
        result[policy] = {
            "consumer_data_ready": [schedule.span(f"pi.{i}").end for i in range(len(cuts))],
            "consumer_start_known_work": [schedule.span(f"consumer.{i}").start for i in range(len(cuts))],
            "consumer_end_known_work": [schedule.span(f"consumer.{i}").end for i in range(len(cuts))],
            "known_wall": schedule.makespan_ticks,
        }
    return result


def probe_rate_control(**kwargs):
    """Interpolate the legacy 16-job observed endpoint. No added poll lag."""
    observations = [
        ticks(job * PROBE_OBSERVED_US / PROBE_JOBS)
        for job in range(1, EXPERT_BYTES // JOB_BYTES + 1)
    ]
    result = replay_observed(observations, **kwargs)
    result["observation_source"] = {
        "kind": "linear extrapolation of observed endpoint",
        "jobs": PROBE_JOBS,
        "post_submit_us": PROBE_OBSERVED_US,
        "pi_poll_bytes": PI_CHUNK_BYTES,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-us", type=float)
    parser.add_argument("--issue-us", type=float, help="per descriptor")
    parser.add_argument("--kick-us", type=float, help="per publication")
    parser.add_argument("--observe-us", type=float, help="per poll")
    parser.add_argument("--idle-poll-us", type=float)
    observation = parser.add_mutually_exclusive_group()
    observation.add_argument("--observed", type=Path, help="JSON array of descriptor observation Count ticks")
    observation.add_argument("--probe-observed-rate", action="store_true",
                             help="interpolate the recorded 16-job observed endpoint")
    parser.add_argument("--background-bytes", type=int, default=0)
    parser.add_argument("--band-bytes", type=int, nargs="+", default=EXPERT_BANDS)
    parser.add_argument("--consumer-us", type=float, nargs="+")
    args = parser.parse_args()
    consumer = None if args.consumer_us is None else tuple(map(ticks, args.consumer_us))
    timing = (args.media_us, args.issue_us, args.kick_us, args.observe_us, args.idle_poll_us)
    if args.observed is not None or args.probe_observed_rate:
        if any(value is not None for value in timing) or args.background_bytes:
            parser.error("observed replay uses fixed visibility instead of simulated issue and polling")
        replay_args = {"bands": args.band_bytes, "consumer_ticks": consumer}
        result = (probe_rate_control(**replay_args) if args.probe_observed_rate
                  else replay_observed(json.loads(args.observed.read_text()), **replay_args))
    else:
        if any(value is None for value in timing):
            parser.error("simulate with all five service inputs, or provide --observed")
        result = compare(Costs(*map(ticks, timing)), bands=args.band_bytes,
                         background_bytes=args.background_bytes, consumer_ticks=consumer)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
