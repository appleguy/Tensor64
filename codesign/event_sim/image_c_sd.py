"""Opt-in Tick model for image C cold-expert release and PI contention."""

import argparse
import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate
from math import ceil, isfinite
from pathlib import Path
from statistics import mean

from .projection_tick import PI_SETUP_US, TICK_HZ
from .resource_dag import Task, schedule_tasks

EXPERT_BYTES = 1_253_376
GATE_BAND_BYTES = 52_224
DOWN_BAND_BYTES = 34_816
EXPERT_BANDS = (GATE_BAND_BYTES,) * 16 + (DOWN_BAND_BYTES,) * 12
JOB_BYTES = 16 * 512
RING_SLOTS = 63
PI_CHUNK_BYTES = 64 * 1024
PI_PAGE_BYTES = 128 * 1024
BENCH_SCRATCH_OFFSET = 0x02000000
BENCH_BACKGROUND_OFFSET = 0x00060000
BENCH_BACKGROUND_BYTES = 2 * 1024 * 1024
BENCH_CASES = {"full0": True, "band1": False, "band2": False, "full3": True}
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


def _validate_observations(observed_ticks, descriptor_ends=None):
    ends = descriptor_ends
    if ends is not None and (not ends or ends[-1] != EXPERT_BYTES
            or any(type(end) is not int for end in ends)
            or any(not 512 <= b - a <= 256 * 512 or (b - a) % 512
                   for a, b in zip((0, *ends), ends))):
        raise ValueError("descriptor ends must partition one expert in 1–256 sector spans")
    jobs = EXPERT_BYTES // JOB_BYTES if ends is None else len(ends)
    if (len(observed_ticks) != jobs
            or any(type(t) is not int or t < 0 for t in observed_ticks)
            or any(a > b for a, b in zip(observed_ticks, observed_ticks[1:]))):
        raise ValueError("expected one nondecreasing observed Count tick per descriptor")


def replay_observed(observed_ticks, *, bands=EXPERT_BANDS,
                    consumer_ticks=None):
    """Compare fences with externally observed descriptor visibility held fixed.

    Ticks share one origin. This diagnostic does not reschedule the historical
    polls or infer media service from observation. Streaming PI must be
    supplied as new downstream work, separate from the recorded observation.
    """
    cuts, consumers = _layout(bands, consumer_ticks)
    _validate_observations(observed_ticks)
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


def _probe_observations():
    return [
        ticks(job * PROBE_OBSERVED_US / PROBE_JOBS)
        for job in range(1, EXPERT_BYTES // JOB_BYTES + 1)
    ]


def probe_rate_control(**kwargs):
    """Interpolate the legacy 16-job observed endpoint. No added poll lag."""
    result = replay_observed(_probe_observations(), **kwargs)
    result["observation_source"] = {
        "kind": "linear extrapolation of observed endpoint",
        "jobs": PROBE_JOBS,
        "post_submit_us": PROBE_OBSERVED_US,
        "pi_poll_bytes": PI_CHUNK_BYTES,
    }
    return result


def _bench_parts(offset, size):
    while size:
        part = min(size, PI_CHUNK_BYTES, PI_PAGE_BYTES - offset % PI_PAGE_BYTES)
        yield offset, part
        offset += part
        size -= part


def _head_index(cut, descriptor_ends):
    return (cut - 1) // JOB_BYTES if descriptor_ends is None else bisect_left(descriptor_ends, cut)


@dataclass(frozen=True)
class ExpertReplay:
    """One exogenous HEAD trace and release policy for a staged Q8 expert."""

    observed_ticks: tuple[int, ...]
    full_bundle: bool
    descriptor_ends: tuple[int, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "observed_ticks", tuple(self.observed_ticks))
        if self.descriptor_ends is not None:
            object.__setattr__(self, "descriptor_ends", tuple(self.descriptor_ends))
        _validate_observations(self.observed_ticks, self.descriptor_ends)
        if type(self.full_bundle) is not bool:
            raise ValueError("expected a boolean bundle fence")

    def band(self, index):
        first = sum(EXPERT_BANDS[:index])
        size = EXPERT_BANDS[index]
        job = -1 if self.full_bundle else _head_index(first + size, self.descriptor_ends)
        parts = _bench_parts(BENCH_SCRATCH_OFFSET + first, size)
        return self.observed_ticks[job], tuple(_price_pi(n) for _, n in parts)


@dataclass(frozen=True)
class ConsumedExpertReplay(ExpertReplay):
    """Case-relative HEAD and synchronous per-band service in the .95 workload."""

    consumer_ticks: tuple[int, ...] = ()
    pi_ticks: tuple[tuple[int, ...], ...] = ()
    prefetch: bool = False

    def __post_init__(self):
        super().__post_init__()
        if (len(self.consumer_ticks) != len(EXPERT_BANDS)
                or any(type(t) is not int or t <= 0 for t in self.consumer_ticks)
                or type(self.prefetch) is not bool):
            raise ValueError("expected 28 positive consumer durations and a prefetch policy")
        if self.pi_ticks and (len(self.pi_ticks) != len(EXPERT_BANDS)
                or any(len(bursts) != len(super(ConsumedExpertReplay, self).band(i)[1])
                       or any(type(t) is not int or t <= 0 for t in bursts)
                       for i, bursts in enumerate(self.pi_ticks))):
            raise ValueError("expected one duration for each page-safe PI burst")

    def band(self, index):
        release, default_pi = super().band(index)
        return release, self.pi_ticks[index] if self.pi_ticks else default_pi

    def transport_wall(self):
        """One isolated miss with fixed HEAD and zero wrapper/poll costs."""
        tasks = []
        for i, consumer in enumerate(self.consumer_ticks):
            release, bursts = self.band(i)
            deps = (f"pi.{i - 1}",) if i else ()
            guard = i - (2 if self.prefetch else 1)
            if guard >= 0:
                deps += (f"consume.{guard}",)
            tasks.append(Task(f"pi.{i}", sum(bursts), ("pi",), deps, release))
            deps = (f"pi.{i}",) + ((f"consume.{i - 1}",) if i else ())
            tasks.append(Task(f"consume.{i}", consumer, ("consumer",), deps))
        scheduled = schedule_tasks(tasks, {"pi": 1, "consumer": 1})
        return dict(wall=scheduled.makespan_ticks, last_head=self.observed_ticks[-1],
                    first_ready=scheduled.span("pi.0").end,
                    first_consumed=scheduled.span("consume.0").end,
                    final_pi=scheduled.span(f"pi.{len(EXPERT_BANDS) - 1}").end)


def one_chunk_lookahead(replay, *, enabled, control_count=0, concurrent_compute_extra=0):
    """Conditional .102 replay: only the eligible next band's first PI part can overlap."""
    if any(type(n) is not int or n < 0 for n in (control_count, concurrent_compute_extra)):
        raise ValueError("expected nonnegative Count sensitivities")
    now = 0
    prefetched = False
    rows = []
    for i, consumer in enumerate(replay.consumer_ticks):
        release, parts = replay.band(i)
        now = max(now, release)
        pending = parts[1:] if prefetched else parts
        poll_frontiers = list(accumulate(pending, initial=now))[1:]
        ready = poll_frontiers[-1] if poll_frontiers else now
        now = ready
        prefetched = False
        prefetch_service = 0
        exposed_join = 0
        if enabled and i + 1 < len(replay.consumer_ticks):
            next_release, next_parts = replay.band(i + 1)
            if next_release <= ready:
                prefetched = True
                prefetch_service = next_parts[0]
                now += control_count
        start = now
        now += consumer
        if prefetched:
            now += concurrent_compute_extra
            exposed_join = max(0, start + prefetch_service - now)
            now += exposed_join
        rows.append(dict(band=i, ready=ready, consume_start=start,
                         consume_end=now - exposed_join, joined=now, next_prefetched=prefetched,
                         hidden_pi=prefetch_service - exposed_join, exposed_join=exposed_join,
                         poll_frontiers=(*poll_frontiers, now)))
    final_head = replay.observed_ticks[-1]
    frontier = min((t for row in rows for t in row["poll_frontiers"] if t >= final_head), default=None)
    return dict(wall=now, last_head=final_head, conditional_final_head_poll_frontier=frontier,
                eligible_lookaheads=sum(r["next_prefetched"] for r in rows),
                hidden_pi=sum(r["hidden_pi"] for r in rows), rows=rows)


def measured_consumer(case):
    """Read checked .95 service marks without adding nested SP/CPU terms."""
    spans = case["consumer_spans"]
    if (len(spans) != len(EXPERT_BANDS) or spans[-1]["end"] != case["total_count"]
            or [b["band"] for b in spans] != list(range(len(EXPERT_BANDS)))
            or [b["role"] for b in spans] != ["gate"] * 8 + ["up"] * 8 + ["down"] * 12
            or any(b["count"] != b["end"] - b["start"] for b in spans)):
        raise ValueError("expected verified gate/up/down consumer spans")
    bursts = [[] for _ in EXPERT_BANDS]
    for part in case["transfers"]:
        if part["kind"] != "expert":
            raise ValueError("measured expert consumer expects no background PI")
        bursts[part["index"]].append(part["end"] - part["start"])
    return tuple(b["count"] for b in spans), tuple(tuple(b) for b in bursts)


def compare_one_chunk_lookahead(payload):
    """Compare same-source serialized and one-chunk schedules on hybrid HEAD receipts."""
    payload = payload.get("result", payload)
    if (payload.get("mode") != "image_c" or payload.get("timing_usable") is not True
            or payload.get("file_sector") != 2448):
        raise ValueError("expected timing-usable second-window hybrid receipts")
    cases = [c for c in payload["cases"] if c["geometry"] == "hybrid"]
    if tuple(c["case"] for c in cases) != tuple(BENCH_CASES):
        raise ValueError("expected four matched hybrid source cases")
    ends = tuple(accumulate(n * 512 for n in payload["summary"]["hybrid"]["sectors"]))
    result = []
    for case in cases:
        measured = "consumer_spans" in case
        consumers, pi = measured_consumer(case) if measured else ((63_672,) * 16 + (42_448,) * 12, ())
        replay = ConsumedExpertReplay(tuple(case["observed_ticks"]), False, ends, consumers, pi)
        serial = one_chunk_lookahead(replay, enabled=False)
        bounds = {}
        for name, controller, concurrent in (("ideal", 0, 0), ("control", 256, 0),
                                              ("contention", 256, 2500)):
            lookahead = one_chunk_lookahead(replay, enabled=True, control_count=controller,
                                            concurrent_compute_extra=concurrent)
            lookahead["saved"] = serial["wall"] - lookahead["wall"]
            bounds[name] = lookahead
        result.append(dict(case=case["case"], measured_services=measured,
                           serial=serial, lookahead=bounds))
    return dict(evidence="SIM-ONE-ELIGIBLE-CHUNK-WITH-FROZEN-HEAD", cases=result)


def _verified_lookahead(payload):
    payload = payload.get("result", payload)
    cases = payload["cases"]
    if (payload.get("mode") != "image_c" or payload.get("timing_usable") is not True
            or payload.get("file_sector") != 2448
            or tuple(c["case"] for c in cases) != ("serial0", "look1", "look2", "serial3")
            or any(c["geometry"] != "hybrid" for c in cases)):
        raise ValueError("expected verified .102 second-window lookahead ABBA")
    ends = tuple(accumulate(n * 512 for n in payload["summary"]["hybrid"]["sectors"]))
    return payload, cases, ends


def score_one_chunk_lookahead(payload, baseline):
    """Score verified .102 ABBA without using carried PI as a service sample."""
    payload, cases, ends = _verified_lookahead(payload)
    baseline = baseline.get("result", baseline)
    if (payload["lba"] != baseline["lba"]
            or payload["summary"]["hybrid"]["sectors"] != baseline["summary"]["hybrid"]["sectors"]):
        raise ValueError("expected the matched .95 extent and descriptor geometry")
    expected = compare_one_chunk_lookahead(baseline)["cases"][1:3]
    pairs = []
    for serial, look, prior in zip(cases[::3], cases[1:3], expected, strict=True):
        costs, pi = measured_consumer(serial)

        def replay(case, consume, enabled):
            transport = ConsumedExpertReplay(tuple(case["observed_ticks"]), False, ends, consume, pi)
            return one_chunk_lookahead(transport, enabled=enabled,
                                       control_count=256 if enabled else 0)

        serial_model = replay(serial, costs, False)
        same_head = replay(serial, costs, True)
        observed_head = replay(look, costs, True)
        observed_consume = replay(look, tuple(b["count"] for b in look["consumer_spans"]), True)
        actual = {part["index"] for part in look["transfers"] if "nested_band" in part}
        predicted = {b["band"] + 1 for b in prior["lookahead"]["control"]["rows"]
                     if b["next_prefetched"]}
        stages = {}
        for name in ("issue_count", "observe_count", "pi_count", "consumer_count",
                     "look_setup_count", "unmarked_count"):
            stages[name] = serial[name] - look[name]
        saved = serial["total_count"] - look["total_count"]
        if sum(stages.values()) != saved or len(actual) != look["look_count"]:
            raise ValueError("lookahead timing partition or carried-prefix count does not close")
        pairs.append(dict(
            cases=[serial["case"], look["case"]], serial_wall=serial["total_count"],
            look_wall=look["total_count"], saved=saved,
            last_head_motion=look["observed_ticks"][-1]-serial["observed_ticks"][-1],
            predicted_saved=prior["lookahead"]["control"]["saved"],
            predicted_launches=sorted(predicted), actual_launches=sorted(actual),
            extra_launches=sorted(actual-predicted), missing_launches=sorted(predicted-actual),
            saved_by_stage=stages, exposed_lookahead_count=look["look_exposed_count"],
            join_ack_count=look["look_join_count"],
            serial_residual=serial["total_count"]-serial_model["wall"],
            reprice_same_head_wall=same_head["wall"], reprice_observed_head_wall=observed_head["wall"],
            reprice_observed_consumer_wall=observed_consume["wall"],
            look_residual=look["total_count"]-observed_consume["wall"]))
    return dict(pairs=pairs, mean_saved=mean(p["saved"] for p in pairs),
                mean_predicted_saved=mean(p["predicted_saved"] for p in pairs),
                mean_last_head_motion=mean(p["last_head_motion"] for p in pairs))


def live_reducer_lookahead(payload):
    """Price a smaller linked reducer on the same eligible-chunk policy and observed HEAD."""
    _, cases, ends = _verified_lookahead(payload)
    pairs = []
    control = 256
    for serial, look in zip(cases[::3], cases[1:3], strict=True):
        _, pi = measured_consumer(serial)
        spans = look["consumer_spans"]
        work = tuple(s["count"] for s in spans)
        # Eight groups per call, two issue clocks per Count, unchanged Q8 arithmetic.
        delta = tuple((224 - 146) * 8 * s["calls"] // 2 for s in spans)
        contexts = {}
        for source in (look, serial):
            head = tuple(source["observed_ticks"])

            def schedule(fraction):
                work_ticks = tuple(t - round(d * fraction) for t, d in zip(work, delta, strict=True))
                replay = ConsumedExpertReplay(head, False, ends, work_ticks, pi)
                return one_chunk_lookahead(replay, enabled=True, control_count=control)

            base = schedule(0)
            base_prefixes = {r["band"] + 1 for r in base["rows"] if r["next_prefetched"]}
            variants = []
            for fraction in (0.5, 1.0, 1.5):
                live = schedule(fraction)
                prefixes = {r["band"] + 1 for r in live["rows"] if r["next_prefetched"]}
                saved = base["wall"] - live["wall"]
                variants.append(dict(issue_delta_multiplier=fraction, saved=saved,
                                     wall=live["wall"], wall_with_paired_residual=look["total_count"] - saved,
                                     prefixes=sorted(prefixes),
                                     removed_prefixes=sorted(base_prefixes - prefixes),
                                     added_prefixes=sorted(prefixes - base_prefixes),
                                     final_poll_frontier_motion=live["conditional_final_head_poll_frontier"]
                                     - base["conditional_final_head_poll_frontier"]))
            contexts[source["case"]] = dict(base_wall=base["wall"],
                                            base_prefixes=sorted(base_prefixes), variants=variants)
        pairs.append(dict(look_case=look["case"], observed_base_wall=look["total_count"],
                          issue_delta_count=sum(delta), role_issue_delta_count={
                              role: sum(d for d, s in zip(delta, spans) if s["role"] == role)
                              for role in ("gate", "up", "down")}, head_sources=contexts))
    return dict(evidence="SIM-LIVE-REDUCER-ISSUE-DELTA-WITH-FROZEN-HEAD",
                control_count=control, pairs=pairs)


def _matched_pi(observed_ticks, background_bytes, full_bundle, descriptor_ends=None):
    """Replay PI dispatch conditional on fixed HEAD visibility.

    A running burst cannot be preempted. Consult the frozen HEAD sequence
    before choosing the next burst. No poll service is added to that sequence.
    """
    cuts, _ = _layout(EXPERT_BANDS, None)
    releases = [observed_ticks[-1] if full_bundle else observed_ticks[_head_index(cut, descriptor_ends)]
                for cut in cuts]
    expert_pi, background_pi, band_ready = [], [], []
    bursts = [
        (band, part, offset, size)
        for band, (first, last) in enumerate(zip([0] + cuts[:-1], cuts))
        for part, (offset, size) in enumerate(_bench_parts(BENCH_SCRATCH_OFFSET + first, last - first))
    ]
    now = next_expert = 0
    remaining_background = background_bytes
    while next_expert < len(bursts) or remaining_background:
        if next_expert < len(bursts):
            band, part, offset, size = bursts[next_expert]
            release = releases[band]
        if next_expert < len(bursts) and now >= release:
            end = now + _price_pi(size)
            expert_pi.append((band, part, offset, size, now, end))
            now = end
            next_expert += 1
            if next_expert == len(bursts) or bursts[next_expert][0] != band:
                band_ready.append(now)
        elif remaining_background:
            end = now + _price_pi(PI_CHUNK_BYTES)
            background_pi.append((BENCH_BACKGROUND_OFFSET, PI_CHUNK_BYTES, now, end))
            now = end
            remaining_background -= PI_CHUNK_BYTES
        else:
            now = release
    return {
        "band_head_ticks": releases,
        "band_ready_ticks": band_ready,
        "known_wall_ticks": max(now, observed_ticks[-1]),
        "expert_pi": expert_pi,
        "background_pi": background_pi,
    }


def matched_pi_controls():
    """Freeze four PI controls on the legacy post-submission rate sensitivity."""
    observed = _probe_observations()
    return {
        "observation_source": "legacy 12625 us / 16 jobs, interpolated after submission",
        "count_hz": TICK_HZ,
        "first_band_observed_ticks": observed[(GATE_BAND_BYTES - 1) // JOB_BYTES],
        "bundle_observed_ticks": observed[-1],
        "arms": [
            {"background_bytes": bg, "full_bundle": full, **_matched_pi(observed, bg, full)}
            for bg in (0, BENCH_BACKGROUND_BYTES) for full in (True, False)
        ],
    }


def replay_benchmark_case(case, *, descriptor_ends=None):
    """Replay one verified benchmark receipt using only its own HEAD records."""
    name = case["case"]
    background_bytes = case["background_bytes"]
    if name not in BENCH_CASES or type(background_bytes) is not int or background_bytes not in (
        0, BENCH_BACKGROUND_BYTES,
    ):
        raise ValueError("expected a benchmark arm and 0 or 2 MiB of background")
    observed = case["observed_ticks"]
    _validate_observations(observed, descriptor_ends)
    issue, observe, total = (case[key] for key in ("issue_count", "observe_count", "total_count"))
    if (any(type(t) is not int or t < 0 for t in (issue, observe, total))
            or issue + observe > total or observed[-1] > total):
        raise ValueError("expected consistent case-relative Count totals")
    replay = _matched_pi(observed, background_bytes, BENCH_CASES[name], descriptor_ends)
    actual = case["band_ready_ticks"]
    if (len(actual) != len(EXPERT_BANDS)
            or any(type(t) is not int or t > total or t < head
                   for t, head in zip(actual, replay["band_head_ticks"]))
            or any(a >= b for a, b in zip(actual, actual[1:]))):
        raise ValueError("expected increasing final PI stamps after each band HEAD fence")
    return {
        "case": name,
        "background_bytes": background_bytes,
        "count_hz": TICK_HZ,
        "conditional_pi_replay": replay,
        "recorded_issue_count": issue,
        "recorded_observe_count": observe,
        "recorded_total_count": total,
        "recorded_band_ready_ticks": actual,
        "band_ready_residual_ticks": [a - p for a, p in zip(actual, replay["band_ready_ticks"])],
        "wall_residual_ticks": total - replay["known_wall_ticks"],
        "unpriced": ["refill and poll placement beyond fixed HEAD records",
                     "PI timing switches, wrapper work and contention", "consumer compute"],
    }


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
    observation.add_argument("--matched-pi-controls", action="store_true",
                             help="freeze the four page-aware benchmark controls")
    observation.add_argument("--benchmark-case", type=Path,
                             help="replay one verified page-aware SD overlap case JSON")
    observation.add_argument("--one-chunk-lookahead", type=Path,
                             help="compare fixed-HEAD hybrid serial and one-chunk lookahead")
    observation.add_argument("--live-reducer-lookahead", type=Path,
                             help="price the linked live reducer on a verified .102 ABBA")
    observation.add_argument("--score-one-chunk-lookahead", type=Path,
                             help="score a verified .102 ABBA against --one-chunk-baseline")
    parser.add_argument("--one-chunk-baseline", type=Path, help="verified .95 comparison")
    parser.add_argument("--background-bytes", type=int, default=0)
    parser.add_argument("--band-bytes", type=int, nargs="+", default=EXPERT_BANDS)
    parser.add_argument("--consumer-us", type=float, nargs="+")
    args = parser.parse_args()
    consumer = None if args.consumer_us is None else tuple(map(ticks, args.consumer_us))
    timing = (args.media_us, args.issue_us, args.kick_us, args.observe_us, args.idle_poll_us)
    if bool(args.score_one_chunk_lookahead) != bool(args.one_chunk_baseline):
        parser.error("one-chunk scoring requires both the .102 comparison and .95 baseline")
    if (args.matched_pi_controls or args.benchmark_case is not None or args.one_chunk_lookahead
            or args.score_one_chunk_lookahead or args.live_reducer_lookahead):
        if (any(value is not None for value in timing) or args.background_bytes
                or args.band_bytes != EXPERT_BANDS or consumer is not None):
            parser.error("benchmark replay uses the fixed benchmark layout and observation controls")
        if args.live_reducer_lookahead is not None:
            result = live_reducer_lookahead(json.loads(args.live_reducer_lookahead.read_text()))
        elif args.score_one_chunk_lookahead is not None:
            result = score_one_chunk_lookahead(json.loads(args.score_one_chunk_lookahead.read_text()),
                                               json.loads(args.one_chunk_baseline.read_text()))
        elif args.one_chunk_lookahead is not None:
            result = compare_one_chunk_lookahead(json.loads(args.one_chunk_lookahead.read_text()))
        else:
            result = (matched_pi_controls() if args.matched_pi_controls
                      else replay_benchmark_case(json.loads(args.benchmark_case.read_text())))
    elif args.observed is not None or args.probe_observed_rate:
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
