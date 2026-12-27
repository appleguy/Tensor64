"""Opt-in hybrid SD replay with guest-scheduled HEAD observations."""

import argparse
import json
from itertools import accumulate
from math import ceil, floor
from pathlib import Path
from statistics import median

from .image_c_sd import (
    EXPERT_BANDS, ConsumedExpertReplay, _head_index, _verified_lookahead,
    measured_consumer, one_chunk_lookahead,
)


def trace_visibility(payload, expected):
    """Return publication-relative raw-close and guest upper-bound envelopes."""
    payload = payload.get("result", payload)
    if (payload.get("trace_usable") is not True or payload.get("lba") != expected["lba"]
            or payload.get("file_sector") != expected["file_sector"]
            or payload["summary"]["hybrid"]["sectors"] != expected["summary"]["hybrid"]["sectors"]):
        raise ValueError("expected matched trace-usable hybrid visibility evidence")
    cases = [case for case in payload["cases"] if "trace" in case]
    if len(cases) != 4 or any(len(case["trace"]["jobs"]) != 11 for case in cases):
        raise ValueError("expected four fully mapped 11-job traces")
    rows = []
    for i in range(11):
        jobs = [(case["trace"]["jobs"][i], case["published_ticks"][i]) for case in cases]
        rows.append(dict(
            raw_low=floor(min(j["endpoint_count"][0] - p for j, p in jobs)),
            raw_high=ceil(max(j["endpoint_count"][1] - p for j, p in jobs)),
            observed_high=max(j["observed_count"] - p for j, p in jobs),
        ))
    return rows


def replay_polls(replay, visible, *, enabled, publication, read_count, idle_count,
                 launch_count, ack_count, additional_fence=None):
    """Advance HEAD only at a legal read. The optional probe is one-shot."""
    if (len(visible) != len(replay.descriptor_ends)
            or any(type(t) is not int or t < publication for t in visible)
            or list(visible) != sorted(visible)
            or read_count <= 0 or idle_count <= 0 or min(publication, launch_count, ack_count) < 0):
        raise ValueError("expected ordered visibility after publication and valid service")
    fences = [_head_index(cut, replay.descriptor_ends) + 1 for cut in accumulate(EXPERT_BANDS)]
    if additional_fence is not None and additional_fence not in fences:
        raise ValueError("probe must correspond to a band fence")
    now = publication
    observed = []
    polls = []
    prefixes = []
    decisions = []
    carried = False
    probed = False
    exposed_join = 0

    def poll(reason):
        nonlocal now
        if len(observed) == len(visible):
            return
        start = now
        sampled = now + read_count // 2
        now += read_count
        before = len(observed)
        while len(observed) < len(visible) and visible[len(observed)] <= sampled:
            observed.append(now)
        polls.append(dict(reason=reason, start=start, sample=sampled, end=now,
                          before=before, after=len(observed)))

    for i, consumer in enumerate(replay.consumer_ticks):
        while len(observed) < fences[i]:
            now += idle_count
            poll("idle")
        parts = replay.band(i)[1]
        for burst in parts[int(carried):]:
            now += burst
            poll("ordinary_pi")
        carried = False
        if enabled and i + 1 < len(fences):
            fence = fences[i + 1]
            decisions.append(dict(incoming_band=i + 1, fence=fence, tick=now,
                                  observed=len(observed)))
            # Forecast-guided diagnostic. Never insert a read during work or
            # when the selected fence would remain unavailable at the sample.
            if (not probed and fence == additional_fence and len(observed) < fence
                    and visible[fence - 1] <= now + read_count // 2):
                poll("decision_probe")
                probed = True
            carried = len(observed) >= fence
        if carried:
            prefixes.append(i + 1)
            now += launch_count
            pi_end = now + replay.band(i + 1)[1][0]
        now += consumer
        if carried:
            exposed_join += max(0, pi_end - now) + ack_count
            now = max(now, pi_end) + ack_count
        poll("join" if carried else "consume")
    return dict(wall=now, last_head=observed[-1], observed_ticks=observed,
                prefixes=prefixes, exposed_join=exposed_join, polls=polls, decisions=decisions,
                empty_polls=sum(p["before"] == p["after"] for p in polls))


def quiet_tail_bound(payload, expected):
    payload = payload.get("result", payload)
    if (payload.get("trace_usable") is not True or payload.get("throughput_usable") is not False
            or payload["lba"] != expected["lba"] or payload["file_sector"] != expected["file_sector"]):
        raise ValueError("expected matched quiet-hold receipt")
    dense = [case for case in payload["cases"] if "trace" in case and case["probe"]["dense"]]
    if (len(dense) != 4
            or any(case["probe"]["first_head"] != 10 or case["probe"]["after"] != 11 for case in dense)):
        raise ValueError("expected four resolved dense HEAD 10 to 11 brackets")
    return ceil(max(case["trace"]["jobs"][-1]["release_delay_count"][1] for case in dense))


def compare(payload, scan, lag_counts=(0, 2000, 8000), additional_fence=9, *, retire=None):
    payload, cases, ends = _verified_lookahead(payload)
    envelope = trace_visibility(scan, payload)
    tail_bound = quiet_tail_bound(retire, payload) if retire is not None else None
    pairs = []
    for serial, look in zip(cases[::3], cases[1:3], strict=True):
        _, pi = measured_consumer(serial)
        carried = [r for r in look["transfers"] if "nested_band" in r]
        launch = round(median(r["launch_hi"] - r["launch_lo"] for r in carried))
        ack = round(median(r["end"] - r["join_lo"] for r in carried))
        for enabled, case in ((False, serial), (True, look)):
            consumers = tuple(r["count"] for r in case["consumer_spans"])
            replay = ConsumedExpertReplay(tuple(case["observed_ticks"]), False, ends, consumers, pi)
            old = one_chunk_lookahead(replay, enabled=enabled, control_count=256 if enabled else 0)
            publication = case["published_ticks"][0]
            if set(case["published_ticks"]) != {publication}:
                raise ValueError("expected one publication for the hybrid extent")
            read = round(case["observe_count"] / case["polls"])
            scenarios = []
            for lag in lag_counts:
                if lag < 0:
                    raise ValueError("negative visibility lag")
                args = dict(enabled=enabled, publication=publication, read_count=read,
                            idle_count=2344, launch_count=launch, ack_count=ack)
                edge_runs = {}
                for edge in ("low", "mid", "high"):
                    raw = [round((r["raw_low"] + r["raw_high"]) / 2) if edge == "mid"
                           else r[f"raw_{edge}"] for r in envelope]
                    lags = [lag] * len(raw)
                    if tail_bound is not None:
                        lags[-1] = min(lag, tail_bound)
                    visible = tuple(publication + r + t for r, t in zip(raw, lags, strict=True))
                    dynamic = replay_polls(replay, visible, **args)
                    probe = replay_polls(replay, visible, additional_fence=additional_fence, **args)
                    edge_runs[edge] = dict(visible=visible, dynamic=dynamic, probe=probe)
                scenarios.append(dict(lag_count=lag, edge_runs=edge_runs))
            pairs.append(dict(case=case["case"], measured_wall=case["total_count"],
                              measured_last_head=case["last_head"], measured_polls=case["polls"],
                              measured_prefixes=[r["index"] for r in carried] if enabled else [],
                              fixed_wall=old["wall"], fixed_last_head=old["last_head"],
                              fixed_prefixes=[r["band"] + 1 for r in old["rows"] if r["next_prefetched"]],
                              read_count=read, scenarios=scenarios))
    return dict(raw_envelope=envelope, quiet_tail_bound=tail_bound,
                probe_fence=additional_fence, cases=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lookahead", type=Path)
    parser.add_argument("scan", type=Path)
    parser.add_argument("--retire", type=Path, help="optional verified quiet terminal visibility diagnostic")
    parser.add_argument("--lag-count", type=int, nargs="+", default=(0, 2000, 8000))
    parser.add_argument("--probe-fence", type=int, default=9)
    args = parser.parse_args()
    retire = json.loads(args.retire.read_text()) if args.retire is not None else None
    print(json.dumps(compare(json.loads(args.lookahead.read_text()), json.loads(args.scan.read_text()),
                             args.lag_count, args.probe_fence, retire=retire), indent=2))


if __name__ == "__main__":
    main()
