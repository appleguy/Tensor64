"""Compare a complete SDOV trace with frozen and observation-conditioned Tick.

Input is the original USB text. Output contains only derived timing evidence.
A clean fallback has no timing price. All residuals are actual minus predicted.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import q8_capture_log as logs  # noqa: E402
from codesign.event_sim import image_c_sd as tick  # noqa: E402
from codesign.event_sim import image_c_sd_feedback as feedback  # noqa: E402


def compare(data):
    checked = logs.verify("sd", data)
    if not checked["timing_usable"]:
        raise ValueError(f"SD measurement unavailable: {checked['reason']}")
    fixed = tick.matched_pi_controls()
    summaries, observations = [], []
    for case in checked["cases"]:
        bg, label = case["background_bytes"], case["case"]
        baseline = next(arm for arm in fixed["arms"] if arm["background_bytes"] == bg
                        and arm["full_bundle"] == label.startswith("full"))
        replay = tick.replay_benchmark_case(case)
        observation = {key: case[key] for key in (
            "case", "background_bytes", "observed_ticks", "published_ticks",
            "band_ready_ticks", "issue_count", "observe_count", "total_count")}
        observations.append(observation)
        expert = [p for p in case["transfers"] if p["kind"] == "expert"]
        actual_pi = sum(p["end"] - p["start"] for p in expert)
        predicted_pi = sum(p[-1]-p[-2] for p in baseline["expert_pi"])
        busy_bg = case["pi_count"]-actual_pi
        ready = case["band_ready_ticks"]
        observed = case["observed_ticks"]
        summaries.append(dict(
            case=label, background_bytes=bg, head_batches=case["head_batches"], polls=case["polls"],
            first_published=case["published_ticks"][0], first_head=observed[0],
            seventh_head=observed[6], final_head=observed[-1],
            first_pi_start=expert[0]["start"], first_ready=ready[0], last_ready=ready[-1],
            issue=case["issue_count"], observe=case["observe_count"], expert_pi=actual_pi,
            background_pi=busy_bg, other=case["other_count"], total=case["total_count"],
            legacy_first=baseline["band_ready_ticks"][0], legacy_total=baseline["known_wall_ticks"],
            legacy_wall_residual=case["total_count"]-baseline["known_wall_ticks"],
            expert_pi_residual=actual_pi-predicted_pi,
            conditional_first_residual=replay["band_ready_residual_ticks"][0],
            conditional_max_abs_ready_residual=max(map(abs, replay["band_ready_residual_ticks"])),
            conditional_wall_residual=replay["wall_residual_ticks"]))
    pairs = []
    for bg in (0, tick.BENCH_BACKGROUND_BYTES):
        data = [r for r in summaries if r["background_bytes"] == bg]
        full, band = data[::3], data[1:3]
        pair = {"background_bytes": bg}
        for key in ("first_ready", "total", "legacy_total", "seventh_head", "final_head",
                    "issue", "observe", "expert_pi", "background_pi", "conditional_wall_residual"):
            pair["full_" + key] = mean(r[key] for r in full)
            pair["band_" + key] = mean(r[key] for r in band)
        pair["saved_count"] = pair["full_total"]-pair["band_total"]
        pair["saved_ms"] = pair["saved_count"]*1000/tick.TICK_HZ
        pair["saved_percent"] = 100*pair["saved_count"]/pair["full_total"]
        pair["saving_residual_count"] = pair["saved_count"] - (
            pair["full_legacy_total"]-pair["band_legacy_total"])
        pairs.append(pair)
    return dict(count_hz=tick.TICK_HZ, controls=fixed["observation_source"],
                scope="observed HEAD, read-only transport, no consumer",
                samples=summaries, pairs=pairs), observations


def cadence(data, controls):
    """Score actual ABBA trials against the frozen zero-consumer predictions."""
    checked = logs.verify("cadence", data)
    if not checked["timing_usable"]:
        raise ValueError(f"SD measurement unavailable: {checked['reason']}")
    samples = []
    for case in checked["cases"]:
        kib, name = case["burst_bytes"] // 1024, case["case"]
        full = name.startswith("full")
        scenarios = []
        for fit in controls["fits"]:
            matches = [r for r in fit["arms"] if r["background_kib"] == kib
                       and r["background_bytes"] == case["background_bytes"]
                       and r["consumer_count_per_equivalent"] == 0 and r["full_bundle"] == full]
            if len(matches) != 1:
                raise ValueError(f"missing or duplicate control for {kib} KiB {name}")
            scenarios.append(matches[0])
        if not scenarios:
            raise ValueError("no frozen scenarios")
        transfers = case["transfers"]
        first = next(i for i, tr in enumerate(transfers) if tr["kind"] == "expert")
        actual = dict(background_before_first_pi=first, first_pi_start=transfers[first]["start"],
                      first_ready=case["band_ready_ticks"][0], last_ready=case["band_ready_ticks"][-1],
                      seventh_head=case["observed_ticks"][6], final_head=case["observed_ticks"][-1],
                      total=case["total_count"], issue_count=case["issue_count"],
                      observe_count=case["observe_count"], polls=case["polls"])
        predicted, residual = {}, {}
        for key, value in actual.items():
            values = [arm[key] for arm in scenarios]
            low, high = min(values), max(values)
            predicted[key] = [low, high]
            residual[key] = [value-high, value-low]
        samples.append(dict(case=name, background_kib=kib, actual=actual, scenarios=predicted,
                            residual=residual,
                            background_pi=sum(t["end"]-t["start"] for t in transfers
                                              if t["kind"] != "expert"),
                            expert_pi=sum(t["end"]-t["start"] for t in transfers
                                          if t["kind"] == "expert")))
    pairs = []
    for pair in checked["pairs"]:
        saved = pair["full_mean_count"] - pair["band_mean_count"]
        pairs.append(dict(**pair, saved_count=saved, saved_ms=saved*1000/tick.TICK_HZ,
                          saved_percent=100*saved/pair["full_mean_count"]))
    return dict(count_hz=tick.TICK_HZ, scope="held-out background cadence, no consumer",
                fits=len(controls["fits"]), samples=samples, pairs=pairs)


def _summarize_consumer(c):
    polls, cpu, transfers = c["poll_spans"], c["consumer_spans"], c["transfers"]
    first = next(i for i, x in enumerate(transfers) if x["kind"] == "expert")
    # Empty polls after the detail limit remain in the aggregate time only.
    # Retain the next *advancing* observation, independent of empty coverage.
    advances = [r for r in polls if r["jobs"]]
    after = [next((r["jobs"] for r in advances if r["start"] >= span["end"]), None)
             for span in cpu]
    pre = transfers[:first]
    first_polls = [p for p in polls if p["end"] <= transfers[first]["lo"]]
    pre_brackets = sum(t["hi"] - t["lo"] for t in pre)
    booked = (pre_brackets + sum(p["end"]-p["start"] for p in first_polls)
              + c["published_ticks"][0] + sum(t["end"]-t["start"] for t in c["idle_spans"]))
    return dict(
        case=c["case"], background_kib=c["burst_bytes"]//1024, on=c["consumer"],
        first_ready=c["band_ready_ticks"][0], last_ready=c["band_ready_ticks"][-1],
        first_pi_start=transfers[first]["start"], background_before_first_pi=first,
        seventh_head=c["observed_ticks"][6], final_head=c["observed_ticks"][-1],
        total=c["total_count"], polls=c["polls"], empty_polls=c["empty_polls"],
        empty_omitted=c["empty_omitted"], empty_omitted_count=c["empty_omitted_count"],
        batch_polls=sum(p["jobs"] > 1 for p in advances),
        largest_batch=max(p["jobs"] for p in advances), advance_after_consumer=after,
        early_pi_setup_ack=sum(t["hi"]-t["lo"]-t["end"]+t["start"] for t in pre),
        early_poll=sum(p["end"]-p["start"] for p in first_polls),
        early_refill_and_unmarked=transfers[first]["lo"]-booked,
        consumer_count=c["consumer_count"], invalidate_count=c["invalidate_count"],
        issue_count=c["issue_count"], observe_count=c["observe_count"],
        pi_count=c["pi_count"], pi_setup_count=c["pi_setup_count"], pi_ack_count=c["pi_ack_count"],
        marked_idle_count=c["marked_idle_count"], unmarked_count=c["unmarked_count"],
        consumer_spans=cpu)


def completion(c):
    """Split complete guest wall at its final expert read or checksum."""
    end = c["band_ready_ticks"][-1]
    if c["consumer_spans"]:
        end = c["consumer_spans"][-1]["end"]
    if c.get("joins"):
        end = max(end, c["joins"][-1]["end"])
    tail = [p for p in c["transfers"] if p["kind"] == "background" and p["start"] >= end]
    busy = sum(t["end"] - t["start"] for t in tail)
    return dict(expert_or_consumer_end=end, tail_background_requests=len(tail),
                tail_background_pi_count=busy, tail_other_count=c["total_count"] - end - busy)


def _pair_means(arms):
    """Four sequential ABBA samples with arithmetic means for numeric fields."""
    off, on = arms[::3], arms[1:3]
    means = {label: {k: mean(r[k] for r in group) for k, v in group[0].items()
                     if type(v) in (int, float)} for label, group in (("off", off), ("on", on))}
    delta = {k: means["on"][k]-v for k, v in means["off"].items()}
    counts = [round(mean(c["count"] for c in spans))
              for spans in zip(*(a["consumer_spans"] for a in on))]
    return means, delta, counts


def consumer(data, baseline):
    """Keep the resident prediction and the observed occupancy replay separate."""
    capture = logs.verify("consumer", data)
    if not capture["timing_usable"]:
        raise ValueError(f"SD measurement unavailable: {capture['reason']}")
    samples = [_summarize_consumer(case) for case in capture["cases"]]
    calibration = [r["count"] for r in capture["calibration"]]
    frozen = feedback.checksum_predictions(baseline, calibration)
    pairs = []
    for kib in (16, 32):
        arms = [r for r in samples if r["background_kib"] == kib]
        means, delta, counts = _pair_means(arms)

        def response(model):
            scenarios = [a["delta"] for fit in model["fits"] for a in fit["arms"]
                         if a["background_kib"] == kib and not a["full_bundle"]
                         and a["background_bytes"] == tick.BENCH_BACKGROUND_BYTES]
            ranges = {key: [min(r[key] for r in scenarios), max(r[key] for r in scenarios)]
                      for key in scenarios[0]}
            return dict(delta=ranges, total_residual=[delta["total"]-v for v in reversed(ranges["total"])])

        measured = feedback.checksum_predictions(baseline, counts)
        pairs.append(dict(background_kib=kib, **means, delta=delta, calibrated=response(frozen),
                          observed_service=response(measured), observed_band_counts=counts,
                          unexposed_fraction=1-delta["total"]/delta["consumer_count"]))
    return dict(count_hz=tick.TICK_HZ, scope="CPU checksum and invalidation, read-only SD per band",
                calibration=calibration, samples=samples, pairs=pairs)


def volume(data, baseline, prior):
    """Evaluate the preregistered vector before substituting new case occupancy."""
    capture = logs.verify("volume", data)
    if not capture["timing_usable"]:
        raise ValueError(f"SD measurement unavailable: {capture['reason']}")
    old, = [p["observed_band_counts"] for p in prior["pairs"] if p["background_kib"] == 32]
    if len(old) != len(tick.EXPERT_BANDS):
        raise ValueError("expected the historical 32 KiB checksum vector")
    frozen = feedback.checksum_predictions(baseline, old, background_sweep=True)
    samples = [dict(**_summarize_consumer(c), **completion(c), background_bytes=c["background_bytes"])
               for c in capture["cases"]]

    def score(scenarios, bg, means):
        result = {}
        for arm, key in (("on", "checksum"), ("off", "control")):
            rows = [dict(**r[key], **r[key+"_completion"]) for f in scenarios["fits"] for r in f["arms"]
                    if r["background_bytes"] == bg and r["background_kib"] == 32 and not r["full_bundle"]]
            ranges = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}
            residual = {k: [means[arm][k]-n for n in reversed(span)] for k, span in ranges.items()}
            result[arm] = dict(predicted=ranges, residual=residual)
        return result

    pairs = []
    for bg in logs.q8_sd_log.VOLUMES:
        means, delta, counts = _pair_means([s for s in samples if s["background_bytes"] == bg])
        measured = feedback.checksum_predictions(baseline, counts, background_sweep=True)
        pairs.append(dict(background_bytes=bg, **means, delta=delta, observed_band_counts=counts,
                          frozen=score(frozen, bg, means), observed_service=score(measured, bg, means)))
    movement = {label: {k: pairs[2][label][k] - pairs[1][label][k] for k in pairs[1][label]}
                for label in ("on", "off")}
    return dict(count_hz=tick.TICK_HZ, scope="32 KiB per-band checksum background sweep",
                frozen_counts=old, calibration=[r["count"] for r in capture["calibration"]],
                samples=samples, pairs=pairs, one_and_a_half_minus_one=movement)


def joined(data, baseline, prior):
    """Predeclared serial / overlap response and same-linked measured work."""
    capture = logs.verify("join", data)
    if not capture["timing_usable"]:
        raise ValueError(f"SD measurement unavailable: {capture['reason']}")
    old, = [p["observed_band_counts"] for p in prior["pairs"] if p["background_kib"] == 32]
    if len(old) != len(tick.EXPERT_BANDS):
        raise ValueError("expected the historical 32 KiB checksum vector")
    model = feedback.overlap_controls(baseline, old)
    samples = []
    for c in capture["cases"]:
        r = _summarize_consumer(c)
        # Both arms consume. In the ABBA order the inner pair overlaps.
        # Start through observation includes CPU in one arm. Only time
        # remaining after the checksum is observed by the final PI wait.
        r.pop("on")
        r.update(completion(c), overlap=c["overlap"], joins=c["joins"],
                 joined_requests=len(c["joins"]), joined_wait_count=c["joined_wait_count"],
                 joined_wall_count=c["joined_wall_count"], nested_count=c["nested_count"],
                 joined_launch_to_observation=sum(j["span"] for j in c["joins"]),
                 scan_count=c["consumer_count"]-c["invalidate_count"])
        r["exposed_pi_count"] = r.pop("pi_count")
        samples.append(r)
    means, delta, _ = _pair_means(samples)
    serial, concurrent = means["off"], means["on"]

    def ranges(rows):
        return {key: [min(r[key] for r in rows), max(r[key] for r in rows)] for key in rows[0]}

    frozen = {}
    for key, actual in (("serial", serial), ("overlap", concurrent)):
        predicted = ranges([f["arms"][key] for f in model["fits"]])
        frozen[key] = dict(predicted=predicted,
                           residual={k: [actual[k]-n for n in reversed(span)]
                                     for k, span in predicted.items() if k in actual})
    scenarios = []
    for f in model["fits"]:
        a = f["arms"]
        scenarios.append({name: a["serial"]["total"] - r["total"]
                          for name, r in a.items() if name.startswith("overlap") and "_join_" not in name})
    savings = ranges(scenarios)
    saved = -delta["total"]
    counts = {name: [round(mean(s["count"] for s in span)) for span in
                     zip(*(c["consumer_spans"] for c in samples if c["overlap"] == overlap))]
              for name, overlap in (("serial", False), ("overlap", True))}
    return dict(count_hz=tick.TICK_HZ, scope="32 KiB joined PI with checksum on disjoint completed band",
                frozen_counts=old, samples=samples, serial=serial, overlap=concurrent, delta=delta,
                saved_count=saved, saved_ms=saved*1000/tick.TICK_HZ, saved_fraction=saved/serial["total"],
                observed_band_counts=counts, frozen=frozen, predicted_savings=savings,
                residual_saving=[saved-n for n in reversed(savings["overlap"])])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("usb", help="USB log or - to read the raw stream")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--observations", type=Path, help="write Tick case inputs, no raw data")
    options.add_argument("--cadence-controls", type=Path, help="compare the cadence ROM with frozen fits")
    options.add_argument("--consumer-baseline", type=Path, help="score checksum responses from zero-load fits")
    options.add_argument("--volume-controls", type=Path, nargs=2, metavar=("SD", "CONSUMER"),
                         help="verified zero-load fit source and 32 KiB checksum comparison")
    options.add_argument("--join-controls", type=Path, nargs=2, metavar=("SD", "CONSUMER"),
                         help="score serial and overlapped 32 KiB reads with fixed prior service")
    args = p.parse_args()
    raw = sys.stdin.buffer.read() if args.usb == "-" else Path(args.usb).read_bytes()
    if args.volume_controls or args.join_controls:
        fn = volume if args.volume_controls else joined
        sources = args.volume_controls or args.join_controls
        print(json.dumps(fn(raw, *(json.loads(p.read_text()) for p in sources)), indent=2))
        return
    if args.consumer_baseline:
        print(json.dumps(consumer(raw, json.loads(args.consumer_baseline.read_text())), indent=2))
        return
    if args.cadence_controls:
        print(json.dumps(cadence(raw, json.loads(args.cadence_controls.read_text())), indent=2))
        return
    result, observations = compare(raw)
    if args.observations:
        with args.observations.open("x") as output:
            json.dump(observations, output)
            output.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
