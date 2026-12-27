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
        off, on = arms[::3], arms[1:3]
        means = {label: {k: mean(r[k] for r in group) for k, v in group[0].items()
                         if type(v) in (int, float)} for label, group in (("off", off), ("on", on))}
        delta = {k: means["on"][k]-v for k, v in means["off"].items()}

        def response(model):
            scenarios = [a["delta"] for fit in model["fits"] for a in fit["arms"]
                         if a["background_kib"] == kib and not a["full_bundle"]
                         and a["background_bytes"] == tick.BENCH_BACKGROUND_BYTES]
            ranges = {key: [min(r[key] for r in scenarios), max(r[key] for r in scenarios)]
                      for key in scenarios[0]}
            return dict(delta=ranges, total_residual=[delta["total"]-v for v in reversed(ranges["total"])])

        counts = [round(mean(c["count"] for c in spans))
                  for spans in zip(*(a["consumer_spans"] for a in on))]
        measured = feedback.checksum_predictions(baseline, counts)
        pairs.append(dict(background_kib=kib, **means, delta=delta, calibrated=response(frozen),
                          observed_service=response(measured), observed_band_counts=counts,
                          unexposed_fraction=1-delta["total"]/delta["consumer_count"]))
    return dict(count_hz=tick.TICK_HZ, scope="CPU checksum and invalidation, read-only SD per band",
                calibration=calibration, samples=samples, pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("usb", help="USB log or - to read the raw stream")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--observations", type=Path, help="write Tick case inputs, no raw data")
    options.add_argument("--cadence-controls", type=Path, help="compare the cadence ROM with frozen fits")
    options.add_argument("--consumer-baseline", type=Path, help="score checksum responses from zero-load fits")
    args = p.parse_args()
    raw = sys.stdin.buffer.read() if args.usb == "-" else Path(args.usb).read_bytes()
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
