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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("usb", help="USB log or - to read the raw stream")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--observations", type=Path, help="write Tick case inputs, no raw data")
    options.add_argument("--cadence-controls", type=Path, help="compare the cadence ROM with frozen fits")
    args = p.parse_args()
    raw = sys.stdin.buffer.read() if args.usb == "-" else Path(args.usb).read_bytes()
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
