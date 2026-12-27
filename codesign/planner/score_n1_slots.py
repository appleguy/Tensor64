"""Score verified N1 soft-boot receipts against the frozen slot forecast."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean

POSITIONS = tuple(range(6, 64))
TICKS_PER_MS = 46_875
ORACLE_ZHASH = "f893b22e49b1950c1b87e8f56b8223c7647303a5756397b2ff8e5c50968a8852"
FORECAST_TERMS = ("total_ms", "pi_ms", "rsp_ms", "sd_ms", "other_ms", "loader_bytes")
OBSERVED_TERMS = ("total_ms", "cart_bytes", "dma_ms", "busy_ms", "service_gap_ms", "bursts")


def read_forecast(directory):
    base = json.loads((directory / "forecast.json").read_text())
    sensitivity = json.loads((directory / "slot-sensitivity.json").read_text())
    return {
        "P062": base["narrow"]["0.5"]["positions"],
        "P060": sensitivity["narrow_60"]["positions"],
        "W062": base["wide"]["0.5"]["positions"],
        "W060": sensitivity["wide_60"]["positions"],
    }


def differences(observed, predicted):
    return {
        "wall_residual_ms": observed["total_ms"] - predicted["total_ms"],
        "loader_residual_bytes": observed["cart_bytes"] - predicted["loader_bytes"],
    }


def score_boot(result, forecast):
    if result["tokens"] != 64 or result["steps"] != len(POSITIONS):
        raise ValueError("expected 64 verified tokens and 58 measured steps")
    samples = result["samples"]
    if tuple(sample["pos"] for sample in samples) != POSITIONS:
        raise ValueError("samples must cover positions 6 through 63 in order")
    if set(forecast) != {str(pos) for pos in POSITIONS}:
        raise ValueError("forecast positions differ from the measured window")

    rows = []
    for sample in samples:
        token, dma, busy, cart_bytes, bursts = (
            sample[key] for key in ("token_ticks", "dma_ticks", "busy_ticks", "cart_bytes", "bursts")
        )
        if any(type(value) is not int or value <= 0 for value in (token, dma, busy, cart_bytes, bursts)):
            raise ValueError("expected positive integer counters")
        if not dma <= busy <= token:
            raise ValueError("DMA, busy and token counters disagree")
        pos = sample["pos"]
        predicted = {key: forecast[str(pos)][key] for key in FORECAST_TERMS}
        if not all(isfinite(value) for value in predicted.values()):
            raise ValueError("forecast contains non-finite values")
        observed = dict(total_ms=token / TICKS_PER_MS, cart_bytes=cart_bytes,
                        dma_ms=dma / TICKS_PER_MS, busy_ms=busy / TICKS_PER_MS,
                        service_gap_ms=(busy - dma) / TICKS_PER_MS, bursts=bursts)
        rows.append(dict(pos=pos, id=sample["id"], crc=sample["crc"], predicted=predicted,
                         observed=observed, profile=sample["profile"],
                         **differences(observed, predicted)))
    metadata = {key: result[key] for key in ("vi", "kept", "sd", "place", "slots", "slot_map")}
    return dict(arm=result["arm"], oracle_zhash=result["oracle_zhash"],
                metadata=metadata, positions=rows, **summarize(rows))


def summarize(rows):
    observed = {key: mean(row["observed"][key] for row in rows) for key in OBSERVED_TERMS}
    predicted = {key: mean(row["predicted"][key] for row in rows) for key in FORECAST_TERMS}
    return dict(observed=observed, predicted=predicted, **differences(observed, predicted),
                wall_mae_ms=mean(abs(row["wall_residual_ms"]) for row in rows),
                loader_mae_bytes=mean(abs(row["loader_residual_bytes"]) for row in rows))


def compare_pair(control, variant):
    rows = []
    for old, new in zip(control["positions"], variant["positions"], strict=True):
        predicted = {key: new["predicted"][key] - old["predicted"][key] for key in FORECAST_TERMS}
        observed = {key: new["observed"][key] - old["observed"][key] for key in OBSERVED_TERMS}
        rows.append(dict(pos=old["pos"], predicted=predicted, observed=observed,
                         **differences(observed, predicted)))
    return dict(positions=rows, **summarize(rows))


def score(results, forecasts):
    arms = tuple(result["arm"] for result in results)
    orders = (("P062", "P060", "P060", "P062"), ("W062", "W060", "W060", "W062"))
    if arms not in (*orders, orders[0] + orders[1]):
        raise ValueError("expected P or W ABBA, or P ABBA followed by W ABBA")
    expected = [(row["pos"], row["id"], row["crc"]) for row in results[0]["samples"]]
    for result in results:
        observed = [(row["pos"], row["id"], row["crc"]) for row in result["samples"]]
        if result["oracle_zhash"] != ORACLE_ZHASH or observed != expected:
            raise ValueError("oracle or per-position token/CRC differs across boots")
    boots = [score_boot(result, forecasts[result["arm"]]) for result in results]
    groups = {}
    for i in range(0, len(boots), 4):
        a, b, c, d = boots[i:i + 4]
        pairs = [compare_pair(a, b), compare_pair(d, c)]
        groups[a["arm"][0]] = dict(pairs=pairs, **summarize(
            [row for pair in pairs for row in pair["positions"]]))
    return dict(oracle_zhash=ORACLE_ZHASH, boots=boots, slot_penalty_60_minus_62=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-dir", type=Path, required=True)
    parser.add_argument("captures", type=Path, nargs="+", help="verified capture.json files in ABBA order")
    args = parser.parse_args()
    if len({path.resolve() for path in args.captures}) != len(args.captures):
        parser.error("provide one distinct capture file per soft boot")
    try:
        results = [json.loads(path.read_text())["result"] for path in args.captures]
        report = score(results, read_forecast(args.forecast_dir))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
