"""Reduce ordered active PI probes to incremental W8 command service."""
import argparse
import json
from pathlib import Path

from ..v8_sd_profile import observations
from .firmware_grants import vectors
from .firmware_reader_score import parse
from .ledger import check
from .run import read_log


def debit(serial, active):
    for k in ("run", "lba", "addr", "width", "stores", "visits"):
        check(serial[k] == active[k], "unmatched SD service")
    check(serial["under"] == 0 and serial["returned"] <= active["start"], "busy serial control")
    control = serial["ready"]-serial["start"]
    paired = active["ready"]-active["start"]
    delta = paired-control
    # Charge only a positive excess, rounded to the nearest CP0 Count.
    return dict(isolated=control, paired=paired, delta=delta,
                count=max(0, (15*delta+16)//32), under=active["under"], stops=active["stops"])


def score(plan, physical, text):
    rows, runs = vectors(plan["samples"])
    # All launches are supplied by the manifest. The reader's optional
    # equal-lead diagnostic is not an input to these SD service deltas.
    pins = parse(rows, runs, text, 1, observations(physical), 0)
    prices, details = {}, {}
    at = 0
    for key, run in runs.items():
        at += run["callbacks"]
        isolated, active = pins["sd"][at:at+2]
        at += 2
        info = debit(isolated, active)
        prices[key] = info["count"]
        details[key] = info
    check(at == len(pins["sd"]), "unpriced command")
    s = pins["summary"]
    metrics = {k: s[k] for k in ("commands", "pi_commands", "pi_B", "sd_B", "visits",
                                  "stores", "under", "paused", "stops", "low", "peak", "debt")}
    metrics.update(probes=len(details), two_pi=sum(r["callbacks"] == 2 for r in runs.values()),
                   min_delta=min(d["delta"] for d in details.values()),
                   max_delta=max(d["delta"] for d in details.values()),
                   max_count=max(prices.values()))
    return dict(evidence="RTL-SIM", share=1, metrics=metrics, prices=prices, details=details,
                sd=pins["sd"], pi=pins["pi"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "physical", "log", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    result = score(json.loads(args.plan.read_text()), json.loads(args.physical.read_text()),
                   read_log(args.log, "FR_OK,"))
    with args.output.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(result["metrics"])


if __name__ == "__main__":
    main()
