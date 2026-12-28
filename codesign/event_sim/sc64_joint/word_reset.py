"""Test the local CPU reset sampling edge with the original RAM as a witness."""
import argparse
import json
from pathlib import Path
import subprocess

from .ledger import check
from .replay_score import records
from .word_test import source


def score(text, pending=False, pair=False):
    check(text.splitlines().count("RESET_OK") == 1, "incomplete clocked reset")
    rows = records(text, "RESET", "phase mask held request committed".split())
    restart, = records(text, "RESTART", ["clocks", "fetches"])
    check(len(rows) == 21 and restart["fetches"] == (126 if pending or pair else 42), "incomplete resets")
    metrics = dict(restart, cases=len(rows))
    for phase, name in enumerate(("at_request", "at_ack", "after_ack")):
        subset = [row for row in rows if row["phase"] == phase]
        check(sorted(row["mask"] for row in subset) == [1, 2, 3, 4, 8, 12, 15],
              "wrong store masks")
        for key in ("held", "request", "committed"):
            check(all(row[key] in (0, 1) for row in subset), "missing outcome")
            metrics[name + "_" + key] = sum(row[key] for row in subset)
        check(phase == 0 or metrics[name + "_committed"] == 7,
              "completed transaction lost data")
    if pending or pair:
        pulses = records(text, "PULSE", "phase mask target overlap committed".split())
        for target in (0, 480):
            for phase in range(3):
                masks = sorted(p["mask"] for p in pulses if p["target"] == target and p["phase"] == phase)
                check(masks == [1, 2, 3, 4, 8, 12, 15], "incomplete short pulse")
        check(len(pulses) == 42 and all(p["committed"] == 1 for p in rows + pulses),
              "store lost on restart")
        if pair:
            check(all(p["request"] == 1 for p in rows), "direct byte write missed request")
        counter = "fetch_after_request" if pair else "fetch_during_drain"
        metrics[counter] = sum(p["overlap"] for p in pulses)
        metrics.update(short_resets=len(pulses), stored=len(rows)+len(pulses),
                       fetch_same_address=sum(p["overlap"] for p in pulses if p["target"] == 0))
        return dict(metrics=metrics, cases=rows, pulses=pulses)
    return dict(metrics=metrics, cases=rows)


def run(fpga, build, pending=False, pair=False):
    results, metrics = {}, {}
    options = ("word-pending-decode",) if pending else ("word-decode", "word-adjacent-decode", "word-bytes-decode")
    if pair:
        options = ("word-pair-decode",)
    for variant in options:
        name = "reset_" + variant.replace("-", "_")
        cmd = f"export TMPDIR=$PWD; iverilog -g2012 -s tb_ram -o {name} /dev/stdin && vvp {name}"
        result = subprocess.run(["fleet-ssh", "-C", str(build), "mac.local", cmd],
                                input=source(fpga, variant, "word_reset_tb.sv"),
                                text=True, stdout=subprocess.PIPE)
        check(result.returncode == 0, result.stdout[-800:])
        data = score(result.stdout, pending, pair)
        results[variant] = data
        metrics.update({name + "_" + k: v for k, v in data["metrics"].items()})
    return dict(metrics=metrics, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fpga", type=Path)
    parser.add_argument("build", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--pending", action="store_true")
    variant.add_argument("--pair", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.fpga, args.build, args.pending, args.pair), indent=2))
