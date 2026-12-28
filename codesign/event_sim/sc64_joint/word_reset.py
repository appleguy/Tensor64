"""Test the local CPU reset sampling edge with the original RAM as a witness."""
import argparse
import json
from pathlib import Path
import subprocess

from .ledger import check
from .replay_score import records
from .word_test import source


def score(text):
    check(text.splitlines().count("RESET_OK") == 1, "incomplete clocked reset")
    rows = records(text, "RESET", "phase mask held request committed".split())
    restart, = records(text, "RESTART", ["clocks", "fetches"])
    check(len(rows) == 21 and restart["fetches"] == 42, "incomplete resets")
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
    return dict(metrics=metrics, cases=rows)


def run(fpga, build):
    results, metrics = {}, {}
    for variant in ("word-decode", "word-adjacent-decode", "word-bytes-decode"):
        name = "reset_" + variant.replace("-", "_")
        cmd = f"export TMPDIR=$PWD; iverilog -g2012 -s tb_ram -o {name} /dev/stdin && vvp {name}"
        result = subprocess.run(["fleet-ssh", "-C", str(build), "mac.local", cmd],
                                input=source(fpga, variant, "word_reset_tb.sv"),
                                text=True, stdout=subprocess.PIPE)
        check(result.returncode == 0, result.stdout[-800:])
        data = score(result.stdout)
        results[variant] = data
        metrics.update({name + "_" + k: v for k, v in data["metrics"].items()})
    return dict(metrics=metrics, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fpga", type=Path)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.fpga, args.build), indent=2))
