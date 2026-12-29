"""Emit the pinned paired fact evaluator as an existing T1-style stdin program."""
import argparse
from pathlib import Path
import runpy
import subprocess

MEASURE = "fefdf39a8eed90856fcf41253f05822ef3c41e8ce3307a106e999d6bf757c527"
ADAPTER = "a9c01d5ab6c6f781cf68d2e2afd257a9754c3d584708858bdc0ff123d2881169"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiments", type=Path)
    args = cli.parse_args()
    driver = runpy.run_path(str(args.experiments / "stream_t1.py"))
    pins = {name: pin for name, pin in driver["PINS"].items() if name != "test_t1_likelihood"}
    pins.update(fact_assignment=MEASURE, t1_fact_assignment=ADAPTER)
    payload = {}
    for name, pin in pins.items():
        root = Path(__file__).parent if name == "t1_fact_assignment" else args.experiments
        raw = (root / (name + ".py")).read_bytes()
        if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != pin:
            raise ValueError("Unexpected source: " + name)
        payload[name] = raw, pin
    boot = driver["BOOT"]
    entry = "pkg.t1_likelihood.main(pkg.v6_throughput)"
    if boot.count(entry) != 1:
        raise ValueError("Unexpected shared T1 stdin entry")
    print("payload =", repr(payload))
    print(boot.replace(entry, "pkg.t1_fact_assignment.main(pkg.v6_throughput)"))


if __name__ == "__main__":
    main()
