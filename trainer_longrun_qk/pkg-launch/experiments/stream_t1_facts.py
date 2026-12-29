"""Emit the pinned paired fact evaluator as an existing T1-style stdin program."""
import argparse
from pathlib import Path
import runpy
import subprocess

MEASURE = "fefdf39a8eed90856fcf41253f05822ef3c41e8ce3307a106e999d6bf757c527"
BINDING_PANEL = "bc931687374e759ad988b6d01e09fa0e3d409589d2428376f9e44cb041919ff7"
ADAPTER = "d52bac0e41ffbe8b7a74071ff6d30b64bbc53644356c54efdb7d2b241b8fca1a"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiments", type=Path)
    cli.add_argument("--binding-panel", type=Path, help="Bundle the original Engram panel source")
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
    if args.binding_panel is not None:
        raw = args.binding_panel.read_bytes()
        if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != BINDING_PANEL:
            raise ValueError("Unexpected Engram panel source")
        payload["klm_binding_transfer"] = raw, BINDING_PANEL
    boot = driver["BOOT"]
    entry = "pkg.t1_likelihood.main(pkg.v6_throughput)"
    if boot.count(entry) != 1:
        raise ValueError("Unexpected shared T1 stdin entry")
    print("payload =", repr(payload))
    target = "pkg.t1_fact_assignment.main(pkg.v6_throughput)"
    if args.binding_panel is not None:
        target = "pkg.t1_fact_assignment.main(pkg.v6_throughput, pkg.klm_binding_transfer)"
    print(boot.replace(entry, target))


if __name__ == "__main__":
    main()
