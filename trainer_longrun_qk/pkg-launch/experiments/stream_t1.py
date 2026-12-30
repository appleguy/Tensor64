"""Emit a standalone stdin program from the pinned shared experiments. No staging."""
import argparse
from pathlib import Path
import subprocess

PINS = {
    "t1_one_turn": "9538293273947d9fe206989491ae8ccf2b97dce2461c0304aefa1b8fcad21e47",
    "native_lm_eval": "dee63ba5cb421fd4674de6086ebc282971b518e766a465123144d2679ed774d6",
    "t1_arc_free": "24184ad67071fc58ed6380df841aa97cb2f1e9e8ae18a56b2cce678ee00de930",
    "t1_likelihood": "a05e879b3a0ed7fab6f38a2c039147213439fde06db26ab5b9292f5e19686085",
    "v6_throughput": "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f",
    "test_t1_likelihood": "3d30d8b503ca54b28287cef3565f224749c8e48818c8605fb3d6e6d52a6997a8",
    "t1_arithmark": "0ce2557a71e986ef6333cede1778358e4e31f4a575da4c699ca4adcb4f58764f",
}

BOOT = """
import subprocess, sys, types
pkg = sys.modules['experiments'] = types.ModuleType('experiments')
pkg.__path__ = []
for name, (raw, pin) in payload.items():
    if subprocess.check_output(['zhash', '-'], input=raw).decode().split()[0] != pin:
        raise ValueError('Unexpected source: ' + name)
    key = 'experiments.' + name
    module = sys.modules[key] = types.ModuleType(key)
    setattr(pkg, name, module)
    exec(compile(raw, key, 'exec'), module.__dict__)
if 'test_t1_likelihood' in payload:
    import unittest
    unittest.main(module=pkg.test_t1_likelihood, verbosity=2)
elif 't1_arithmark' in payload:
    pkg.t1_arithmark.main(pkg.v6_throughput)
elif 't1_one_turn' in payload:
    pkg.t1_one_turn.main(pkg.v6_throughput)
else:
    pkg.t1_likelihood.main(pkg.v6_throughput)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true")
    mode.add_argument("--arithmark", action="store_true")
    mode.add_argument("--one-turn", action="store_true")
    args = parser.parse_args()
    payload = {}
    for name, pin in PINS.items():
        if name == "t1_one_turn" and not args.one_turn:
            continue
        if name == "t1_arithmark" and not args.arithmark:
            continue
        if name == ("v6_throughput" if args.test else "test_t1_likelihood"):
            continue
        root = Path(__file__).parent if name.endswith("t1_likelihood") else args.experiments
        raw = (root / (name + ".py")).read_bytes()
        if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != pin:
            raise ValueError("Unexpected source: " + name)
        payload[name] = raw, pin
    print("payload =", repr(payload))
    print(BOOT)


if __name__ == "__main__":
    main()
