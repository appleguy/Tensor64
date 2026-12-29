"""Check the exported witnesses independently and exercise the guest template."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from codesign.tick_e2e.codec import loads
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.verify_schedule import Interval, verify_schedule
from ahead_v8 import build, check_layout, geometry, load_inputs, render

HERE = Path(__file__).parent


def rejected(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("invalid witness or grant accepted")


def check(report):
    for mode, plan in report["plans"].items():
        graph = loads(json.dumps(plan["graph"]))
        prices = {k: Quantity(**v) for k,v in plan["prices"].items()}
        witness = {s["event_id"]: Interval(s["start"], s["end"]) for s in plan["timeline"]}
        assert verify_schedule(graph, prices, witness) == plan["critical"]
        claims = plan["attribution"]
        assert claims["service"]["bytes"] == 2353152 and claims["service"]["calls"] == 84
        assert claims["transfer"]["bytes"] == 3137536 and claims["transfer"]["calls"] == 112
        for key in report["eligible"]:
            transfer = key + ".transfer"
            assert witness[key+".ready"].end <= witness[transfer].start
            assert witness[transfer].end == witness[key+".join"].start
            assert witness[key+".use"].end == witness[key+".release"].end
        gate = "v8.l10.e7.gate.r0"
        up = "v8.l10.e7.up.r0"
        assert witness[gate+".restore"].end <= witness[up+".select"].start
        start = witness[gate+".use"].start
        assert (witness[up+".service"].start == start) == (mode == "ahead")
        bad = up+".transfer"
        rejected(verify_schedule, graph, prices, {**witness, bad: Interval(start, start+prices[bad].value)})
        release = gate+".release"
        rejected(verify_schedule, graph, prices, {**witness, release: Interval(start, start)})
    assert len(report["eligible"]) == 45
    rejected(check_layout, geometry(), 0x12001000)


def guest():
    with TemporaryDirectory(dir=HERE) as scratch:
        exe = Path(scratch)/"policy"
        subprocess.run(["cc","-std=c11","-Wall","-Werror","-I",str(HERE),
                        "-x","c","-","-o",str(exe)], input="""
#include "ahead_policy.inc"
#include <assert.h>
int main(void) {
    for (unsigned j=0; j<28; ++j)
        assert(ahead_next(j) == (j < 15 ? j+1 : 16));
    assert(ahead_next(~0u) == 16);
}
""", text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timed", type=Path)
    parser.add_argument("--witness", type=Path, default=HERE/"ahead_witness.json")
    args = parser.parse_args()
    report = json.loads(args.witness.read_text())
    check(report)
    guest()
    inputs = load_inputs(args.timed)
    first = build(inputs)
    bindings, eligible = first[3], first[5]
    assert sorted(eligible) == report["eligible"]
    allowed = {bindings[key]["ordinal"] - 1 for key in eligible}
    assert (HERE / "ahead_policy.inc").read_text() == render(allowed)
    inputs[2]["waves"] = [w for w in inputs[2]["waves"] if w["phase"] <= 2]
    assert first == build(inputs)
    priced = build(inputs, submit=100, poll=50, fallback=7)
    assert priced[2][0].sd.value == first[2][0].sd.value-150
    assert priced[6][first[2][0].id]["tail"].value == first[6][first[2][0].id]["tail"].value+7
    print("PASS verified schedules, rejected overlap and early reuse, C ordinals, causal binding, cost split")

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
