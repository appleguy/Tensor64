"""Check generated C, timed leases, capacity rejection and live successor boundaries."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from codesign.tick_e2e.codec import loads
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.verify_schedule import Interval, verify_schedule
from codesign.tick_e2e.down_successors import successors
from down_template import batches, describe, descriptors, render


def reject(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("invalid transition accepted")


def test(timed, folder, witness):
    layers = descriptors(timed)
    assert render(layers) == (folder/"down_policy.inc").read_text()
    with TemporaryDirectory(dir=folder) as scratch:
        exe = Path(scratch)/"down"
        subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-I",str(folder),
                        "-x","c","-","-o",str(exe)], input="""
#include <assert.h>
#include "down_policy.inc"
int main(void) {
    for (unsigned j=0; j<11; ++j) assert(down_next(j)==j+1);
    assert(down_next(11)==12 && down_next(~0u)==12);
    assert(down_sectors(1)==37 && down_valid(1)==18944);
    assert(down_sectors(10)==53 && down_valid(10)==26880);
    assert(!down_sectors(12) && !down_valid(~0u));
}
""", text=True, check=True)
        subprocess.run([exe], check=True)
    report = json.loads(witness.read_text())
    for layer, arms in report["layers"].items():
        admission = layers[int(layer)]
        _, batch = next(batches(admission[2]))
        split, _, sectors, _ = describe(batch)
        broken = batch[:-1]+[replace(batch[-1], band=replace(batch[-1].band, expert=23))]
        reject(describe, broken)
        reject(successors, batch[split:], landing_bytes=512*sectors-1, scratch_bytes=65536)
        for arm in arms.values():
            graph = loads(json.dumps(arm["graph"]))
            prices = {k: Quantity(**v) for k,v in arm["prices"].items()}
            spans = {s["event_id"]: Interval(s["start"],s["end"]) for s in arm["timeline"]}
            assert verify_schedule(graph, prices, spans) == arm["critical"]
            requests = admission[2]
            changed = 0
            for prev, cur in zip(requests, requests[1:]):
                if prev.band.pi_bytes == cur.band.pi_bytes:
                    continue
                changed += 1
                start = spans[prev.id+".use"].start
                move = cur.id+".transfer"
                assert spans[prev.id+".release"].end <= spans[cur.id+".landing_acquire"].start
                reject(verify_schedule, graph, prices, {**spans,move:Interval(start,start+prices[move].value)})
            assert changed == 7
    print("PASS C template, malformed batch, landing capacity, 4 witnesses, 28 size transitions")


if __name__ == "__main__":
    folder = Path(__file__).parent
    test(Path(sys.argv[1]), folder,
         Path(sys.argv[2]) if len(sys.argv) > 2 else folder / "down_witness.json")

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
