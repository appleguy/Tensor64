"""Validate the emitted guest template, bounds and the independent timing witness."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from codesign.tick_e2e.codec import loads
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.verify_schedule import Interval, verify_schedule
from head_pi_template import admitted, render, validate, PACKED_LBA
from head_pi_tick import validate_ranges


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("accepted invalid input")


def test_header(folder, packets):
    assert (folder/"head_pi_policy.inc").read_text() == render(packets)
    with TemporaryDirectory(dir=folder) as scratch:
        exe = Path(scratch)/"head"
        subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-I",str(folder),
                        "-x","c","-","-o",str(exe)], input=r"""
#include <stdio.h>
#include <assert.h>
#include "head_pi_policy.inc"
int main(void) {
    for (unsigned i=0; i<HP_COUNT; ++i)
        printf("%u %u %u %u %u %u %u %u %u\n",hp_next(i),hp_slot(i),hp_cart(i),
               hp_lba(i),hp_row(i),hp_first(i),hp_rows(i),hp_valid(i),hp_sectors(i));
    assert(hp_next(~0u)==HP_COUNT && !hp_cart(HP_COUNT) && !hp_sectors(HP_COUNT));
}
""", text=True, check=True)
        rows = subprocess.check_output([exe], text=True).splitlines()
        assert len(rows)==len(packets)
        for i,(row,p) in enumerate(zip(rows,packets)):
            assert list(map(int,row.split())) == [i+1,i%2,p.cart,PACKED_LBA+p.sector,
                                                   p.row,p.row,p.rows,p.valid,p.padded//512]


def test(folder, path):
    packets = admitted()
    test_header(folder, packets)
    reject(validate, packets[:-1])
    reject(validate, packets[:-1]+[replace(packets[-1],padded=65536)])
    reject(validate_ranges, [(0,65536),(65472,131008)], [], 65536)
    reject(validate_ranges, [(0,65536),(65536,131071)], [], 65536)
    reject(validate_ranges, [(0,65536),(65536,131072)], [(100000,110000)], 65536)
    evidence = json.loads(path.read_text())
    ranges = evidence["geometry"]["landings"]
    for arm in evidence["witnesses"].values():
        graph = loads(json.dumps(arm["graph"]))
        prices = {k: Quantity(**v) for k,v in arm["prices"].items()}
        spans = {s["event_id"]:Interval(s["start"],s["end"]) for s in arm["timeline"]}
        assert verify_schedule(graph, prices, spans) == arm["critical"]
        assert len(graph.leases)==617
        assert sum(e.operation=="ordered_reduce" for e in graph.events)==39
        bindings = [s["binding"] for s in arm["timeline"] if s["binding"]]
        assert len(bindings)==308
        for i,(b,p) in enumerate(zip(bindings,packets)):
            lo,hi = ranges[i%2]
            assert lo == b["destination"] and lo+p.padded <= hi
            assert b["row"] == p.row and b["valid"] == p.valid and b["cart"] == p.cart
        for node, before in [("2.acquire","0.consume"),("307.publish","307.join"),
                             ("307.consume","306.consume"),("306.release","306.consume")]:
            start = spans[before].start
            duration = spans[node].end-spans[node].start
            reject(verify_schedule, graph, prices, {**spans,node:Interval(start,start+duration)})
    print("PASS 308 C descriptors, 39 reductions, tail, alias rejection, lease and ordering faults")


if __name__ == "__main__":
    test(Path(__file__).parent, Path(sys.argv[1]))

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
