"""Change one PI service price and execute both selected streams in jg_run."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from codesign.tick_e2e import joint_residency as jr
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.joint_guest import Wave, array, emit, plan
from joint_v8 import grant, workload


def ticks(n):
    return Quantity(n, "cp0_tick", "fixture", "ordered unequal landings")


def fixture():
    # Both endpoints require slot 0. The two interior packets fit either
    # landing. At most two of the three successor PIs can run early.
    requests, carry, prices = [], [], {}
    for i, (sectors, cost) in enumerate(((2, 5), (1, 2), (1, 6), (2, 4))):
        key = f"p{i}"
        band = jr.Band(key, "fixture", 0, 0, "catalog", i, 1024*i, 100+2*i,
                       sectors, 512*sectors, 512*sectors)
        carry.append(jr.Resident("cart", band, 0x1000+1024*i, key+".lease", "ready"))
        prices[key+".use"] = ticks(10)
        requests.append(jr.Request(key, band, "route", (key+".use",),
                                   ticks(1), ticks(cost), ticks(1)))
    grants = {"cart": grant([(0x1000, 0x2000)]),
              "rdram": grant([(0x80001000, 0x80001400), (0x80002000, 0x80002200)])}
    policy = jr.Policy(mode="fixed", keep=tuple(("cart", r.id) for r in requests))
    return Wave(workload("landing", requests, prices, {}), tuple(requests), grants,
                tuple(carry), policy, frozenset(r.id for r in requests[1:]),
                {r.id: ticks(1) for r in requests})


def compile_case(wave, name, expected, saving):
    selected, serial, audit = plan(wave, refine=False)
    assert audit["landing_solver"] == "OPTIMAL"
    assert audit["selection"] == "RESIDENT_PI_VERIFIED"
    rows = emit(wave, selected)
    issues = [(i, d) for i, op, _, d in rows if op == "PI_ISSUE"]
    assert issues == list(enumerate(expected)), issues
    assert selected.traffic == serial.traffic and selected.traffic.pi_bytes == 3072
    assert selected.result.makespan == serial.result.makespan - saving
    print(name, audit, issues)
    return rows


C = r"""
#include <assert.h>
struct observed { unsigned issued, used, released, early; };
static int step(void *ctx, const struct jg_action *a) {
    struct observed *s = ctx;
    switch (a->opcode) {
    case JG_PI_ISSUE:
        assert(a->request == s->issued++);
        if (a->request > s->released) s->early |= 1u << a->request;
        break;
    case JG_PI_JOIN_RESTORE: assert(a->request == s->released); break;
    case JG_USE: assert(a->request == s->used++); break;
    case JG_RELEASE: assert(a->request == s->released++); break;
    default: return JG_BAD;
    }
    return JG_DONE;
}
static unsigned run(const struct jg_action *rows, size_t count) {
    struct jg_cursor cursor;
    struct jg_cart cart = {.catalog=true};
    struct jg_ram ram[2];
    struct observed s = {0};
    jg_init(&cursor, 4, &cart, 1, ram, 2);
    assert(jg_run(&cursor, rows, count, step, &s) == JG_DONE);
    assert(s.issued == 4 && s.used == 4 && s.released == 4);
    return s.early;
}
int main(void) {
    assert(run(low, sizeof(low)/sizeof(*low)) == ((1u<<2)|(1u<<3)));
    assert(run(high, sizeof(high)/sizeof(*high)) == ((1u<<1)|(1u<<2)));
    return 0;
}
"""


if __name__ == "__main__":
    wave = fixture()
    req = list(wave.requests)
    req[1] = replace(req[1], pi=ticks(9))
    low = compile_case(wave, "low", [0, 0, 1, 0], 10)
    high = compile_case(replace(wave, requests=tuple(req)), "high", [0, 1, 0, 0], 15)
    assert [(i, op) for i, op, _, _ in low] != [(i, op) for i, op, _, _ in high]
    # A bounded search always leaves the existing verified plans available.
    limited, _, audit = plan(wave, jr.Budget(seconds_per_candidate=1e-6), refine=False)
    assert limited.result.makespan <= 57 and emit(wave, limited)
    if audit["landing_solver"] == "UNKNOWN":
        assert audit["selection"] == "EARLY_VERIFIED" and limited.candidates_unknown == 1
    code = '#include "joint_guest_consumer.h"\n'+array("low", low)+array("high", high)+C
    with TemporaryDirectory(dir=sys.argv[1]) as tmp:
        binary = str(Path(tmp)/"consumer")
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        "-I"+str(Path(__file__).resolve().parent), "-x", "c", "-", "-o", binary],
                       text=True, input=code, check=True, env={**os.environ,"TMPDIR":str(Path(tmp).resolve())})
        subprocess.run([binary], check=True)

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79
