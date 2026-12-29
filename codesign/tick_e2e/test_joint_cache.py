"""Exercise cache boundaries from planned DMA to compiled guest actions."""
from dataclasses import replace
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

REPO = Path(__file__).resolve().parents[2]
from codesign.tick_e2e import joint_cache as jc, joint_guest as jg, joint_residency as jr
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import ModelWorkload
HOST_INCLUDE = REPO / "benchmarks/n64/tinybrain_staged_native"


def fixture(name, packets, windows, scope, *, eligible=(), extra_uses=(), assembly=None):
    """Graph and explicit fixture clocks; use real solver placement/residency."""
    def ticks(n):
        return Quantity(n, "cp0_tick", "fixture", "host coherence test")

    events = [Event("entry", "entry", (), (), name),
              Event("route", "admitted", ("entry",), (), name)]
    requests, carry, prices, setup, cart_windows = [], [], {}, {}, []
    prior = "route"
    for idx, (key, band, source) in enumerate(packets):
        users = ("use" + str(idx),)
        if idx == 0:
            users += extra_uses
        requests.append(jr.Request(key, band, "route", users,
                                   None if assembly else ticks(11), ticks(50), ticks(4)))
        carry.append(jr.Resident("cart", band, source, f"cart.{idx}", "cart.ready"))
        cart_windows.append((source, source + band.sd_bytes))
        if not assembly:
            setup[key] = ticks(2)
        for use in users:
            events.append(Event(use, "consume", (prior,), ("cpu",), name, use))
            prices[use] = ticks(30)
            prior = use
    events.append(Event("done", "done", (prior,), (), name))
    grants = {kind: jr.Grant(tuple(ranges), align=16, guard_before=0, guard_after=0)
              for kind, ranges in (("cart", cart_windows), ("rdram", windows))}
    policy = jr.Policy(mode="fixed", keep=tuple(("cart", b.id) for _, b, _ in packets))
    return jg.Wave(ModelWorkload(Graph(tuple(events), complete=True), prices, name, {}),
                   tuple(requests), grants, tuple(carry), policy, frozenset(eligible),
                   setup, assembly=assembly, cache=scope)


def compile_c(code):
    with TemporaryDirectory(dir=Path.cwd()) as folder:
        binary = Path(folder) / "probe"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        f"-I{HOST_INCLUDE}", "-x", "c", "-", "-o", str(binary)],
                       input=code, text=True, check=True, env={**os.environ, "TMPDIR": folder})
        subprocess.run([binary], check=True, env={**os.environ, "TMPDIR": folder})


def transfer_with_tail(evict):
    """Two owners reuse a line. An optional CPU alias evicts the first owner's store."""
    cache = jc.Replay(complete_cpu=True)
    lo = 0x80004000
    cache.acquire(jc.Lease("first", lo, lo + 32))
    cache.touch(jc.Touch("first", lo + 31, 1, "store"))
    cache.release("first")
    if evict:
        cache.acquire(jc.Lease("alias", lo + 0x2000, lo + 0x2020))
        cache.touch(jc.Touch("alias", lo + 0x2000, 1, "store"))
        cache.touch(jc.Touch("alias", lo + 0x2010, 1, "store"))
        cache.release("alias")
    cache.acquire(jc.Lease("second", lo, lo + 32))
    cache.begin(jc.Dma(9, "second", lo + 2, 19))
    cache.join(9)
    cache.release("second")
    return cache.finish()


class TestCoherence(unittest.TestCase):
    def test_dirty_ownership_order_and_aligned_tail_in_c(self):
        dirty, evicted = [transfer_with_tail(v) for v in (False, True)]
        self.assertEqual(dirty.boundaries[0].actions, (jc.Action(jc.Op.WBINV, 0x80004000, 32),))
        self.assertEqual(evicted.boundaries[0].actions, ())
        self.assertEqual(evicted.accesses[-1].dirty_victim, 0x80004010)
        self.assertEqual(dirty.boundaries[1], evicted.boundaries[1])
        self.assertEqual(evicted.known_sets[0], (0, (0x80006000, True)))
        compile_c('#include "joint_cache_actions.h"\n#include <assert.h>\n#include <string.h>\n'
                  + jc.c_array("dirty", dirty) + jc.c_array("evicted", evicted) + r"""
enum { BASE = 0x80004000u, ALIAS = BASE + 0x2000u };
struct bus {
    uint32_t tags[2];
    bool dirty[2];
    unsigned char cache[32], ram[32];
    unsigned log[8], used;
};
static bool hit(void *ctx, enum jc_op op, uint32_t address, uint32_t size)
{
    struct bus *b = ctx;
    b->log[b->used++] = op;
    for (uint32_t p = address; p < address + size; p += 16) {
        unsigned i = (p & 16) / 16;
        if (b->tags[i] != p) continue;
        if (b->dirty[i] && op != JC_INV)
            memcpy(b->ram + p - BASE, b->cache + 16 * i, 16);
        b->dirty[i] = false;
        if (op != JC_WB) b->tags[i] = 0;
    }
    return true;
}
static void fence(void *ctx)
{
    struct bus *b = ctx;
    b->log[b->used++] = 99;
}
static const struct jc_ops ops = {hit, fence};
static void run(const struct jc_plan *plan, bool earlier_eviction)
{
    struct bus b = {0};
    struct jc_cursor c = {0};
    b.cache[31] = 9;
    b.tags[1] = BASE + 16;
    b.dirty[1] = true;
    if (earlier_eviction) {
        memcpy(b.ram + 16, b.cache + 16, 16);
        b.tags[1] = ALIAS + 16;
    }
    assert(jc_cache_step(&c, plan, 9, JC_BEFORE_WRITE, BASE+2, 19, BASE, BASE+32, &ops, &b));
    memset(b.ram + 2, 4, 19);
    assert(jc_cache_step(&c, plan, 9, JC_AFTER_WRITE, BASE+2, 19, BASE, BASE+32, &ops, &b));
    assert(jc_done(&c, plan));
    for (unsigned i=0; i<32; i++)
        assert(b.ram[i] == (i == 31 ? 9 : (i >= 2 && i < 21 ? 4 : 0)));
    assert(b.used == (earlier_eviction ? 3u : 4u));
    if (!earlier_eviction) assert(b.log[0] == JC_WBINV);
    assert(b.log[b.used-3] == 99 && b.log[b.used-2] == JC_INV && b.log[b.used-1] == 99);
    if (earlier_eviction) assert(b.tags[1] == ALIAS + 16 && b.dirty[1]);
}
int main(void)
{
    struct bus b = {0};
    struct jc_cursor c = {0};
    run(&dirty, false);
    run(&evicted, true);
    assert(!jc_cache_step(&c, &dirty, 9, JC_AFTER_WRITE, BASE+2,19,BASE,BASE+32,&ops,&b));
    assert(!jc_cache_step(&c, &dirty, 9, JC_BEFORE_WRITE, BASE+2,19,BASE,BASE+32,&ops,&b));
    c = (struct jc_cursor){0};
    assert(!jc_cache_step(&c, &dirty, 9, JC_BEFORE_WRITE, BASE+2,19,BASE,BASE+48,&ops,&b));
    assert(b.used == 0);
    struct jc_action invalid[] = {{BASE, 16, JC_WBINV}, {BASE+16, 32, JC_WBINV}};
    struct jc_boundary rows[] = {dirty.boundaries[0]};
    rows[0].count = 2;
    const struct jc_plan bad = {rows, 1, invalid, 2};
    c = (struct jc_cursor){0};
    assert(!jc_cache_step(&c, &bad, 9, JC_BEFORE_WRITE, BASE+2,19,BASE,BASE+32,&ops,&b));
    assert(b.used == 0);
}
""")

    def test_alias_and_ownership_rejections_and_read_direction(self):
        lo = 0x80004000
        replay = jc.Replay(complete_cpu=True)
        replay.acquire(jc.Lease("cpu", lo, lo + 32))
        replay.touch(jc.Touch("cpu", lo, 1, "store"))
        replay.begin(jc.Dma(1, "cpu", lo + 1, 3, writes_ram=False))
        with self.assertRaises(jc.Conflict):
            replay.touch(jc.Touch("cpu", lo, 16, "load"))
        with self.assertRaises(jc.Conflict):
            replay.release("cpu")
        with self.assertRaises(jc.Conflict):
            replay.acquire(jc.Lease("other", lo, lo + 16))
        replay.join(1)
        with self.assertRaises(jc.Conflict):
            replay.begin(jc.Dma(2, "cpu", lo + 30, 3))
        with self.assertRaises(jc.Conflict):
            replay.touch(jc.Touch("cpu", lo + 0x20000000, 1, "store"))
        plan = replay.finish()
        self.assertEqual(plan.boundaries[0].actions, (jc.Action(jc.Op.WB, lo, 16),))
        self.assertEqual(plan.boundaries[1].actions, ())

    def test_solver_reuses_or_alternates_owners(self):
        lo, alt = 0x80100000, 0x80102000
        packets = [(f"r{i}", jr.Band(f"b{i}", "fixture", 0, 0, "test", i,
                     i*512, 20+i, 1, 512, 502), 0x12000000 + i*512) for i in range(2)]
        footprints = jc.WaveCache((), {
            "use0": (jc.Touch("case.rdram.0@0", lo, 1, "store"),),
            "use1": (),
        }, complete_cpu=True)
        wave = fixture("case", packets, [(lo, lo+512), (alt, alt+512)],
                       footprints, eligible={"r1"})
        selected, serial, audit = jg.plan(wave)
        sc, se = jg.emit_cache(wave, serial), jg.emit_cache(wave, selected)
        self.assertLess(selected.result.makespan, serial.result.makespan)
        self.assertEqual(sc.boundaries[2].address, lo)
        self.assertEqual(sc.boundaries[2].actions[0], jc.Action(jc.Op.WBINV, lo, 512))
        def order(result):
            return [(i, op) for i, op, _, _ in jg.emit(wave, result)]
        self.assertLess(order(selected).index((1, "PI_ISSUE")), order(selected).index((0, "USE")))
        self.assertLess(order(serial).index((0, "RELEASE")), order(serial).index((1, "PI_ISSUE")))
        self.assertEqual(se.boundaries[2].address, alt)
        self.assertFalse(audit["cache_rejections"])
        other = replace(footprints, consumers={"use0": (2,), "use1": ()})
        with self.assertRaisesRegex(jc.Conflict, "PI namespace"):
            jc.bind_wave(replace(wave, cache=other), selected, jg.emit(wave, selected))
        relocated = replace(footprints, consumers={**footprints.consumers, "use1": (
            jc.Touch("case.rdram.1@0", lo, 1, "load"),)})
        chosen, _, invalid = jg.plan(replace(wave, cache=relocated))
        self.assertEqual(chosen.result.makespan, serial.result.makespan)
        self.assertTrue(invalid["cache_rejections"])
        with self.assertRaises(ValueError):
            jg.emit_cache(wave, replace(selected, cache_plan=serial.cache_plan))

    def test_real_n1_assembly_owns_shared_half_lines(self):
        self.addCleanup(setattr, sys, "path", sys.path[:])
        sys.path.insert(0, str(REPO / "codesign/planner"))
        import model_n1
        import shape

        visit = shape.routes()[0][0]["visits"][0]
        wave = model_n1.layer(visit)(2)
        scope = jc.WaveCache((), {u: () for request in wave.requests for u in request.consumers})
        scoped = replace(wave, cache=scope)
        result, serial, audit = jg.plan(scoped, refine=False)
        plain, _, _ = jg.plan(wave, refine=False)
        self.assertEqual(jg.emit(scoped, result), jg.emit(wave, plain))
        self.assertLess(result.result.makespan, serial.result.makespan)
        self.assertFalse(audit["cache_rejections"])
        boundaries = jg.emit_cache(scoped, result).boundaries
        self.assertEqual(len(boundaries), 2 * len(wave.requests))
        first, first_join, second, second_join = boundaries[:4]
        self.assertEqual(first.grant, second.grant)
        self.assertEqual(first.address + first.size, second.address)
        self.assertEqual(second.address % 16, 8)
        self.assertEqual(first_join.actions[0].address + first_join.actions[0].size,
                         second_join.actions[0].address + 16)
        self.assertEqual(first.actions[0].size, first.size + 8)
        self.assertEqual(second.actions[0].address, second.address - 8)
        print(f"N1 {len(wave.requests)} fragments, {len(boundaries)} boundaries, "
              f"{result.result.makespan}/{serial.result.makespan} existing modeled ticks")
