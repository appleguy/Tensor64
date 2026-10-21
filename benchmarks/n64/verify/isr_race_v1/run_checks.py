#!/usr/bin/env python3
"""Run every property of the ISR-race model check and assert the expected verdicts. ANALYTIC (model check), never MEASURED.
Prints per-property verdict, bound and wall time; saves the property-1 counterexamples; runs the mutation self-test
(deliberately broken variants of the production headers must each be killed by their named property)."""
import os, subprocess, sys, time, re, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "build")
SUBST = [("volatile uint32_t", "sh_u32"), ("volatile int32_t", "sh_s32")]
CHAINS = {
    "w7": dict(bin=os.path.join(OUT, "mc_w7"), hdr="w7_chain.h", ring="w7_ring_sched.h",
               src=os.path.join(HERE, "../../w7_overlap_v1"), flags=[]),
    "x5v4": dict(bin=os.path.join(OUT, "mc_x5v4"), hdr="x5v4_chain.h", ring="x5v4_ring_sched.h",
                 src=os.path.join(HERE, "../../heldout_x5_v4"), flags=["-DX5V4"]),
}
NAMES = {1: "old predicate false-stalls (mutant, MUST be found)", 2: "production predicate: no false stall",
         3: "stopped=1: production predicate reports the stall", 4: "<=1 DMA in flight, no start while busy",
         5: "buffer safety (slots, finalized-before-read)", 6: "liveness under the bound",
         7: "no PI DMA during an SD read / no SD start while PI busy",
         8: "reach: run completes", 9: "reach: ISR issues a load", 10: "reach: poll issues a load", 11: "reach: SD job runs"}
# (prop, loads list, expected verdict); chain-specific props handled below
MAIN = [(1, [1, 2, 6], "COUNTEREXAMPLE"), (2, [1, 2, 6], "VERIFIED"), (3, [1, 2, 6], "VERIFIED"),
        (4, [6, 12, 18], "VERIFIED"), (5, [6, 12, 18], "VERIFIED"), (6, [6, 12, 18], "VERIFIED"),
        (7, [6, 12, 18], "VERIFIED"),
        (8, [6, 12], "REACHABLE"), (9, [6, 12], "REACHABLE"), (10, [6, 12], "REACHABLE"), (11, [6, 12], "REACHABLE")]
WIDE = ["--spins", "2", "--inj", "4", "--drain", "4"]
MUTANTS = [  # name, chain, file, old, new, killing prop
    ("slot_free_always", "w7", "ring", "return load < RING_SLOTS || r->finished[ring_slot(load)] >= (int64_t)load - (int64_t)RING_SLOTS;", "return true;", 5),
    ("slot_free_off_by_one", "w7", "ring", ">= (int64_t)load - (int64_t)RING_SLOTS;", ">= (int64_t)load - (int64_t)RING_SLOTS - 1;", 5),
    ("poll_skips_busy_check", "w7", "chain", "if (c->pending && !h->dma_busy(h->hw)) { w7_chain_complete", "if (c->pending) { w7_chain_complete", 5),
    ("may_issue_ignores_pending", "w7", "chain", "c->total_loads, c->pending);", "c->total_loads, 0);", 4),
    ("poll_never_issues", "w7", "chain", "if (w7_chain_may_issue(c) && w7_chain_issue(c, h)) c->poll_issued++;", "", 6),
    ("stalled_reads_finalized_first", "w7", "chain", "return !c->pending && !w7_chain_may_issue(c) && c->finalized <= k;", "return c->finalized <= k && !c->pending && !w7_chain_may_issue(c);", 2),
    ("may_issue_ignores_stopped", "w7", "chain", "return !c->stopped && ring_may_issue", "return ring_may_issue", 3),
    ("sd_hold_ignored", "x5v4", "chain", "return !c->stopped && !c->sd_hold && ring_may_issue", "return !c->stopped && ring_may_issue", 7),
    ("stalled_counts_sd_hold_as_stall", "x5v4", "chain", "return !c->pending && !c->sd_hold && !w7_chain_may_issue(c) && c->finalized <= k;", "return !c->pending && !w7_chain_may_issue(c) && c->finalized <= k;", 6),
]


def run(binary, prop, loads, extra=()):
    t = time.time()
    p = subprocess.run([binary, "--prop", str(prop), "--loads", str(loads), *extra], capture_output=True, text=True)
    m = re.search(r"RESULT chain=(\S+) prop=(\d+) loads=(\d+) verdict=(\S+) states=(\d+)", p.stdout)
    if not m:
        sys.exit("checker failed: " + p.stdout + p.stderr)
    return m.group(4), int(m.group(5)), time.time() - t, p.stdout


def build_mutant(name, chain, which, old, new):
    c = CHAINS[chain]
    d = os.path.join(OUT, "mut", name)
    os.makedirs(d, exist_ok=True)
    for key in ("hdr", "ring"):
        txt = open(os.path.join(c["src"], c[key])).read()
        for a, b in SUBST:
            txt = txt.replace(a, b)
        if key == {"chain": "hdr", "ring": "ring"}[which]:
            if old not in txt:
                sys.exit("mutant %s: pattern not found in %s" % (name, c[key]))
            txt = txt.replace(old, new)
        open(os.path.join(d, c[key]), "w").write(txt)
    exe = os.path.join(d, "mc")
    cmd = ["clang++", "-std=c++17", "-O2", "-w", "-I", d, "-I", HERE, *c["flags"], '-DCHAIN_HDR="%s"' % c["hdr"],
           os.path.join(HERE, "isr_race_mc.cpp"), "-o", exe]
    subprocess.run(cmd, check=True)
    return exe


def main():
    t0 = time.time()
    fails = []
    print("tool: isr_race_mc (explicit-state, BFS over memory+pc; production headers + mechanical type substitution), clang++ build")
    print("bound: loads per row; passes = 12 per token (3 groups x 2 loops x 2 layers); wait-loop spins=1, drain rounds=3, env steps"
          " injected per shared access <=3 (rows marked WIDE: spins=2, drain=4, inject<=4)")
    print("%-5s %-4s %-52s %-6s %-15s %-9s %s" % ("chain", "prop", "property", "loads", "verdict", "states", "secs"))
    for chain, c in CHAINS.items():
        for prop, loads_list, want in MAIN:
            if prop == 7 and chain != "x5v4": continue
            if prop == 11 and chain != "x5v4": continue
            for n in loads_list:
                for tag, extra in (("", []), ("WIDE", WIDE)):
                    if tag and not (n == 6 and prop in (2, 3, 4, 5, 6, 7)): continue
                    v, states, secs, out = run(c["bin"], prop, n, extra)
                    ok = v == want
                    print("%-5s %-4d %-52s %-6s %-15s %-9d %.2f %s%s" % (chain, prop, NAMES[prop][:52], str(n) + tag[:1], v, states, secs, "" if ok else "  <-- EXPECTED " + want, ""))
                    if not ok: fails.append((chain, prop, n, v))
                    if prop == 1 and not tag and n in (1, 6):
                        fn = os.path.join(HERE, "counterexample_p1_%s_old_predicate_n%d.txt" % (chain, n))
                        open(fn, "w").write("ANALYTIC (model check) counterexample for the v2 stall predicate (finalized read first), chain=%s, loads=%d\n"
                                            "Reproduce: make && build/mc_%s --prop 1 --loads %d\n\n%s" % (chain, n, chain, n, out))
    print("\nmutation self-test (a broken copy of the production header must be caught by its property):")
    for name, chain, which, old, new, prop in MUTANTS:
        exe = build_mutant(name, chain, which, old, new)
        v, states, secs, out = run(exe, prop, 12 if prop in (4, 5, 6, 7) else 6)
        ok = v == "COUNTEREXAMPLE"
        viol = re.search(r"violation: (.*)", out)
        print("  %-34s P%d  %-15s %s%s" % (name, prop, v, viol.group(1)[:70] if viol else "", "" if ok else "   <-- MUTANT SURVIVED"))
        if not ok: fails.append(("mutant", name, prop, v))
    print("\nwall time %.1fs" % (time.time() - t0))
    if fails:
        print("FAILED:", fails)
        sys.exit(1)
    print("ALL EXPECTED VERDICTS HOLD (ANALYTIC model check; see README for what it does not prove)")


main()
