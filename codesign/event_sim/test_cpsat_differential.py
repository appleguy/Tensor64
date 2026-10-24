"""SIM-TICK versus SIM-CPSAT seeded synthetic Hold/Sched differential tests.

No physical traces, external files, or private calibration are used.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import pytest

pytest.importorskip("ortools")
from .calibration import Calibration, Instruction
from .cpsat_schedule import extract_hold, solve_hold_fixed_point, CpsatError
from .resim import TokenSim


class TinyRouter:
    """Tiny version of the defer/forced-at-pass-end A2 protocol, for non-10-load shapes."""
    def __init__(self, anchors, base, loads, per_layer, chunk_ticks):
        self.anchors = dict(anchors)
        self.base, self.loads = base, loads
        self.per_layer, self.chunk_ticks = per_layer, chunk_ticks
        self.total = loads * per_layer
        self.done = {}
        self.pending = None

    def attach(self, sim):
        self.sim = sim

    def may_issue(self, sim, k):
        token, layer = divmod(k - self.base, self.loads)
        return token == 0 or self.done.get(token, 0) >= (layer + 1) * self.per_layer

    def before_instruction(self, sim, ins):
        self.last_ordinal = ins.ordinal
        if ins.ordinal in self.anchors:
            token = self.anchors[ins.ordinal] + 1
            if self.pending is not None:
                raise ValueError("router job overlapped")
            self.pending = token
            self.done[token] = 0
        return
        yield  # Tick extension callbacks are generator hooks.

    def _chunk(self, sim, source):
        token = self.pending
        if token is None:
            return
        yield from sim._work("synthetic_router_" + source, self.chunk_ticks)
        self.done[token] += 1
        if self.done[token] % self.per_layer == 0 and source == "fence_wait":
            sim._try_issue()
        if self.done[token] == self.total:
            self.pending = None

    def during_fence(self, sim, event):
        while self.pending is not None and not event.triggered:
            yield from self._chunk(sim, "fence_wait")

    def at_last_pass_end(self, sim, token):
        while self.pending is not None:
            yield from self._chunk(sim, "forced")
        sim._try_issue()

    def before_token_end(self, sim, token):
        return
        yield


class HookTracer:
    def attach(self, sim):
        self.last_ordinal = None

    def may_issue(self, sim, load):
        return True

    def before_instruction(self, sim, ins):
        self.last_ordinal = ins.ordinal
        return
        yield

    def during_fence(self, sim, event):
        return
        yield

    def at_last_pass_end(self, sim, token):
        return
        yield

    def before_token_end(self, sim, token):
        return
        yield


@dataclass
class Synthetic:
    calibration: Calibration
    router: dict
    groups: int
    loops: int
    routed: bool
    seed: int

    def tick(self, policy):
        cfg = self.router
        ext = (TinyRouter({v: i for i, v in enumerate(cfg["anchor_indices"])},
                          124 * (2 * self.groups), 2 * self.groups,
                          cfg["per_layer_chunks"], cfg["chunk_ticks"])
               if self.routed else HookTracer())
        sim = TokenSim(self.calibration, policy=policy, groups=self.groups,
                       loops=self.loops, extension=ext)
        service_ordinals = {}
        original = sim._service
        def tagged(reason, force=False):
            if sim.sd_pending:
                service_ordinals[sim.current_token] = (reason, ext.last_ordinal)
            yield from original(reason, force)
        sim._service = tagged
        pred = sim.run()
        sim.service_ordinals = service_ordinals
        return pred, sim


def synth(seed: int, *, routed=None, groups=None, loops=None) -> Synthetic:
    rng = random.Random(seed)
    groups = groups if groups is not None else rng.choice((1, 2))
    loops = loops if loops is not None else rng.choice((1, 2))
    routed = routed if routed is not None else bool(rng.randrange(2))
    loads, base = 2 * groups, 124 * 2 * groups
    sd = rng.randint(5, 140)
    isr = rng.randint(0, 26)
    fence = rng.randint(0, 7)
    pis = {i: rng.randint(15, 230) for i in range(loads)}
    rsp = {}
    prog = []
    anchors = []
    def add(kind, arg=0, delay=0, detail=""):
        prog.append(Instruction(kind, arg, delay, detail, len(prog)))

    for token in range(4):
        add("TOKEN_BEG", token, rng.randint(0, 8))
        anchors.append(len(prog))
        add("STAGE_BEG", 1, rng.randint(0, 80))
        cmd = token * 100 + 999
        rsp[cmd] = rng.randint(5, 140)
        add("RSP_SUBMIT", cmd, rng.randint(0, 30))
        add("RSP_WAIT_BEG", cmd)
        add("RSP_WAIT_END", cmd, rng.randint(0, 12))
        add("STAGE_END", 1, rng.randint(0, 40))
        add("SD_JOB_BEG")
        add("SD_JOB_END")
        for p in range(loads * loops):
            group, layer = p // (2 * loops), p % 2
            k = base + loads * token + 2 * group + layer
            add("STAGE_BEG", 3, rng.randint(0, 60))
            cmd = token * 100 + p
            rsp[cmd] = rng.randint(3, 100)
            add("RSP_SUBMIT", cmd, rng.randint(0, 15))
            add("RSP_WAIT_BEG", cmd)
            add("RSP_WAIT_END", cmd)
            add("STAGE_END", 3, rng.randint(0, 15))
            add("FENCE_BEG", k)
            add("FENCE_END", k)
            add("CACHE_BEG", 4, rng.randint(0, 9))
            add("CACHE_END", 4, rng.randint(0, 9))
            add("PASS_BEG", p, rng.randint(0, 7))
            add("PASS_END", p, rng.randint(0, 60))
        add("TOKEN_END", token, rng.randint(0, 130))

    cal = Calibration(case="synthetic_sd8_hold", program=prog,
        rsp_ticks=rsp, rsp_kind_stats={}, pi_ticks=pis, pi_stats={},
        sd_ticks=sd, sd_stats={}, isr_ticks=isr, isr_stats={},
        fence_overhead=fence, cpu_work_ticks=0, cpu_gap_ticks=0,
        cache_stats={}, stage_stats={}, observed_periods=[], input_paths=[])
    per_layer = rng.randint(1, 3) if routed else 0
    chunk = rng.randint(1, 55) if routed else 0
    count = loads * per_layer
    router = {"anchor_indices": anchors, "chunk_ticks": chunk,
              "chunk_remainder_ticks": 0, "chunk_count": count,
              "per_layer_chunks": per_layer}
    return Synthetic(cal, router, groups, loops, routed, seed)


def compare_sample(sample: Synthetic, policy="hold", *, limit=3.0):
    tick, sim = sample.tick(policy)
    dag = extract_hold(sample.calibration, sample.router,
                       hooks="hold" if policy == "hold" else "sched",
                       groups=sample.groups, loops=sample.loops)
    fixed = None
    if policy == "sched":
        fixed = {t: dag.tokens[t].hook_ordinals[ordinal]
                 for t, (_reason, ordinal) in sim.service_ordinals.items()}
    sol = solve_hold_fixed_point(dag, sd="hold" if policy == "hold" else "free",
                                 router="tick", warm=False, fix_sd=fixed, workers=1,
                                 time_limit_s=limit, max_iter=6)
    return sample, tick, sim, dag, sol


def compare(seed: int, policy="hold", *, limit=3.0):
    return compare_sample(synth(seed), policy, limit=limit)


def discrepancy(seed: int, policy="hold", *, limit=3.0):
    sample, tick, sim, dag, sol = compare(seed, policy, limit=limit)
    a, b = tick.token_starts, sol["token_starts"]
    return None if a == b and tick.steady_ticks == sol["period_ticks"] and sol["isr_converged"] else {
        "seed": seed, "policy": policy, "groups": sample.groups, "loops": sample.loops,
        "routed": sample.routed, "tick_starts": a, "cpsat_starts": b,
        "tick_period": tick.steady_ticks, "cpsat_period": sol["period_ticks"],
        "isr_converged": sol["isr_converged"],
        "sd_tick": sim.sd_service_records,
        "sd_cpsat": sol["sd"],
        "cpsat_pins": {"work": sol["isr_pins"].work, "wait": sol["isr_pins"].wait},
    }


# Each of the 200 seeds must match the independent Tick replay exactly.
# Formerly failing ISR fixed-point and Sched cases remain in the same matrix,
# and are explicit regressions rather than xfails.
@pytest.mark.parametrize("seed", range(200))
def test_seeded_hold(seed):
    diff = discrepancy(seed, "hold")
    assert diff is None, json.dumps(diff, indent=2)


@pytest.mark.parametrize("seed", range(200))
def test_seeded_sched_fixed_hooks(seed):
    diff = discrepancy(seed, "sched")
    assert diff is None, json.dumps(diff, indent=2)


@pytest.mark.parametrize("seed,policy,admission", [
    (11, "hold", "incremental"), (75, "hold", "incremental"),
    (124, "hold", "incremental"), (88, "sched", "hold-bootstrap"),
    (115, "sched", "hold-bootstrap"), (153, "sched", "hold-bootstrap"),
    (195, "sched", "hold-bootstrap"),
])
def test_recovered_pin_schedule_is_a_real_fixed_point(seed, policy, admission):
    sample, tick, _, _, sol = compare(seed, policy)
    assert sol["isr_converged"], seed
    assert sol["isr_admission"] == admission
    assert sol["token_starts"] == tick.token_starts


def test_isr_free_200_hold():
    # Control: the same 200 generated programs with ISR durations removed.
    # All independent structural dependencies should agree to the tick.
    for seed in range(200):
        sample = synth(seed)
        sample.calibration.isr_ticks = 0
        _, tick, _, _, sol = compare_sample(sample)
        assert sol["isr_converged"]
        assert tick.token_starts == sol["token_starts"], seed
        assert tick.steady_ticks == sol["period_ticks"], seed



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--policy", choices=("hold", "sched"), default="hold")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    disagreements = []
    for seed in range(args.start, args.start + args.count):
        try:
            diff = discrepancy(seed, args.policy)
            if diff is not None:
                disagreements.append(diff)
                print(f"DIFF seed={seed}", flush=True)
        except Exception as err:
            disagreements.append({"seed": seed, "error": str(err),
                                  "kind": type(err).__name__})
            print(f"ERROR seed={seed}: {type(err).__name__}: {err}", flush=True)
    report = {"count": args.count, "start": args.start, "policy": args.policy,
              "disagreements": disagreements}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"count": args.count, "disagreements": len(disagreements)}))
