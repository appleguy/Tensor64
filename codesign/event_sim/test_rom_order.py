"""Tick ROM call-order options M1-M8 (hook-order audit 20261023-232037-07ad).

Synthetic programs only: no capture files, no console. Each test runs the same
program twice: default (legacy order, every pre-2026-10-24 freeze) and with one
option on (ROM order from x5v6_main.c / x5v6_overlap.h), and asserts they differ
exactly as the ROM source says. Load ids: first_load=1240, 10 loads per token,
ring slot = id % 3.
"""
from types import SimpleNamespace

import pytest

from .calibration import Instruction
from .overlap_model import PipelineSpec
from .resim import ROM_ORDER_ITEMS, ResimError, TokenSim

DEFAULT_PI={k: 50 for k in range(10)}


def ins(kind, arg=0, delay=0, i=0):
    return Instruction(kind, arg, delay, "", i)


class Probe:
    """Extension that records model state at chosen points; changes nothing."""
    def __init__(self): self.snap = {}
    def attach(self, model): self.model = model
    def may_issue(self, model, k): return True
    def before_instruction(self, model, i):
        self.snap[i.kind] = (model.env.now, model.pi_active, model.sd_count, model.held)
        if False: yield
    def during_fence(self, model, event):
        if False: yield
    def at_last_pass_end(self, model, token):
        self.snap["ROUTER_FINISH"] = (model.env.now, model.pi_active, model.sd_count, model.held)
        if False: yield
    def before_token_end(self, model, token):
        if False: yield


def build(program, *, policy="none", rom_order=(), stage_check=False, overlap_specs=None,
          rsp_ticks=None, pi_ticks=None, probe=False):
    c = SimpleNamespace(
        case="p5_steady" if policy == "none" else "p5_sd8_hold_steady",
        program=[ins(x.kind, x.arg, x.delay, n) for n, x in enumerate(program)],
        rsp_ticks=rsp_ticks or {}, pi_ticks=pi_ticks or DEFAULT_PI,
        initial_pi_residual_ticks=0, isr_ticks=0, sd_ticks=3, fence_overhead=0)
    ext = Probe() if probe else None
    m = TokenSim(c, policy, stage_check=stage_check, extension=ext,
                 overlap_specs=overlap_specs, rom_order=rom_order)
    m.current_token = 0   # synthetic mid-token start: skip TOKEN_BEG's warm-up
    m.probe = ext
    return m


def issue_tick(m, k):
    return next(t for t, e in m.events if e == f"pi:issue:{k}")


def ring(m, *loads):
    m.occupants = {k % 3: k for k in loads}
    m.loaded = set(loads)


# ---- M1: previous pass retires (and a blocked load issues) before FENCE_BEG ------------------------------
def m1_program():
    # pass 4 = group 1 loop 0 layer 0: chain_pass_start() retires load 1241 first, fence on 1242 follows.
    return [ins("PASS_END", 3), ins("FENCE_BEG", 1242), ins("FENCE_END", 1242, delay=400),
            ins("CACHE_END", 4), ins("PASS_BEG", 4)]


def m1_sim(rom):
    m = build(m1_program(), rom_order=rom)
    ring(m, 1241, 1242, 1243)
    m.ready = {1242}; m.pi_next = 1244
    m.env.run()
    return m


def test_m1_default_issues_after_fence_and_map():
    assert issue_tick(m1_sim(()), 1244) >= 400


def test_m1_rom_order_issues_before_fence_end():
    assert issue_tick(m1_sim(("M1",)), 1244) == 0


# ---- M8: last ring layer retired before the final head, not after TOKEN_END ------------------------------
def m8_sim(rom, policy="none"):
    m = build([ins("PASS_END", 19), ins("STAGE_BEG", 3, delay=300), ins("TOKEN_END", 0)],
              policy=policy, rom_order=rom)
    ring(m, 1249, 1250, 1251)
    m.pi_next = 1252
    if policy != "none": m.sd_pending = False
    m.env.run()
    return m


def test_m8_default_issues_after_head():
    assert issue_tick(m8_sim(()), 1252) >= 300


def test_m8_rom_order_issues_at_pass_end_without_sd():
    assert issue_tick(m8_sim(("M8",)), 1252) == 0


def test_m8_sd_hold_still_blocks_issue_until_next_token():
    # ROM asserts sd_hold before chain_token_end(): the freed slot must NOT start a load under hold/sched.
    m = m8_sim(("M8",), policy="hold")
    assert not any(e == "pi:issue:1252" for _, e in m.events)


# ---- M6: sd_hold is asserted after router_finish(), not before it -----------------------------------------
def m6_snapshot(rom):
    m = build([ins("PASS_END", 19), ins("TOKEN_END", 0)], policy="hold", rom_order=rom, probe=True)
    m.env.run()
    return m


def test_m6_default_holds_before_router_finish():
    assert m6_snapshot(()).probe.snap["ROUTER_FINISH"][3] is True


def test_m6_rom_order_holds_after_router_finish():
    m = m6_snapshot(("M6",))
    assert m.probe.snap["ROUTER_FINISH"][3] is False
    assert m.held is True   # asserted before chain_token_end()


# ---- M7: forced SD service at the token end when still pending -------------------------------------------
def m7_sim(rom):
    m = build([ins("PASS_END", 19), ins("TOKEN_END", 0)], policy="hold", rom_order=rom)
    m.sd_pending = True; m.held = True
    m.env.run()
    return m


def test_m7_default_raises_when_sd_unserviced():
    with pytest.raises(ResimError, match="SD not serviced"):
        m7_sim(())


def test_m7_rom_order_services_pending_sd():
    m = m7_sim(("M7",))
    assert m.sd_count == 1 and not m.sd_pending and m.held is True


# ---- M2: no fence-loop SD service when the target is already finalized ------------------------------------
def m2_sim(rom, loaded):
    m = build([ins("FENCE_BEG", 1240), ins("FENCE_END", 1240), ins("CACHE_END", 4), ins("STAGE_END", 1)],
              policy="sched", rom_order=rom)
    m.sd_pending = True; m.held = True
    m.loaded = {1240} if loaded else set()
    if not loaded:
        m.pi_next = 9999   # PI idle, load 1240 never arrives: only the FENCE_BEG decision is under test
    return m


def test_m2_default_services_even_when_target_loaded():
    m = m2_sim((), True); m.env.run(); assert m.sd_count == 1


def test_m2_rom_order_skips_service_when_target_loaded():
    m = m2_sim(("M2",), True); m.env.run(); assert m.sd_count == 0


def test_m2_rom_order_still_services_when_fence_must_wait():
    m = m2_sim(("M2",), False)
    m.env.run(until=100)   # FENCE_END then blocks forever on the unloaded target; the SD ran first
    assert m.sd_count == 1


# ---- M3: only GEMV completions (kinds 0 and 3) offer the scheduled SD gap ---------------------------------
@pytest.mark.parametrize("arg,rom,expect", [
    (1 << 12, (), 1), (1 << 12, ("M3",), 0),     # key
    (2 << 12, (), 1), (2 << 12, ("M3",), 0),     # value
    (0 << 12, ("M3",), 1), (3 << 12, ("M3",), 1)])   # GEMV, Engram GEMV
def test_m3_rsp_kind_gap(arg, rom, expect):
    m = build([ins("RSP_SUBMIT", arg), ins("RSP_WAIT_END", arg), ins("STAGE_END", 8)],
              policy="sched", rom_order=rom, rsp_ticks={arg: 2})
    m.sd_pending = True; m.held = True
    m.env.run()
    assert m.sd_count == expect


# ---- M4: stage-begin SD checkpoint also runs on timed token 0 ---------------------------------------------
@pytest.mark.parametrize("rom,expect", [((), 0), (("M4",), 1)])
def test_m4_stage_gate_token_zero(rom, expect):
    m = build([ins("STAGE_BEG", 3), ins("STAGE_END", 3)], policy="sched", rom_order=rom, stage_check=True)
    m.sd_pending = True; m.held = True; m.current_token = 0
    m.env.run()
    assert m.sd_count == expect


# ---- M5: overlap FFN ends with the scheduled-SD gap hook ----------------------------------------------------
@pytest.mark.parametrize("rom,expect", [((), 0), (("M5",), 1)])
def test_m5_overlap_ffn_tail_service(rom, expect):
    ids = list(range(1_000_000, 1_000_014))
    spec = PipelineSpec("ffn", ids, 0, 0, [0] * 7, 0, [2] * 14, 0, [])
    m = build([ins("OVL_FFN", 10_000), ins("STAGE_END", 12)], policy="sched", rom_order=rom,
              overlap_specs={10_000: spec}, rsp_ticks={k: 2 for k in ids})
    m.sd_pending = True; m.held = True
    m.env.run()
    assert m.sd_count == expect


# ---- options plumbing ------------------------------------------------------------------------------------------
def test_unknown_item_rejected_and_all_accepted():
    c = SimpleNamespace(case="p5_steady", program=[], rsp_ticks={}, pi_ticks={}, initial_pi_residual_ticks=0,
                        isr_ticks=0, sd_ticks=0, fence_overhead=0)
    with pytest.raises(ResimError):
        TokenSim(c, "none", rom_order=("M9",))
    assert TokenSim(c, "none", rom_order="all").rom_order == frozenset(ROM_ORDER_ITEMS)
    assert TokenSim(c, "none").rom_order == frozenset()
