"""Costs and the compute program. Both come from tensor64-speed's forecaster, imported and never copied or edited:
replay.program() gives the decoder's order of work, costs() the console's own durations for one serialised token."""
import os, sys, hashlib
from functools import lru_cache
SPEED = os.environ.get("T64_SPEED", "/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/specialists/speed/planner-compare-20261223")
sys.dont_write_bytecode = True; sys.path.insert(0, SPEED)
import replay as speed                                              # noqa: E402
from costs import costs, fit                                        # noqa: E402
from trace import load                                              # noqa: E402
SLOT = 41312                                                        # n1_rsp.h: one expert and 32 bytes of guard
CLIPPED = 65535 * 8                                                 # evt.py keeps size/8 in 16 bits; replay.py restores the head's 660,480 bytes since 430af02b806d
DENSE0 = 990                                                        # number of the traced token's first dense matrix in the trace

def fingerprint(): return {f: hashlib.sha256(open(f"{SPEED}/{f}", "rb").read()).hexdigest() for f in ("replay.py", "costs.py", "trace.py", "emu/evt.log", "console/serial.log", "emu/serial.log")}

@lru_cache(None)
def calibration():
    con = costs(f"{SPEED}/console/serial.log"); emu = costs(f"{SPEED}/emu/serial.log"); mbs, per = fit(con["bursts"])
    return dict(dur=con["k"], blk=con["blk"], mbs=mbs, per=per, gap=con["gap"], cpu=sum(con["cpu"]) / sum(emu["cpu"]), cpu_ms=sum(con["cpu"]))

@lru_cache(None)
def program():
    ops, needs, ticks, setup = speed.program(load(f"{SPEED}/emu/evt.log"))
    assert not any(o[0] == "put" and o[2] == CLIPPED for o in ops), "replay.py older than 430af02b806d: the head's load is cut short"
    return ops, needs, ticks, setup

def machine(cls=speed.Machine, tokens=1, **over):
    c = dict(calibration(), **over)
    return cls({k: v * tokens for k, v in c["dur"].items()}, {k: v * tokens for k, v in c["blk"].items()}, c["mbs"], c["per"], c["cpu"], c["gap"])

def as_built():
    ops, needs, ticks, setup = program(); return speed.replay(ops, needs, ticks, setup, machine())

def cart_ms(n, c=None): c = c or calibration(); return n / (c["mbs"] * 1000) + (c["per"] + c["gap"]) / 1000

@lru_cache(None)
def skeleton():
    """The compute order with the loader's bookkeeping taken out: ops where ('dense', i) asks for the token's i-th dense matrix, ('adapter',) for the
    visit's adapter, ('pairs',) starts the chain of a visit. ('free', j) means that the token's first j dense matrices are finished. CPU time spent on the
    old queue calls stays in the work, so the plan pays for its bookkeeping."""
    ops, needs, ticks, setup = program(); out = []; dense = 0; visit = -1; seen = None; acc = 0.0
    def flush():
        nonlocal acc
        if acc: out.append(("work", acc)); acc = 0.0
    for o in ops:
        if o[0] == "work": acc += o[1]; continue
        if o[0] in ("put", "cut", "reset", "initfreed", "inittick", "pause", "resume"): continue
        flush()
        if o[0] == "free": out.append(("free", max(0, o[1] - DENSE0))); continue
        if o[0] == "pairfirst": visit += 1; seen = None; out.append(("pairs", visit)); continue
        if o[0] == "need":
            if 4 <= visit < 14: out.append(("adapter", visit + 1))
            else: out.append(("dense", dense)); dense += 1
            continue
        out.append(o)
    flush(); assert dense == 18 and visit == 14
    return out, setup

class Cart(speed.Machine):
    """speed's machine with each load cut into its real PI transfers (split: item number -> lengths) and a log of everything that happens."""
    def __init__(s, *a):
        super().__init__(*a); s.split = {}; s.part = {}; s.bus = []; s.rsp = []; s.waits = []; s.marks = []; s._freed = 0; s.extra = None; s.asks = {}
    def start(s, at):
        if s.cur is not None or s.hold or not s.q: return
        it = s.q[0]
        if it[2] > s.freed or it[3] > s.tick: return
        cut = s.split.get(it[0]); k = 0 if not cut or it[1] == sum(cut) else s.part.get(it[0], 0); n = min(it[1], cut[k] if cut else speed.CHUNK); s.part[it[0]] = k + 1
        if s.bus: at = max(at, s.bus[-1][1] + s.gap / 1000)     # the interrupt handler owns the bus for the gap, also when the next load waits for memory
        s.cur = (at + n / (s.mbs * 1000) + s.per / 1000, n); s.bus.append((at, s.cur[0], it[0], n))
    def launch(s, kind): super().launch(kind); s.rsp.append((s.rsp_from, s.rsp_end, kind))
    def until(s, t, why):
        if t > s.now: s.waits.append((s.now, t, why))
        super().until(t, why)
    def wait_item(s, n, why): super().wait_item(n, why); s.asks.setdefault(n - 1, []).append(s.now)      # when the program got what it asked for
    def kick(s):
        if s.freed != s._freed: s._freed = s.freed; s.marks.append((s.now, s.freed))
        super().kick()
