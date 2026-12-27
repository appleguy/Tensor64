"""Rich N64 Perfetto trace: MEAS-PHYS (console capture), SIM-TICK (Tick replay) and SIM-CPSAT (static schedule).

One process per source; inside each, one track per unit (VR4300 CPU, RSP kernels, RSP IMEM overlay, PI DMA, SP DMA,
RDRAM/RI, SC64 SDRAM/SD, USB) plus a Token/Pass track and counter tracks. Unit tracks nest token > pass > layer > kernel/DMA.
Flows run DMA issue -> DMA -> completion -> consumer kernel. Native Perfetto protobuf (.pftrace); Chrome JSON for small
traces (output name ending .json).

    python -m codesign.event_sim.perfetto_n64 --capture DIR [--tick [FILE]] [--schedule [FILE]] --out FILE.pftrace

Derived (not measured) fields are labelled in args: PI bytes are the 13,786,880 B/token logical total prorated by DMA
duration; the DMA issue time of SIM loads assumes the 3-deep ring (load i issues when load i-3 completes); layer = pass // 2
(X5 contract: 10 layers, 2 loops per group); IMEM overlay id = stage. Hook: --fpga-profiler FILE.json (SC64 profiler summary
records, b-7bk.16) adds records to the SC64 SDRAM/SD and USB tracks of MEAS-PHYS.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TICK_E2E = HERE.parent / "tick_e2e"
CANON = Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
TICKS_HZ = 46_875_000
T127_DIR = Path("/Volumes/NVM/Tensor64-Private/results/b-7bk812-pi-rsp-overlap")
T127_LOG = T127_DIR / "raw-5-u" / "guest_usb.log"
CMP = "SIM-vs-MEAS"  # comparison process
PI_BYTES_PER_TOKEN = 13_786_880  # historical_replay.modeled_logical_pi_bytes
DMEM_RESERVED, DMEM_WINDOW = 2048, 2048  # tick-baseline/placement.json: capacity 4096, reserved 2048
RING = 3
KV_WINDOW = {135.5: "w0", 191.5: None, 247.5: "w7"}  # softmax kv -> probe window; kv191 has no probe window
KV_OF_WINDOW = {w: k for k, w in KV_WINDOW.items() if w}
JSON_LIMIT = 50_000  # events; --format auto picks JSON below this only if the name ends .json

UNITS = ["Token/Pass", "VR4300 CPU", "RSP", "RSP IMEM overlay", "PI DMA", "SP DMA", "RDRAM/RI", "SC64 SDRAM/SD", "USB"]
UNIT_OF = {"cpu": "VR4300 CPU", "rsp": "RSP", "pi": "PI DMA", "sp_dma": "SP DMA", "sd_usb": "SC64 SDRAM/SD"}


@dataclass
class Slice:
    proc: str
    track: str
    name: str
    ts: int  # ns
    dur: int
    depth: int = 0
    args: dict = field(default_factory=dict)
    flows: tuple = ()  # (flow_id, terminating)


@dataclass
class Counter:
    proc: str
    track: str
    ts: int
    value: float


class Model:
    def __init__(self):
        self.procs: list[str] = []
        self.slices: list[Slice] = []
        self.counters: list[Counter] = []
        self.meta: dict = {}
        self._flow = 0

    def proc(self, name):
        if name not in self.procs:
            self.procs.append(name)

    def add(self, proc, track, name, ts, dur, depth=0, **args):
        s = Slice(proc, track, name, int(ts), max(0, int(dur)), depth, {k: v for k, v in args.items() if v is not None})
        self.slices.append(s)
        return s

    def count(self, proc, track, ts, value):
        self.counters.append(Counter(proc, track, int(ts), float(value)))

    def flow(self, *chain):
        """Bind slices in order with one flow id; the last one terminates it."""
        chain = [c for c in chain if c is not None]
        if len(chain) < 2:
            return
        self._flow += 1
        for i, s in enumerate(chain):
            s.flows += ((self._flow, i == len(chain) - 1),)


# ---------------------------------------------------------------- helpers

def ns(ticks):
    return round(ticks * 1e9 / TICKS_HZ)


def lane_split(items):
    """items: (start, end, payload) sorted by start. Returns [(lane, item)] with non-overlapping slices per lane."""
    ends: list[int] = []
    out = []
    for it in sorted(items, key=lambda x: (x[0], -x[1])):
        for lane, e in enumerate(ends):
            if it[0] >= e:
                ends[lane] = it[1]
                break
        else:
            lane = len(ends)
            ends.append(it[1])
        out.append((lane, it))
    return out


_NAME = re.compile(r"^(?:t\d+\.)?p(\d+)\.(.+)$")
_LOAD = re.compile(r"^(?:t\d+\.)?load(\d+)\.(shared|expert)$")


def parse_name(name):
    """-> (pass|None, stage|None, load|None, kind|None)."""
    m = _LOAD.match(name)
    if m:
        return None, None, int(m.group(1)), m.group(2)
    m = _NAME.match(name)
    if m:
        rest = m.group(2)
        return int(m.group(1)), rest.split(".")[0] if "." in rest else re.sub(r"\d+$", "", rest), None, None
    return None, None, None, None


def place(model, proc, track, evs, base_args=None):
    """Emit one unit's kernels nested token > pass > layer-stage > kernel. evs: (start, end, name, pass, stage, args)."""
    base_args = base_args or {}
    lanes = lane_split([(s, e, (n, p, st, a)) for s, e, n, p, st, a in evs])
    top = sorted((s, e, pl) for lane, (s, e, pl) in lanes if lane == 0)
    leaves = []
    if top:
        model.add(proc, track, "token", top[0][0], max(top[-1][1], top[-1][0]) - top[0][0], 0, **base_args)
    runs, cur = [], None
    for s, e, (n, p, st, a) in top:
        key = (p, st) if p is not None else None
        if cur and cur[0] == key and key is not None:
            cur[2], cur[3] = min(cur[2], s), max(cur[3], e)
            cur[4].append((s, e, n, a))
        else:
            cur = [key, p, s, e, [(s, e, n, a)]]
            runs.append(cur)
    pass_open = None
    for key, p, s, e, items in runs:
        if p is None:
            depth_k = 1
        else:
            if pass_open is None or pass_open[0] != p:
                pe = max(r[3] for r in runs if r[1] == p)
                if pass_open is not None:  # clip a pass that spills into the next
                    pass_open[1] = pass_open[1]
                ps = min(r[2] for r in runs if r[1] == p)
                pass_open = [p, pe, model.add(proc, track, f"pass {p}", ps, pe - ps, 1, layer=p // 2, **{"pass": p})]
            model.add(proc, track, f"L{p // 2} {key[1]}", s, e - s, 2, layer=p // 2, stage=key[1], **{"pass": p})
            depth_k = 3
        for ks, ke, n, a in items:
            leaves.append(model.add(proc, track, n, ks, ke - ks, depth_k, **a))
    for lane, (s, e, (n, p, st, a)) in lanes:
        if lane:
            leaves.append(model.add(proc, f"{track} #{lane + 1}", n, s, e - s, 0, **a))
    return leaves


# ---------------------------------------------------------------- Tick / CPSAT sources

def sim_events_tick(path):
    """Tick Chrome JSON (replay timeline.perfetto.json) -> [(unit, start_ns, end_ns, name)]."""
    doc = json.loads(Path(path).read_text())
    evs = doc["traceEvents"] if isinstance(doc, dict) else doc
    return [(e["tid"], round(e["ts"] * 1000), round((e["ts"] + e.get("dur", 0)) * 1000), e["name"])
            for e in evs if e.get("ph") == "X" and e["tid"] != "markers"] + \
           [("markers", round(e["ts"] * 1000), round(e["ts"] * 1000), e["name"]) for e in evs
            if e.get("ph") == "X" and e["tid"] == "markers"]


def sim_events_kv(kv, spans=None):
    """Token-0 replay at one softmax kv (replay_phases) -> [(unit, start_ns, end_ns, name)], same shape as sim_events_tick."""
    if spans is None:
        import sys
        sys.path.insert(0, str(HERE.parent.parent))
        from codesign.tick_e2e.compare_pi_timeline import replay_phases
        spans = replay_phases(True, kv)[1]["spans"]
    out = []
    for sp in spans.values() if hasattr(spans, "values") else spans:
        if not sp.event_id.startswith("t0."):
            continue
        name = sp.event_id[3:]
        s, e = round(sp.start * 1e9 / TICKS_HZ), round(sp.end * 1e9 / TICKS_HZ)
        for r in sp.resources or ("markers",):
            out.append((r, s, s if r == "markers" else e, name))
    return out


def sim_events_schedule(path):
    doc = json.loads(Path(path).read_text())
    out = []
    for s in doc["spans"]:
        for r in s["resources"] or ["_sync"]:
            out.append((r, ns(s["start"]), ns(s["end"]), s["id"]))
    return out, doc.get("makespan_ms")


def build_sim(model, proc, events, makespan_ms=None):
    model.proc(proc)
    by_unit = defaultdict(list)
    for unit, s, e, name in events:
        by_unit[unit].append((s, e, name))
    end_all = max((e for _, _, e, _ in events), default=0)
    pi_total = sum(e - s for s, e, n in by_unit["pi"] if parse_name(n)[2] is not None) or 1
    pi = sorted((s, e, n) for s, e, n in by_unit["pi"])
    # DMA issue assumes a RING-deep prefetch: issue when the RING-th previous load completes.
    loads = {}
    for s, e, n in pi:
        _, _, ld, kind = parse_name(n)
        if ld is not None:
            loads.setdefault(ld, []).append((s, e, n, kind))
    order = sorted(loads)
    issue = {ld: (max(e for _, e, _, _ in loads[order[i - RING]]) if i >= RING else 0) for i, ld in enumerate(order)}
    pass_first_rsp = {}
    for s, e, n in sorted(by_unit["rsp"]):
        p = parse_name(n)[0]
        if p is not None and p not in pass_first_rsp:
            pass_first_rsp[p] = n
    # units
    leaves: dict[str, list[Slice]] = {}
    for unit in ("cpu", "rsp", "sp_dma"):
        evs = []
        for s, e, n in by_unit[unit]:
            p, st, _, _ = parse_name(n)
            if unit == "rsp" and e <= s:
                continue
            evs.append((s, e, n, p, st, {"src": proc, "overlay": st if unit == "rsp" else None, "unit": unit,
                                         "layer": p // 2 if p is not None else None, "pass": p, "kernel": n}))
        if evs:
            leaves[unit] = place(model, proc, UNIT_OF[unit], [x for x in evs if x[1] > x[0]])
        for s, e, n, p, st, a in evs:
            if e <= s:
                model.add(proc, UNIT_OF[unit], n, s, 0, 0, **a)
    # token / pass hierarchy across units
    pass_span = {}
    for unit in ("cpu", "rsp", "sp_dma", "pi"):
        for s, e, n in by_unit[unit]:
            p = parse_name(n)[0]
            if p is not None:
                a = pass_span.setdefault(p, [s, e])
                a[0], a[1] = min(a[0], s), max(a[1], e)
    model.add(proc, "Token/Pass", "token", 0, end_all, 0, makespan_ms=makespan_ms or end_all / 1e6)
    for lane, (s, e, p) in lane_split([(a[0], a[1], p) for p, a in sorted(pass_span.items())]):
        model.add(proc, "Token/Pass" if lane == 0 else f"Token/Pass #{lane + 1}", f"pass {p}", s, e - s, 1,
                  layer=p // 2, **{"pass": p})
    # RSP IMEM overlay: one slice per run of RSP kernels using the same overlay (stage)
    runs = []
    for s, e, n in sorted(by_unit["rsp"]):
        st = parse_name(n)[1] or "other"
        if runs and runs[-1][0] == st:
            runs[-1][2] = max(runs[-1][2], e)
        else:
            runs.append([st, s, e])
    ids = {}
    for st, s, e in runs:
        model.add(proc, "RSP IMEM overlay", f"imem:{st}", s, e - s, 0, overlay_id=ids.setdefault(st, len(ids)), overlay=st)
    # DMEM occupancy counter: reserved + working window while an RSP kernel runs
    dmem_counter(model, proc, [(s, e) for s, e, n in by_unit["rsp"] if e > s], end_all)
    # PI DMA / RDRAM / SDRAM / flows / counters
    dma_slices = {}
    for ld in order:
        for s, e, n, kind in loads[ld]:
            b = round(PI_BYTES_PER_TOKEN * (e - s) / pi_total)
            a = dict(load=ld, kind=kind, bytes=b, bytes_basis="duration-prorated 13786880 B/token", src=proc)
            d = model.add(proc, "PI DMA", n, s, e - s, 0, **a)
            model.add(proc, "RDRAM/RI", f"RDRAM write load{ld:02d}.{kind}", s, e - s, 0, dir="PI->RDRAM", bytes=b)
            model.add(proc, "SC64 SDRAM/SD", f"cart read load{ld:02d}.{kind}", s, e - s, 0, dir="cart->PI", bytes=b)
            dma_slices[(ld, kind)] = (d, s, e, b)
    for ld in order:
        for s, e, n, kind in loads[ld]:
            d, s, e, b = dma_slices[(ld, kind)]
            i0 = model.add(proc, "VR4300 CPU", f"pi_issue load{ld:02d}.{kind}", issue[ld] if kind == "shared" else s, 0, 0,
                           bytes=b, load=ld)
            c0 = model.add(proc, "VR4300 CPU", f"pi_complete load{ld:02d}.{kind}", e, 0, 0, load=ld)
            cons = next((x for x in leaves.get("rsp", []) if x.name == pass_first_rsp.get(ld)), None)
            model.flow(i0, d, c0, cons)
    depth_events = sorted([(issue[ld], +1) for ld in order] + [(min(s for s, _, _, _ in loads[ld]), -1) for ld in order])
    q = 0
    model.count(proc, "PI queue depth", 0, 0)
    for t, d in depth_events:
        q += d
        model.count(proc, "PI queue depth", t, q)
    inflight = sorted([(s, b) for (_, _), (_, s, e, b) in dma_slices.items()] +
                      [(e, -b) for (_, _), (_, s, e, b) in dma_slices.items()])
    cur = 0
    model.count(proc, "PI bytes in flight", 0, 0)
    for t, db in inflight:
        cur += db
        model.count(proc, "PI bytes in flight", t, cur)
    for s, e, n in by_unit["sd_usb"] + [x for x in by_unit["pi"] if x[2] == "token.sd_usb"]:
        model.add(proc, "USB", n, s, e - s, 0, src=proc)
    model.count(proc, "ms/token", 0, 0)
    model.count(proc, "ms/token", end_all, (makespan_ms or end_all / 1e6))
    return {"pass_span": pass_span,
            "rsp": [(s, e) for s, e, n in by_unit["rsp"] if e > s],
            "pi": [(s, e) for s, e, n in by_unit["pi"] if e > s]}


def dmem_counter(model, proc, intervals, end_all):
    """DMEM occupancy: reserved bytes plus the working window while an RSP kernel runs (upper bound, derived)."""
    merged = []
    for st, en in sorted(intervals):
        if merged and st <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], en)
        else:
            merged.append([st, en])
    model.count(proc, "DMEM occupancy (bytes)", 0, DMEM_RESERVED)
    for st, en in merged:
        model.count(proc, "DMEM occupancy (bytes)", st, DMEM_RESERVED + DMEM_WINDOW)
        model.count(proc, "DMEM occupancy (bytes)", en, DMEM_RESERVED)


# ---------------------------------------------------------------- MEAS-PHYS

def add_fpga_events(model, proc, records):
    """Read the common profiler format. Keep local windows off CPU time."""
    for r in records:
        args = r.get("args", {})
        owner = proc
        if args.get("clock") == "local":
            owner = f"SC64 local · {args['case']}"
            model.proc(owner)
        track = {"usb": "USB", "pi": "SC64 PI pins"}.get(r.get("unit"), "SC64 SDRAM/SD")
        model.add(owner, track, r.get("name", r.get("unit", "fpga")), r["ts_ns"],
                  r.get("dur_ns", 0), 0, src="fpga-profiler", **args)


def build_meas(model, capture_dir, pass_probe=None, events_json=None, window="w0", fpga=None, t127=None):
    proc = "MEAS-PHYS"
    model.proc(proc)
    cap = Path(capture_dir)
    res = json.loads((cap / "result.json").read_text())
    pass_probe = Path(pass_probe or TICK_E2E / "PASS_PROBE_SUMMARY.json")
    probe = json.loads(pass_probe.read_text())
    inst = json.loads(Path(events_json or TICK_E2E / "g3_tick_bound_real_capture.json").read_text())["instrumented"]
    hz = int(inst["ticks_per_second"])
    rows = inst["timestamped_events"]
    t0 = int(rows[0]["tick"])
    rel = lambda r: round(((int(r["tick"]) - t0) % (1 << 32)) * 1e9 / hz)
    open_ev = {}
    wins = []
    for r in rows:
        code, ident = int(r["event"]), int(r["id"])
        if code in (1, 9, 10, 65, 66, 120):
            open_ev[(code, ident, r["detail"] if code == 120 else "")] = (rel(r), r)
        elif code in (2, 11, 67, 68, 121):
            beg = {2: 1, 11: 10, 67: 65, 68: 66, 121: 120}[code]
            key = (beg, ident, r["detail"] if code == 121 else "")
            b = open_ev.pop(key, None)
            if b:
                wins.append((beg, ident, b[0], rel(r), b[1]["detail"]))
    if t127:  # RSP/PI/CPU lanes come from the G3 token-127 stamps instead of the instrumented capture
        wins = [w for w in wins if w[0] not in (1, 10, 65, 66, 120)]
    end_all = max((w[3] for w in wins), default=0)
    ms_tok = float(inst["ms_per_token"])
    pi = sorted(w for w in wins if w[0] in (65, 66))
    pi_total = sum(w[3] - w[2] for w in pi) or 1
    leaves = {}
    ev_rsp = [(s, e, f"gemv cmd {i}.{d}", None, "gemv", {"src": proc, "id": i, "detail": d, "overlay": "gemv"})
              for b, i, s, e, d in wins if b == 120]
    if ev_rsp:
        leaves["rsp"] = place(model, proc, "RSP", ev_rsp)
        model.add(proc, "RSP IMEM overlay", "imem:gemv", min(x[0] for x in ev_rsp), max(x[1] for x in ev_rsp) - min(x[0] for x in ev_rsp),
                  0, overlay_id=0, overlay="gemv")
    ev_cpu = [(s, e, f"rspq_wait {i}", None, "rspq", {"src": proc, "id": i}) for b, i, s, e, d in wins if b == 10 and e > s]
    if ev_cpu:
        place(model, proc, "VR4300 CPU", ev_cpu)
    dmas = []
    for b, i, s, e, d in pi:
        kind = "shared" if b == 65 else "expert"
        by = round(PI_BYTES_PER_TOKEN * (e - s) / pi_total)
        sl = model.add(proc, "PI DMA", f"pi_{kind} {i}", s, e - s, 0, id=i, kind=kind, bytes=by, src=proc,
                       bytes_basis="duration-prorated 13786880 B/token")
        model.add(proc, "RDRAM/RI", f"RDRAM write {i}", s, e - s, 0, dir="PI->RDRAM", bytes=by)
        model.add(proc, "SC64 SDRAM/SD", f"cart read {i}", s, e - s, 0, dir="cart->PI", bytes=by)
        dmas.append((sl, s, e, by, i))
    for sl, s, e, by, i in dmas:  # CPU issue/complete observations (events 65/66 and 67/68 are CPU-observed ticks)
        a = model.add(proc, "VR4300 CPU", f"pi_issue {i}", s, 0, 0, bytes=by, id=i)
        c = model.add(proc, "VR4300 CPU", f"pi_complete {i}", e, 0, 0, id=i)
        cons = next((x for x in leaves.get("rsp", []) if x.ts >= e and x.depth >= 3), None)
        model.flow(a, sl, c, cons)
    for lane, (s, e, w) in lane_split([(w[2], w[3], w) for w in wins if w[0] == 1]):
        model.add(proc, "PI DMA (logical)", f"logical_pi {w[1]}", s, e - s, 0, id=w[1])
    # Token / pass hierarchy: token window from the capture, pass walls from the per-pass probe window (mean over 16 tokens)
    model.add(proc, "Token/Pass", "token", 0, max(end_all, round(ms_tok * 1e6)), 0, ms_per_token=ms_tok, source="g3 instrumented capture")
    pp = probe["passes"].get(window, {}) if window else {}  # no probe window (e.g. kv191): no measured pass rows
    st = probe["pi_startup"].get(window) or {"first_pass_begin_ms": 0.0, "first_issue_ms": 0.0}
    t = round((st["first_pass_begin_ms"] - st["first_issue_ms"]) * 1e6)
    cats = ("chain_poll", "pi_isr", "rsp_submit", "rsp_syncpoint_issue", "rsp_flush", "softmax", "value_reduce", "rsp_sync_wait", "q6", "cache")
    pass_start, pass_wall = {}, {}
    for p in sorted(pp, key=int):
        v = pp[p]
        wall = round(v["wall_ms"] * 1e6)
        pass_start[int(p)], pass_wall[int(p)] = t, wall
        model.add(proc, "Token/Pass", f"pass {p}", t, wall, 1, layer=int(p) // 2, wall_ms=v["wall_ms"], window=window,
                  kv=KV_OF_WINDOW.get(window), basis="probe mean over 16 tokens; pass-begin to next pass-begin", **{"pass": int(p)})
        off = t
        for c in cats:
            if c in v and v[c]["ms"] > 0:
                d = round(v[c]["ms"] * 1e6)
                model.add(proc, "VR4300 CPU (probe categories)", f"{c} x{int(v[c]['calls'])}", off, d, 0, calls=v[c]["calls"], ms=v[c]["ms"],
                          aggregate=True, **{"pass": int(p)})
                off += d
        t += wall
    # per-token run series (result.json) as its own process: cumulative time, ms/token counter
    series = "MEAS-PHYS run tokens"
    model.proc(series)
    tps = int(res["sram"]["ticks_per_second"])
    cum = 0
    for tk in res["tokens"]:
        tt = int(tk["total_ticks"])
        dur = round(tt * 1e9 / tps)
        model.add(series, "Tokens", f"token {tk['index']}", cum, dur, 0, input=tk["input"], id=tk["id"], crc=tk["crc"],
                  sd_job_ticks=int(tk["sd_job_ticks"]), model_stage_ticks=int(tk["model_stage_ticks"]),
                  engram_ticks=int(tk["engram_ticks"]), other_ticks=int(tk["other_ticks"]))
        model.count(series, "ms/token", cum + dur, tt * 1000 / tps)
        cum += dur
    model.count(proc, "ms/token", 0, 0)
    model.count(proc, "ms/token", max(end_all, round(ms_tok * 1e6)), ms_tok)
    # PI counters
    model.count(proc, "PI queue depth", 0, 0)
    q, cur = 0, 0
    for t_, d in sorted([(s, 1) for _, s, e, b, i in dmas] + [(e, -1) for _, s, e, b, i in dmas]):
        q += d
        model.count(proc, "PI queue depth", t_, q)
    model.count(proc, "PI bytes in flight", 0, 0)
    for t_, db in sorted([(s, b) for _, s, e, b, i in dmas] + [(e, -b) for _, s, e, b, i in dmas]):
        cur += db
        model.count(proc, "PI bytes in flight", t_, cur)
    dmem_counter(model, proc, [(x[0], x[1]) for x in ev_rsp], end_all)
    if fpga:
        add_fpga_events(model, proc, json.loads(Path(fpga).read_text()))
    layer_start = {p // 2: pass_start[p] for p in sorted(pass_start) if p % 2 == 0}
    layer_wall = {L: sum(pass_wall.get(q, 0) for q in (2 * L, 2 * L + 1)) for L in layer_start}
    meas_layer = {}
    if t127:
        for L, r in build_token127(model, proc, layer_start, layer_wall, log_path=t127).items():
            meas_layer[L] = dict(r, wall_ms=layer_wall[L] / 1e6)
        total = max((layer_start[L] + layer_wall[L] for L in layer_start), default=0)
        for tr in ("RSP", "PI DMA", "VR4300 CPU", "RDRAM/RI", "SC64 SDRAM/SD"):
            model.add(proc, tr, "token", 0, total, 0, source="G3 token127 (guest_usb.log, token127_perlayer.csv)")
    model.meta.update(capture=str(cap), probe_window=window, rom=res.get("done"), tokens_run=len(res["tokens"]))
    return {"pass_wall_ms": {p: w / 1e6 for p, w in pass_wall.items()}, "layer": meas_layer}


def _union_ms(ivs, lo, hi):
    """Length (ns) of the union of intervals clipped to [lo, hi]."""
    tot, cur = 0, lo
    for s_, e_ in sorted((max(s_, lo), min(e_, hi)) for s_, e_ in ivs if e_ > lo and s_ < hi):
        if e_ > cur:
            tot += e_ - max(s_, cur)
            cur = e_
    return tot


def read_token127(log_path=T127_LOG, csv_path=None):
    """G3 token-127 command windows + per-group stamps (guest_usb.log) and per-layer PI busy (token127_perlayer.csv)."""
    log = Path(log_path).read_text(errors="replace")
    cmds = [tuple(map(int, m)) for m in re.findall(r"^T64RSPTRACE,COMMAND,index=\d+,start=(\d+),end=(\d+),groups=(\d+)$", log, re.M)]
    groups = [(int(i), int(a, 16) & 0xFFFFFF, int(b, 16) & 0xFFFFFF)
              for i, a, b in re.findall(r"^T64RSPTRACE,GROUP,index=(\d+),start=(\w+),end=(\w+)$", log, re.M)]
    groups.sort()
    g = [c[2] for c in cmds]
    ffn = [128, 176, 176, 160, 160, 176, 160]  # analyze_perlayer.py: 7-command FFN block ends a layer
    ends = [i + 7 for i in range(len(g) - 6) if g[i:i + 7] == ffn]
    spans, prev = [], 0
    for e in ends:
        spans.append((prev, e))
        prev = e
    spans.append((prev, len(g)))  # tail: lm-head / engram
    tail_idx = len(spans) - 1
    rows = {}
    csv = Path(csv_path or T127_DIR / "token127_perlayer.csv")
    for ln in csv.read_text().splitlines()[1:]:
        c = ln.split(",")
        if c[0].isdigit() or c[0] == "tail":
            rows[int(c[0]) if c[0].isdigit() else tail_idx] = {"rsp_ms": float(c[3]), "pi_busy_ms": float(c[4]), "overlap_ms": float(c[5])}
    return cmds, groups, spans, rows


def build_token127(model, proc, layer_start, layer_wall, log_path=T127_LOG, csv_path=None):
    """MEAS-PHYS RSP/PI lanes from G3 token-127 stamps. layer_start/wall (ns) come from the per-pass probe timeline so the
    layers line up with SIM-TICK at token start; commands keep their measured offset inside the layer window."""
    cmds, groups, spans, rows = read_token127(log_path, csv_path)
    gi = 0
    out = {}
    for L, (a, b) in enumerate(spans):
        if L not in layer_start:
            gi += sum(c[2] for c in cmds[a:b])
            continue
        c0 = cmds[a][0]
        l0 = layer_start[L]
        lay_end = l0 + layer_wall[L]
        busy = 0
        for k in range(a, b):
            st, en, ng = cmds[k]
            s0 = l0 + ((st - c0) & 0xFFFFFFFF) * 1e9 / TICKS_HZ
            d = ((en - st) & 0xFFFFFFFF) * 1e9 / TICKS_HZ
            s0 = min(s0, lay_end - 1)
            d = min(d, lay_end - s0)
            busy += d
            model.add(proc, "RSP", f"RSP cmd {k} ({ng} groups)", s0, d, 2, layer=L, cmd=k, groups=ng, src="G3 token127 guest_usb.log")
            gs = groups[gi:gi + ng]
            gi += ng
            wd = [((e_ - s_) & 0xFFFFFF) or 1 for _, s_, e_ in gs]
            tot = sum(wd)
            x = s0
            for (idx, _, _), w in zip(gs, wd):
                gd = d * w / tot
                model.add(proc, "RSP", f"group {idx}", x, gd, 3, layer=L, cmd=k, group=idx, group_ticks=w,
                          basis="24-bit per-group stamp, scaled to the command window")
                x += gd
        model.add(proc, "RSP", f"layer {L} RSP commands", l0, min(layer_wall[L], max(busy, 1)), 1, layer=L, rsp_cmd_window_ms=rows.get(L, {}).get("rsp_ms"))
        if L in rows:
            r = rows[L]
            model.add(proc, "PI DMA", f"layer {L} PI busy", l0, min(r["pi_busy_ms"] * 1e6, layer_wall[L]), 1, layer=L,
                      pi_busy_ms=r["pi_busy_ms"], overlap_ms=r["overlap_ms"], basis="per-layer PI busy (token127_perlayer.csv); start = layer start",
                      src="G3 token127 per-layer bins")
            by = round(PI_BYTES_PER_TOKEN * r["pi_busy_ms"] / sum(x["pi_busy_ms"] for x in rows.values()))
            w = min(r["pi_busy_ms"] * 1e6, layer_wall[L])
            model.add(proc, "RDRAM/RI", f"RDRAM write layer {L}", l0, w, 1, dir="PI->RDRAM", bytes=by, layer=L, basis="PI busy x prorated bytes")
            model.add(proc, "SC64 SDRAM/SD", f"cart read layer {L}", l0, w, 1, dir="cart->PI", bytes=by, layer=L, basis="PI busy x prorated bytes")
            cpu = max(0.0, layer_wall[L] / 1e6 - (r["rsp_ms"] + r["pi_busy_ms"] - r["overlap_ms"]))
            model.add(proc, "VR4300 CPU", f"layer {L} CPU-only (no PI/RSP)", l0, cpu * 1e6, 1, layer=L, cpu_only_ms=cpu,
                      basis="layer wall - (RSP window + PI busy - overlap); duration only, start = layer start")
            out[L] = r
    return out


def build_compare(model, proc, sim, meas_pass_wall, meas_layer, sim_name="SIM-TICK"):
    """Residual counters (SIM - MEAS, ms) per pass and per layer, plus CPU-only time neither PI nor RSP covers."""
    model.proc(proc)
    pi_rsp = sim["rsp"] + sim["pi"]
    lay = defaultdict(lambda: [None, None])
    for p, (s_, e_) in sorted(sim["pass_span"].items()):
        w = meas_pass_wall.get(p)
        if w is not None:
            model.count(proc, "pass residual SIM-MEAS (ms)", s_, (e_ - s_) / 1e6 - w)
            model.count(proc, "pass wall MEAS (ms)", s_, w)
            model.count(proc, "pass wall SIM (ms)", s_, (e_ - s_) / 1e6)
        cpu = ((e_ - s_) - _union_ms(pi_rsp, s_, e_)) / 1e6
        model.count(proc, "CPU-only SIM (ms/pass, no PI or RSP)", s_, cpu)
        a = lay[p // 2]
        a[0] = s_ if a[0] is None else min(a[0], s_)
        a[1] = e_ if a[1] is None else max(a[1], e_)
    for L, (s_, e_) in sorted(lay.items()):
        m = meas_layer.get(L)
        sim_ms = (e_ - s_) / 1e6
        cpu_sim = ((e_ - s_) - _union_ms(pi_rsp, s_, e_)) / 1e6
        args = {"layer": L, "sim_ms": sim_ms, "cpu_only_sim_ms": cpu_sim}
        if m:
            args.update(meas_ms=m["wall_ms"], residual_ms=sim_ms - m["wall_ms"], pi_busy_meas_ms=m["pi_busy_ms"],
                        rsp_meas_ms=m["rsp_ms"], overlap_meas_ms=m["overlap_ms"],
                        cpu_only_meas_ms=m["wall_ms"] - (m["rsp_ms"] + m["pi_busy_ms"] - m["overlap_ms"]))
            model.count(proc, "layer residual SIM-MEAS (ms)", s_, sim_ms - m["wall_ms"])
            model.count(proc, "CPU-only MEAS (ms/layer, wall - (RSP + PI - overlap))", s_, args["cpu_only_meas_ms"])
        model.count(proc, "CPU-only SIM (ms/layer, no PI or RSP)", s_, cpu_sim)
        model.add(proc, "Per-layer residual", f"layer {L}: SIM {sim_ms:.1f} ms vs MEAS {m['wall_ms']:.1f} ms" if m else f"layer {L}: SIM {sim_ms:.1f} ms",
                  s_, e_ - s_, 0, **args)


# ---------------------------------------------------------------- writers

def write_protobuf(model, path):
    from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb
    seq = 1
    trace = pb.Trace()
    uid = [100]

    def new():
        uid[0] += 1
        return uid[0]

    # Descriptors first, one sequence, incremental state cleared on the first packet. Unit tracks are named *threads*
    # of their process (the UI always labels thread tracks from thread_name); counters are named process-scoped tracks.
    proc_uuid, track_uuid, ctr_uuid, tids = {}, {}, {}, {}
    for i, p in enumerate(model.procs):
        pk = trace.packet.add()
        pk.trusted_packet_sequence_id = seq
        d = pk.track_descriptor
        d.uuid = proc_uuid[p] = new()
        d.name = p
        d.process.pid = i + 1
        d.process.process_name = p
        pk = trace.packet.add()  # name the process's main thread too (otherwise an unnamed tid=pid thread appears)
        pk.trusted_packet_sequence_id = seq
        d = pk.track_descriptor
        d.uuid = new()
        d.name = p
        d.thread.pid = d.thread.tid = i + 1
        d.thread.thread_name = p
    order = {u: i for i, u in enumerate(UNITS)}
    keys = sorted({(s.proc, s.track) for s in model.slices}, key=lambda k: (model.procs.index(k[0]), order.get(k[1].split(" #")[0], 99), k[1]))
    for p, t in keys:
        assert t.strip(), f"empty track name in {p}"
        pk = trace.packet.add()
        pk.trusted_packet_sequence_id = seq
        d = pk.track_descriptor
        d.uuid = track_uuid[(p, t)] = new()
        d.name = t
        d.thread.pid = model.procs.index(p) + 1
        d.thread.tid = tids[(p, t)] = 1000 * (model.procs.index(p) + 1) + len(tids) + 1
        d.thread.thread_name = t
    for p, t in sorted({(c.proc, c.track) for c in model.counters}):
        assert t.strip(), f"empty counter name in {p}"
        pk = trace.packet.add()
        pk.trusted_packet_sequence_id = seq
        d = pk.track_descriptor
        d.uuid = ctr_uuid[(p, t)] = new()
        d.parent_uuid = proc_uuid[p]
        d.name = t
        d.counter.unit_name = t
    trace.packet[0].sequence_flags = pb.TracePacket.SEQ_INCREMENTAL_STATE_CLEARED
    # (ts, order, depth key, payload)
    items = []
    for s in model.slices:
        if s.dur == 0:
            items.append((s.ts, 1, s.depth, id(s), "i", s))
        else:
            items.append((s.ts, 1, s.depth, id(s), "b", s))
            items.append((s.ts + s.dur, 0, -s.depth, id(s), "e", s))
    for c in model.counters:
        items.append((c.ts, 1, 0, id(c), "c", c))
    items.sort(key=lambda x: x[:4])
    for ts, _, _, _, kind, o in items:
        pk = trace.packet.add()
        pk.trusted_packet_sequence_id = seq
        pk.timestamp = ts
        pk.sequence_flags = pb.TracePacket.SEQ_NEEDS_INCREMENTAL_STATE
        te = pk.track_event
        if kind == "c":
            te.type = pb.TrackEvent.TYPE_COUNTER
            te.track_uuid = ctr_uuid[(o.proc, o.track)]
            te.double_counter_value = o.value
            continue
        te.track_uuid = track_uuid[(o.proc, o.track)]
        te.type = {"b": pb.TrackEvent.TYPE_SLICE_BEGIN, "e": pb.TrackEvent.TYPE_SLICE_END, "i": pb.TrackEvent.TYPE_INSTANT}[kind]
        if kind == "e":
            continue
        te.name = o.name
        for k, v in o.args.items():
            a = te.debug_annotations.add()
            a.name = k
            if isinstance(v, bool):
                a.bool_value = v
            elif isinstance(v, int):
                a.int_value = v
            elif isinstance(v, float):
                a.double_value = v
            else:
                a.string_value = str(v)
        for fid, term in o.flows:
            (te.terminating_flow_ids if term else te.flow_ids).append(fid)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(trace.SerializeToString())


def write_json(model, path):
    pid = {p: i + 1 for i, p in enumerate(model.procs)}
    tid = {}
    ev = []
    for p in model.procs:
        ev.append({"ph": "M", "pid": pid[p], "name": "process_name", "args": {"name": p}})

    def t(p, tr):
        if (p, tr) not in tid:
            tid[(p, tr)] = len(tid) + 1
            ev.append({"ph": "M", "pid": pid[p], "tid": tid[(p, tr)], "name": "thread_name", "args": {"name": tr}})
        return tid[(p, tr)]
    for s in sorted(model.slices, key=lambda s: (s.ts, s.depth)):
        base = {"pid": pid[s.proc], "tid": t(s.proc, s.track), "name": s.name, "ts": s.ts / 1000, "args": s.args}
        ev.append({**base, "ph": "X", "dur": s.dur / 1000} if s.dur else {**base, "ph": "i", "s": "t"})
        for fid, term in s.flows:
            ev.append({"ph": "f" if term else "s", "id": fid, "pid": base["pid"], "tid": base["tid"], "ts": base["ts"],
                       "name": "flow", "cat": "flow", **({"bp": "e"} if term else {})})
    for c in sorted(model.counters, key=lambda c: c.ts):
        ev.append({"ph": "C", "pid": pid[c.proc], "name": c.track, "ts": c.ts / 1000, "args": {c.track: c.value}})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"traceEvents": ev, "displayTimeUnit": "ms", "metadata": model.meta}))


# ---------------------------------------------------------------- CLI

def _find(rel):
    for root in (HERE.parent.parent, CANON):
        if (root / rel).exists():
            return root / rel
    raise FileNotFoundError(rel)


def build(capture, tick=None, schedule=None, kv=None, kv_spans=None, **kw):
    """kv: build SIM-TICK from that kv's own replay (and MEAS window from KV_WINDOW); tick: legacy single timeline."""
    m = Model()
    if kv is not None:
        kw["window"] = KV_WINDOW.get(kv)
    meas = build_meas(m, capture, **kw)
    if kv is not None or tick:
        ev = sim_events_kv(kv, kv_spans) if kv is not None else sim_events_tick(tick)
        sim = build_sim(m, "SIM-TICK", ev)
        if kv is not None:
            win = kw["window"]
            note = f"MEAS window {win}" if win else "no MEAS window: kv191 has no probe window, MEAS pass rows omitted"
            m.meta.update(sim_tick_kv=kv, sim_tick_source="replay_phases(pi_fifo=True, softmax_kv) token 0", meas_window_note=note)
            m.add("SIM-TICK", "Token/Pass", "SIM-TICK replay", 0, max(e for _, _, e, _ in ev), 0, kv=kv, meas_window=win or "none", note=note)
        build_compare(m, CMP, sim, meas["pass_wall_ms"], meas["layer"])
    if schedule:
        ev, ms = sim_events_schedule(schedule)
        build_sim(m, "SIM-CPSAT", [e for e in ev if e[0] != "_sync"], ms)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capture", required=True, help="physical-sc64 capture dir (result.json)")
    ap.add_argument("--tick", nargs="?", const="default", help="Tick replay timeline JSON (default tick_e2e/pass26_full_token.perfetto.json)")
    ap.add_argument("--schedule", nargs="?", const="default", help="static schedule.json (default binding_chain_750/tick-baseline)")
    ap.add_argument("--kv", type=float, choices=sorted(KV_WINDOW), help="build SIM-TICK from this kv's own replay (135.5/191.5/247.5); sets the MEAS window (kv191: none)")
    ap.add_argument("--pass-probe"), ap.add_argument("--events"), ap.add_argument("--window", default="w0")
    ap.add_argument("--token127", nargs="?", const=str(T127_LOG), help="G3 token-127 guest_usb.log (per-group RSP stamps; per-layer PI busy from token127_perlayer.csv)")
    ap.add_argument("--fpga-profiler", help="SC64 FPGA profiler summary records JSON (b-7bk.16)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tick = _find("codesign/tick_e2e/pass26_full_token.perfetto.json") if a.tick == "default" else a.tick
    sched = _find("codesign/binding_chain_750/tick-baseline/schedule.json") if a.schedule == "default" else a.schedule
    if a.kv is not None:
        tick = None
    m = build(a.capture, tick, sched, kv=a.kv, pass_probe=a.pass_probe, events_json=a.events, window=a.window, fpga=a.fpga_profiler, t127=a.token127)
    (write_json if a.out.endswith(".json") else write_protobuf)(m, a.out)
    print(f"{a.out}: {len(m.slices)} slices, {len(m.counters)} counter samples, {len(m.procs)} processes, "
          f"{Path(a.out).stat().st_size} bytes")


if __name__ == "__main__":
    main()
