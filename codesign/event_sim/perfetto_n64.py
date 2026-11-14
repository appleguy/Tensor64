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
PI_BYTES_PER_TOKEN = 13_786_880  # historical_replay.modeled_logical_pi_bytes
DMEM_RESERVED, DMEM_WINDOW = 2048, 2048  # tick-baseline/placement.json: capacity 4096, reserved 2048
RING = 3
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
            evs.append((s, e, n, p, st, {"src": proc, "overlay": st if unit == "rsp" else None, "unit": unit}))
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

def build_meas(model, capture_dir, pass_probe=None, events_json=None, window="w0", fpga=None):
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
    pp = probe["passes"][window]
    st = probe["pi_startup"][window]
    t = round((st["first_pass_begin_ms"] - st["first_issue_ms"]) * 1e6)
    cats = ("chain_poll", "pi_isr", "rsp_submit", "rsp_syncpoint_issue", "rsp_flush", "softmax", "value_reduce", "rsp_sync_wait", "q6", "cache")
    for p in sorted(pp, key=int):
        v = pp[p]
        wall = round(v["wall_ms"] * 1e6)
        model.add(proc, "Token/Pass", f"pass {p}", t, wall, 1, layer=int(p) // 2, wall_ms=v["wall_ms"], window=window,
                  kv=135.5 if window == "w0" else None, basis="probe mean over 16 tokens; pass-begin to next pass-begin", **{"pass": int(p)})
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
    if fpga:  # SC64 FPGA profiler summary records (b-7bk.16): [{"unit": "sdram"|"sd"|"usb", "ts_ns", "dur_ns", "name", "args"}]
        for r in json.loads(Path(fpga).read_text()):
            tr = "USB" if r.get("unit") == "usb" else "SC64 SDRAM/SD"
            model.add(proc, tr, r.get("name", r.get("unit", "fpga")), r["ts_ns"], r.get("dur_ns", 0), 0, src="fpga-profiler",
                      **r.get("args", {}))
    model.meta.update(capture=str(cap), probe_window=window, rom=res.get("done"), tokens_run=len(res["tokens"]))


# ---------------------------------------------------------------- writers

def write_protobuf(model, path):
    from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as pb
    seq = 1
    trace = pb.Trace()
    uid = [100]

    def new():
        uid[0] += 1
        return uid[0]

    proc_uuid, track_uuid, ctr_uuid = {}, {}, {}
    for i, p in enumerate(model.procs):
        pk = trace.packet.add()
        pk.trusted_packet_sequence_id = seq
        d = pk.track_descriptor
        d.uuid = proc_uuid[p] = new()
        d.name = p
        d.process.pid = i + 1
        d.process.process_name = p
    order = {u: i for i, u in enumerate(UNITS)}
    keys = sorted({(s.proc, s.track) for s in model.slices}, key=lambda k: (model.procs.index(k[0]), order.get(k[1].split(" #")[0], 99), k[1]))
    for p, t in keys:
        pk = trace.packet.add()
        pk.trusted_packet_sequence_id = seq
        d = pk.track_descriptor
        d.uuid = track_uuid[(p, t)] = new()
        d.parent_uuid = proc_uuid[p]
        d.name = t
    for p, t in sorted({(c.proc, c.track) for c in model.counters}):
        pk = trace.packet.add()
        pk.trusted_packet_sequence_id = seq
        d = pk.track_descriptor
        d.uuid = ctr_uuid[(p, t)] = new()
        d.parent_uuid = proc_uuid[p]
        d.name = t
        d.counter.unit_name = t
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


def build(capture, tick=None, schedule=None, **kw):
    m = Model()
    build_meas(m, capture, **kw)
    if tick:
        ev = sim_events_tick(tick)
        build_sim(m, "SIM-TICK", ev)
    if schedule:
        ev, ms = sim_events_schedule(schedule)
        build_sim(m, "SIM-CPSAT", [e for e in ev if e[0] != "_sync"], ms)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capture", required=True, help="physical-sc64 capture dir (result.json)")
    ap.add_argument("--tick", nargs="?", const="default", help="Tick replay timeline JSON (default tick_e2e/pass26_full_token.perfetto.json)")
    ap.add_argument("--schedule", nargs="?", const="default", help="static schedule.json (default binding_chain_750/tick-baseline)")
    ap.add_argument("--pass-probe"), ap.add_argument("--events"), ap.add_argument("--window", default="w0")
    ap.add_argument("--fpga-profiler", help="SC64 FPGA profiler summary records JSON (b-7bk.16)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tick = _find("codesign/tick_e2e/pass26_full_token.perfetto.json") if a.tick == "default" else a.tick
    sched = _find("codesign/binding_chain_750/tick-baseline/schedule.json") if a.schedule == "default" else a.schedule
    m = build(a.capture, tick, sched, pass_probe=a.pass_probe, events_json=a.events, window=a.window, fpga=a.fpga_profiler)
    (write_json if a.out.endswith(".json") else write_protobuf)(m, a.out)
    print(f"{a.out}: {len(m.slices)} slices, {len(m.counters)} counter samples, {len(m.procs)} processes, "
          f"{Path(a.out).stat().st_size} bytes")


if __name__ == "__main__":
    main()
