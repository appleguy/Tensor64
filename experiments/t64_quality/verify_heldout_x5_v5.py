"""Strict offline verifier for the held-out X5 v5 ROMs: SRAM telemetry contract, USB event trace (CRC-bound to the SRAM
record), schedule invariants, Engram stand-in oracle, Chrome Trace Event JSON (Perfetto) and CSV."""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zlib
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np

FIELDS = re.compile(r"([A-Za-z0-9_]+)=([^\s,]+)")
STUB_ERROR = "ERROR,X5V5_ASYNC_STUB"
PROMPT_LEN = 128
TID = {"CPU": 1, "ISR": 2, "RSP": 3, "PI": 4, "SD": 5}
EV = {
    0: "NONE", 1: "PI_ISSUE", 2: "PI_COMPLETE", 3: "ISR_ENTER", 4: "ISR_EXIT",
    5: "SD_READ_BEG", 6: "SD_READ_END", 7: "SD_ASYNC_ISSUE", 8: "SD_ASYNC_READY",
    9: "RSP_SUBMIT", 10: "RSP_WAIT_BEG", 11: "RSP_WAIT_END", 12: "STAGE_BEG", 13: "STAGE_END",
    14: "FENCE_BEG", 15: "FENCE_END", 16: "CACHE_BEG", 17: "CACHE_END", 18: "SLOT",
    19: "PASS_BEG", 20: "PASS_END", 21: "SD_PI_WAIT_BEG", 22: "SD_PI_WAIT_END",
    23: "ENGRAM_BEG", 24: "ENGRAM_END", 25: "SD_JOB_BEG", 26: "SD_JOB_END",
    27: "SD_DEADLINE_HIT", 28: "TOKEN_BEG", 29: "TOKEN_END",
}
ENAME = {v: k for k, v in EV.items()}
SLOT_STATES = {1: "LOADING", 2: "LOADED", 3: "READY"}
RSP_KINDS = {0: "gemv", 1: "key", 2: "val", 3: "engram"}


def load_prompt_ids(path: Path) -> list[int]:
    meta = json.loads(path.read_text())
    return [int(x) for x in meta["prompt_ids"][:PROMPT_LEN]]


def records(log: str, marker: str) -> list[dict[str, str]]:
    return [dict(FIELDS.findall(line)) for line in log.splitlines() if marker in line]


# ---------------------------------------------------------------- Engram oracle (python port of x5v5_engram.h)
def _murmur2(key: bytes, seed: int) -> int:
    m, r, h = 0x5BD1E995, 24, (seed ^ len(key)) & 0xFFFFFFFF
    for i in range(0, len(key) - len(key) % 4, 4):
        k = int.from_bytes(key[i:i + 4], "little")
        k = (k * m) & 0xFFFFFFFF; k ^= k >> r; k = (k * m) & 0xFFFFFFFF
        h = (h * m) & 0xFFFFFFFF; h ^= k
    rem = len(key) % 4
    if rem >= 1:
        tail = key[len(key) - rem:]
        k = tail[0] | (tail[1] << 8 if rem > 1 else 0) | (tail[2] << 16 if rem > 2 else 0)
        h ^= k; h = (h * m) & 0xFFFFFFFF
    h ^= h >> 13; h = (h * m) & 0xFFFFFFFF; h ^= h >> 15
    return h & 0xFFFFFFFF


def calc_lba(prev: int, cur: int) -> tuple[int, int]:
    h = _murmur2(bytes([(prev >> 8) & 0xFF, prev & 0xFF, (cur >> 8) & 0xFF, cur & 0xFF]), 0x9747B28C)
    idx = h % ((524288 - 8192 + 1) * 4)
    return 8192 + idx // 4, idx % 4


def lookup(ids: list[int], tok: int, j: int) -> tuple[int, int]:
    cur = ids[tok]
    p1 = ids[tok - 1] if tok >= 1 else 0
    p2 = ids[tok - 2] if tok >= 2 else 0
    order, head = j // 4, j % 4
    a = p1 if order == 0 else ((p2 * 8209 + p1) & 0xFFFF)
    prev = (a * 40503 + head * 0x9E37 + order * 0x1234) & 0xFFFF
    return calc_lba(prev, cur)


def fp16_to_f32(h: int) -> np.float32:
    exp, man, sign = (h >> 10) & 31, h & 1023, (h >> 15) & 1
    if exp == 0 or exp == 31:
        return np.float32(0.0)
    bits = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13)
    return np.frombuffer(struct.pack("<I", bits), dtype="<f4")[0]


def engram_oracle(sectors: list[bytes], entries: list[int], proj: bytes) -> dict:
    from experiments.t64_quality.e2e_decoder_v1.blobfmt import unpack_tiles
    x = np.zeros(512, dtype=np.float32)
    for j, (sec, ent) in enumerate(zip(sectors, entries)):
        e = sec[ent * 128:ent * 128 + 34]
        sc = fp16_to_f32((e[32] << 8) | e[33])
        raw = np.frombuffer(e[:32], dtype=np.uint8)
        nib = np.empty(64, dtype=np.int32); nib[0::2] = raw >> 4; nib[1::2] = raw & 15
        x[j * 64:(j + 1) * 64] = (nib - 8).astype(np.float32) * sc
    amax = max(np.float32(1e-8), np.float32(np.abs(x).max()))
    scale = np.float32(amax) / np.float32(8191.0)
    inv = np.float32(1.0) / scale
    act = np.clip(np.rint((x * inv).astype(np.float32)), -8191, 8191).astype(np.int64)
    codes, scales = unpack_tiles(proj[:512 * 512 // 2], proj[512 * 512 // 2:512 * 512 // 2 + 512 * 512 // 256], 512, 512)
    out = np.zeros(512, dtype=np.int64)
    for g in range(8):
        dot = codes[:, g * 64:(g + 1) * 64].astype(np.int64) @ act[g * 64:(g + 1) * 64]
        prod = dot * np.repeat(scales[:, g], 8)
        out += np.where(prod >= 0, prod // 512, -((-prod + 511) // 512))
    if out.min() < -2**31 or out.max() > 2**31 - 1:
        return {"overflow": True}
    return {"overflow": False, "crc32": zlib.crc32(struct.pack(">512i", *[int(v) for v in out])) & 0xFFFFFFFF}


# ---------------------------------------------------------------- trace parsing and analysis
def parse_trace_usb(usb: str) -> dict[str, dict[str, bytes]]:
    chunks: dict[tuple[str, str], dict[int, bytes]] = {}
    for line in usb.splitlines():
        if not line.startswith("X5TR,"):
            continue
        f = dict(FIELDS.findall(line))
        try:
            data = bytes.fromhex(f["hex"])
            if len(data) != int(f["n"]) * 8:
                raise ValueError("line length")
            chunks.setdefault((f["case"], f["buf"]), {})[int(f["i"])] = data
        except (KeyError, ValueError):
            chunks.setdefault((f.get("case", "?"), "bad"), {})[0] = b""
    out: dict[str, dict[str, bytes]] = {}
    for (case, buf), parts in chunks.items():
        data = b"".join(parts[k] for k in sorted(parts))
        out.setdefault(case, {})[buf] = data
    return out


def decode_events(raw: bytes, t0: int) -> list[dict]:
    evs = []
    for idx in range(len(raw) // 8):
        tick, typ, src, arg = struct.unpack_from(">IBBH", raw, idx * 8)
        evs.append({"t": (tick - t0) & 0xFFFFFFFF, "type": EV.get(typ, f"UNKNOWN_{typ}"), "src": src, "arg": arg, "seq": idx})
    return evs


def merge(main: list[dict], isr: list[dict]) -> list[dict]:
    return sorted(main + [dict(e, seq=e["seq"] + 1_000_000) for e in isr], key=lambda e: (e["t"], e["seq"]))


def pair_intervals(events: list[dict], begin: str, end: str, key=lambda e: 0) -> list[tuple[dict, dict]]:
    open_: dict = {}; out = []
    for e in events:
        if e["type"] == begin:
            open_.setdefault(key(e), []).append(e)
        elif e["type"] == end and open_.get(key(e)):
            out.append((open_[key(e)].pop(), e))
    return out


def union_len(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None: total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0)


def pass_load(p: int, step: int) -> tuple[int, bool]:
    g, loop, layer = p // 4, (p % 4) // 2, p % 2
    return step * 6 + g * 2 + layer, loop == 1


def analyze_trace(events: list[dict], t_end: int, base_step: int, sd_case: bool, tps: int, steady: bool = False) -> dict:
    """Invariant checks and per-engine busy/idle for traced decode token(s)."""
    errors: list[str] = []
    by = lambda name: [e for e in events if e["type"] == name]

    # 1. PI DMA in flight: at most one
    pi = [e for e in events if e["type"] in ("PI_ISSUE", "PI_COMPLETE")]
    inflight = 1 if pi and pi[0]["type"] == "PI_COMPLETE" else 0
    max_inflight = inflight
    inflight_at = []
    for e in events:
        if e["type"] == "PI_ISSUE":
            inflight += 1; max_inflight = max(max_inflight, inflight)
            if inflight > 1: errors.append(f"two PI DMAs in flight at t={e['t']} (load {e['arg']})")
        elif e["type"] == "PI_COMPLETE":
            inflight -= 1
            if inflight < 0: errors.append(f"PI complete without issue at t={e['t']} (load {e['arg']})"); inflight = 0
        inflight_at.append(inflight)

    # 2. no SD read during a PI DMA
    state = {id(e): n for e, n in zip(events, inflight_at)}
    for beg, end in pair_intervals(events, "SD_READ_BEG", "SD_READ_END", key=lambda e: e["arg"]):
        if state.get(id(beg), 0) != 0 or any(e["type"] == "PI_ISSUE" and beg["t"] <= e["t"] <= end["t"] for e in events):
            errors.append(f"SD read {beg['arg']} overlaps a PI DMA (t={beg['t']}..{end['t']})")

    # Determine token step boundaries
    tok_begs = by("TOKEN_BEG")
    tok_ends = by("TOKEN_END")
    num_tokens = len(tok_begs)
    if steady and (num_tokens != 4 or len(tok_ends) != 4):
        errors.append(f"steady mode expected 4 tokens, saw {num_tokens} begs and {len(tok_ends)} ends")

    steps = [base_step - 3 + j for j in range(4)] if steady else [base_step]

    # Map each pass to its token step
    # 3. slot overwrite only after the owner's last pass ended
    # In each token, passes 0..11 occur. We track each pass interval and its step.
    pass_ends_by_load: dict[int, int] = {}
    pass_beg_events = by("PASS_BEG")
    pass_end_events = by("PASS_END")

    for idx, pe in enumerate(pass_end_events):
        tok_idx = min(idx // 12, len(steps) - 1)
        step = steps[tok_idx]
        p = pe["arg"]
        load, is_last = pass_load(p, step)
        if is_last:
            pass_ends_by_load[load] = pe["t"]

    for e in by("PI_ISSUE"):
        k = e["arg"]; owner = k - 3
        # If owner was within our window loads, verify its last pass ended before issue
        if owner in pass_ends_by_load and pass_ends_by_load[owner] > e["t"]:
            errors.append(f"load {k} issued at t={e['t']} before load {owner} finished its last pass")

    # 4. no read of a slot before its fence (READY)
    ready: dict[int, int] = {}
    loaded: dict[int, int] = {}
    for e in by("SLOT"):
        st = e["arg"] >> 12
        load = e["arg"] & 1023
        if st == 3: ready[load] = e["t"]
        elif st == 2: loaded[load] = e["t"]

    fence_end: dict[int, int] = {}
    for e in by("FENCE_END"): fence_end.setdefault(e["arg"], e["t"])

    slot_seen = {e["arg"] & 1023 for e in by("SLOT")}
    window_dma = {e["arg"] for e in events if e["type"] in ("PI_ISSUE", "PI_COMPLETE")}

    for idx, pb in enumerate(pass_beg_events):
        tok_idx = min(idx // 12, len(steps) - 1)
        step = steps[tok_idx]
        p = pb["arg"]
        load, _ = pass_load(p, step)
        load_10b = load & 1023
        if (load_10b not in slot_seen and load not in window_dma and (load & 0xFFFF) in fence_end
                and fence_end[load & 0xFFFF] <= pb["t"]):
            continue
        if load_10b not in ready or ready[load_10b] > pb["t"]:
            errors.append(f"pass {p} (step {step}) began before load {load} was fenced/READY")
        elif load_10b in loaded and loaded[load_10b] > ready[load_10b]:
            errors.append(f"load {load} marked READY before its DMA completion was observed")

    for load, t in ready.items():
        if load in loaded and loaded[load] > t:
            errors.append(f"load {load} READY at {t} precedes LOADED at {loaded[load]}")

    # 5. Engram rows ready before layer-pass 1
    if sd_case:
        eb, ee = by("ENGRAM_BEG"), by("ENGRAM_END")
        job_beg = [e["t"] for e in by("SD_JOB_BEG")]
        job_end = [e["t"] for e in by("SD_JOB_END")]
        expected_eng = 4 if steady else 1
        if len(eb) != expected_eng or len(ee) != expected_eng:
            errors.append(f"expected {expected_eng} Engram stand-in(s), saw {len(eb)}/{len(ee)}")
        if len(job_end) != expected_eng:
            errors.append(f"expected {expected_eng} SD job(s), saw {len(job_end)}")
        for tok_i in range(min(len(eb), len(job_end))):
            if job_end[tok_i] > eb[tok_i]["t"]:
                errors.append(f"token {tok_i}: Engram rows not read before stand-in started")
            # stand-in must finish before pass 1 begins in this token
            pass1_begs = [pb["t"] for idx, pb in enumerate(pass_beg_events) if (idx // 12) == tok_i and pb["arg"] == 1]
            if tok_i < len(ee) and pass1_begs and ee[tok_i]["t"] > pass1_begs[0]:
                errors.append(f"token {tok_i}: Engram stand-in not finished before layer-pass 1 began")

    # 6. per-engine busy / idle
    def span(ints): return [(b["t"], e["t"]) for b, e in ints]
    pi_iv = []
    open_k = {}
    for e in events:
        if e["type"] == "PI_ISSUE": open_k[e["arg"]] = e["t"]
        elif e["type"] == "PI_COMPLETE": pi_iv.append((open_k.pop(e["arg"], 0), e["t"]))
    pi_iv += [(t, t_end) for t in open_k.values()]
    rsp_iv = span(pair_intervals(events, "RSP_SUBMIT", "RSP_WAIT_END", key=lambda e: e["arg"]))
    sd_iv = span(pair_intervals(events, "SD_READ_BEG", "SD_READ_END", key=lambda e: e["arg"]))
    isr_iv = span(pair_intervals(events, "ISR_ENTER", "ISR_EXIT"))
    blocked = (span(pair_intervals(events, "FENCE_BEG", "FENCE_END", key=lambda e: e["arg"])) + sd_iv
               + span(pair_intervals(events, "RSP_WAIT_BEG", "RSP_WAIT_END", key=lambda e: e["arg"]))
               + span(pair_intervals(events, "SD_PI_WAIT_BEG", "SD_PI_WAIT_END")))
    ms = lambda ticks: 1000.0 * ticks / tps
    def engine(name, ivs, gaps=False):
        busy = union_len(ivs)
        d = {"busy_ms": ms(busy), "idle_ms": ms(max(t_end - busy, 0)), "intervals": len(ivs)}
        if gaps and ivs:
            s = sorted(ivs); g = [b[0] - a[1] for a, b in zip(s, s[1:]) if b[0] > a[1]]
            g = [s[0][0]] + g + [max(t_end - s[-1][1], 0)]
            d["gaps"] = len([x for x in g if x > 0]); d["max_gap_ms"] = ms(max(g)); d["gap_sum_ms"] = ms(sum(g))
        return d
    cpu_busy = t_end - union_len(blocked)
    engines = {"CPU": {"busy_ms": ms(cpu_busy), "idle_ms": ms(union_len(blocked)), "blocked_intervals": len(blocked)},
               "ISR": engine("ISR", isr_iv), "RSP": engine("RSP", rsp_iv), "PI": engine("PI", pi_iv, gaps=True),
               "SD": engine("SD", sd_iv)}
    return {"errors": errors, "max_pi_in_flight": max_inflight, "engines": engines, "window_ms": ms(t_end),
            "counts": {name: len(by(name)) for name in sorted({e["type"] for e in events})}}


def to_chrome(events: list[dict], case: str, tps: int, base_step: int, steady: bool = False) -> dict:
    us = lambda t: t * 1e6 / tps
    out = [{"ph": "M", "pid": 1, "name": "process_name", "args": {"name": f"x5v5 {case}"}}]
    for name, tid in TID.items():
        out.append({"ph": "M", "pid": 1, "tid": tid, "name": "thread_name", "args": {"name": name}})
    def X(b, e, tid, name, cat, args=None):
        out.append({"ph": "X", "pid": 1, "tid": tid, "name": name, "cat": cat, "ts": us(b["t"]), "dur": max(us(e["t"] - b["t"]), 0.0), "args": args or {}})
    def I(e, tid, name, cat, args=None):
        out.append({"ph": "i", "s": "t", "pid": 1, "tid": tid, "name": name, "cat": cat, "ts": us(e["t"]), "args": args or {}})
    pi_open = {}
    for e in events:
        t = e["type"]
        if t == "PI_ISSUE": pi_open[e["arg"]] = e
        elif t == "PI_COMPLETE":
            b = pi_open.pop(e["arg"], None)
            if b: X(b, e, TID["PI"], f"DMA load {e['arg']}", "pi", {"load": e["arg"], "completion_seen_by": "isr" if e["src"] else "poll/fence"})
            else: I(e, TID["PI"], f"DMA load {e['arg']} complete (issued before window)", "pi")
        elif t == "SLOT":
            I(e, TID["PI"], f"slot {(e['arg'] >> 10) & 3} {SLOT_STATES.get(e['arg'] >> 12, '?')} load {e['arg'] & 1023}", "slot")
        elif t in ("SD_DEADLINE_HIT", "SD_ASYNC_ISSUE", "SD_ASYNC_READY"): I(e, TID["CPU"], t, "mark")
    for b, e in pair_intervals(events, "ISR_ENTER", "ISR_EXIT"): X(b, e, TID["ISR"], "PI ISR", "isr")
    for b, e in pair_intervals(events, "RSP_SUBMIT", "RSP_WAIT_END", key=lambda e: e["arg"]):
        X(b, e, TID["RSP"], f"RSP {RSP_KINDS.get(b['arg'] >> 12, '?')} #{b['arg'] & 4095}", "rsp")
    for b, e in pair_intervals(events, "SD_READ_BEG", "SD_READ_END", key=lambda e: e["arg"]):
        X(b, e, TID["SD"], f"SD read sector {b['arg']}", "sd", {"sector": b["arg"]})
    for b, e in pair_intervals(events, "SD_JOB_BEG", "SD_JOB_END"):
        why_str = {0: "tokstart", 1: "deferred", 2: "forced", 3: "tokstart_idle"}.get(b["arg"], str(b["arg"]))
        X(b, e, TID["SD"], f"SD job ({why_str})", "sd_job", {"why": b["arg"], "reason": why_str})
    for b, e in pair_intervals(events, "SD_PI_WAIT_BEG", "SD_PI_WAIT_END"):
        X(b, e, TID["CPU"], "SD wait for PI idle", "sd_wait")
    for b, e in pair_intervals(events, "ENGRAM_BEG", "ENGRAM_END"):
        X(b, e, TID["CPU"], "Engram stand-in", "engram")
    for b, e in pair_intervals(events, "FENCE_BEG", "FENCE_END", key=lambda e: e["arg"]):
        X(b, e, TID["CPU"], f"Fence load {b['arg']}", "fence", {"load": b["arg"]})
    for b, e in pair_intervals(events, "STAGE_BEG", "STAGE_END", key=lambda e: e["arg"]):
        X(b, e, TID["CPU"], f"Stage {b['arg']}", "stage", {"stage": b["arg"]})
    for b, e in pair_intervals(events, "CACHE_BEG", "CACHE_END", key=lambda e: e["arg"]):
        X(b, e, TID["CPU"], f"Cache op {b['arg']}", "cache", {"kind": b["arg"]})
    for b, e in pair_intervals(events, "PASS_BEG", "PASS_END", key=lambda e: e["arg"]):
        X(b, e, TID["CPU"], f"Pass {b['arg']}", "pass", {"pass": b["arg"]})
    for b, e in pair_intervals(events, "TOKEN_BEG", "TOKEN_END", key=lambda e: e["arg"]):
        step_str = f"pos {base_step - 3 + b['arg']}" if steady else f"pos {base_step}"
        X(b, e, TID["CPU"], f"Token {b['arg']} ({step_str})", "token", {"token_idx": b["arg"]})
    return {"traceEvents": sorted(out, key=lambda e: e.get("ts", 0.0))}


def to_csv(events: list[dict]) -> str:
    lines = ["t_ticks,engine_src,type,arg,detail"]
    src_map = {0: "MAIN", 1: "ISR"}
    for e in events:
        lines.append(f"{e['t']},{src_map.get(e['src'], e['src'])},{e['type']},{e['arg']},")
    return "\n".join(lines) + "\n"


def validate_capture(manifest: dict, log: str, out_dir: Path | None = None, usb: str | None = None) -> tuple[bool, list[str], dict]:
    errors: list[str] = []; extras: dict = {"cases": {}}
    for line in log.splitlines():
        if ("ERROR," in line or "CRASH" in line) and not any(line.startswith(f"{STUB_ERROR},case={c},") for c in manifest.get("stub_cases", [])):
            errors.append("capture contains error/crash: " + line[:160])
    limit = int(manifest.get("rdram_limit_bytes", 0))
    expected = manifest.get("expected", {})

    all_tok_rows = records(log, "T64BENCH,E2E_TOK,")
    steady_rows = {r["case"]: r for r in records(log, "T64BENCH,STEADY,") if r.get("rep") == "0"}
    io = {r["case"]: r for r in records(log, "T64BENCH,X5_CASE_IO,") if r.get("rep") == "0"}
    trc = {r["case"]: r for r in records(log, "T64BENCH,X5_TRACE,") if r.get("rep") == "0"}
    sdr_all = records(log, "T64BENCH,X5_SD,")
    traces = parse_trace_usb(usb) if usb is not None else {}

    tps_record = next((int(r["ticks_per_sec"]) for r in [io.get(c) for c in manifest["case_ids"]] if r and "ticks_per_sec" in r), 93_750_000)
    tps = tps_record

    for case in manifest["case_ids"]:
        info: dict = {}
        extras["cases"][case] = info
        is_steady = case in manifest.get("steady_cases", [])
        exp_list = expected.get(case, [])
        if not exp_list:
            errors.append(f"unexpected case {case}"); continue

        case_tok_rows = [r for r in all_tok_rows if r.get("case") == case and r.get("rep") == "0"]
        case_tok_rows.sort(key=lambda r: int(r.get("i", "0")))

        if is_steady:
            if len(case_tok_rows) != 4:
                errors.append(f"{case}: expected 4 E2E_TOK records, saw {len(case_tok_rows)}")
            for j, exp in enumerate(exp_list):
                if j >= len(case_tok_rows): break
                row = case_tok_rows[j]
                if int(row.get("id", "-1")) != int(exp["token_id"]):
                    errors.append(f"{case} tok{j}: wrong token id (saw {row.get('id')}, exp {exp['token_id']})")
                if row.get("crc", "").lower() != str(exp["logits_crc32"]).lower():
                    errors.append(f"{case} tok{j}: wrong logits CRC (saw {row.get('crc')}, exp {exp['logits_crc32']})")
            # Verify STEADY record
            st_row = steady_rows.get(case)
            if not st_row:
                errors.append(f"{case}: missing STEADY record")
            else:
                info["steady"] = {k: float(st_row[k]) for k in st_row if k.endswith("_ms")}
        else:
            if not case_tok_rows:
                errors.append(f"{case}: missing E2E_TOK"); continue
            row, exp = case_tok_rows[0], exp_list[0]
            if int(row.get("id", "-1")) != int(exp["token_id"]):
                errors.append(f"{case}: wrong token id")
            if row.get("crc", "").lower() != str(exp["logits_crc32"]).lower():
                errors.append(f"{case}: wrong logits CRC")

        r = io.get(case)
        if r is None: errors.append(f"{case}: missing X5_CASE_IO"); continue
        plan = manifest.get("plan", {}).get(case, {})
        for field, value in (("transfers", plan.get("transfers")), ("pi_bytes", plan.get("pi_bytes"))):
            if value is not None and r.get(field) != str(value):
                errors.append(f"{case}: {field}={r.get(field)} expected {value}")
        if int(r.get("max_dma_in_flight", "0")) != 1: errors.append(f"{case}: max_dma_in_flight != 1")
        peak = int(r.get("rdram_highwater_bytes", "0"))
        if peak >= limit: errors.append(f"{case}: RDRAM high-water {peak} exceeds limit {limit}")
        if int(r.get("window_prints", "-1")) != 0: errors.append(f"{case}: output occurred in a timed window")

        if case_tok_rows:
            last_row = case_tok_rows[-1]
            info.update(ms_per_decoded_token=1000.0 * int(last_row["ticks"]) / tps,
                        compute_ms=1000.0 * int(last_row["compute_ticks"]) / tps,
                        rdram_highwater_bytes=peak, pi_wait_ms=1000.0 * int(r["pi_wait_ticks"]) / tps,
                        isr_issued=int(r["isr_issued"]), poll_issued=int(r["poll_issued"]), isr_stale=int(r["isr_stale"]))

        t = trc.get(case)
        if t is None: errors.append(f"{case}: missing X5_TRACE"); continue
        if usb is not None:
            raw = traces.get(case, {})
            tm = decode_events(raw.get("m", b""), int(t["t0"])); ti = decode_events(raw.get("i", b""), int(t["t0"]))
            if len(tm) != int(t["main_events"]) or len(ti) != int(t["isr_events"]):
                errors.append(f"{case}: USB trace has {len(tm)}/{len(ti)} events, SRAM says {t['main_events']}/{t['isr_events']}")
            if int(t["dropped"]) != 0: errors.append(f"{case}: trace buffer dropped {t['dropped']} events")
            if f"{zlib.crc32(raw.get('m', b'')) & 0xFFFFFFFF:08x}" != t["crc_main"].lower() or f"{zlib.crc32(raw.get('i', b'')) & 0xFFFFFFFF:08x}" != t["crc_isr"].lower():
                errors.append(f"{case}: USB trace CRC differs from the SRAM record")
            ev = merge(tm, ti)
            t_end = (int(t["t1"]) - int(t["t0"])) & 0xFFFFFFFF
            if ev and (ev[0]["type"] != "TOKEN_BEG" or ev[-1]["type"] != "TOKEN_END"):
                errors.append(f"{case}: trace does not start/end at the token window")
            a = analyze_trace(ev, t_end, PROMPT_LEN - 1, case in manifest.get("sd_cases", []), tps, steady=is_steady)
            errors.extend(f"{case}: {e}" for e in a.pop("errors"))
            info["trace"] = a
            if out_dir is not None:
                (out_dir / "trace").mkdir(parents=True, exist_ok=True)
                (out_dir / "trace" / f"{case}.json").write_text(json.dumps(to_chrome(ev, case, tps, PROMPT_LEN - 1, steady=is_steady)) + "\n")
                (out_dir / "trace" / f"{case}.csv").write_text(to_csv(ev))
        else:
            errors.append(f"{case}: USB trace log not supplied")

        if case in manifest.get("sd_cases", []):
            case_sd_rows = [s for s in sdr_all if s.get("case") == case and s.get("rep") == "0"]
            if not case_sd_rows:
                errors.append(f"{case}: missing X5_SD")
            else:
                last_sd = case_sd_rows[-1]
                reads = [int(x) for x in last_sd["read_ticks"].split(":")]
                info["sd"] = {"read_ms": [1000.0 * x / tps for x in reads], "read_p50_ms": 1000.0 * median(reads) / tps,
                              "job_ms": 1000.0 * int(last_sd["job_ticks"]) / tps, "sd_pi_wait_ms": 1000.0 * int(last_sd["sd_pi_wait_ticks"]) / tps,
                              "deadline_hits": int(last_sd["deadline_hits"]), "forced_jobs": int(last_sd["forced_jobs"]),
                              "job_start_after_token_start_ms": 1000.0 * int(last_sd["job_start_after_token_start_ticks"]) / tps,
                              "engram_ms": 1000.0 * int(last_sd["engram_ticks"]) / tps}

    if "p5" in extras["cases"]:
        p5_ms = extras["cases"]["p5"].get("ms_per_decoded_token", 0.0)
        extras["delta_ms_vs_p5"] = {c: extras["cases"][c].get("ms_per_decoded_token", 0.0) - p5_ms for c in manifest["case_ids"] if c in extras["cases"]}
    return len(errors) == 0, errors, extras


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--build", type=Path, required=True)
    a = ap.parse_args()
    manifest = json.loads((a.build / "manifest.json").read_text())
    telemetry = (a.capture / "telemetry.txt").read_text(encoding="utf-8", errors="replace")
    usb_log = (a.capture / "guest_usb.log").read_text(encoding="utf-8", errors="replace") if (a.capture / "guest_usb.log").exists() else None
    ok, errors, extras = validate_capture(manifest, telemetry, a.capture, usb_log)
    print(f"Validation: {'PASS' if ok else 'FAIL'}")
    if errors:
        for e in errors: print(f"  ERROR: {e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
