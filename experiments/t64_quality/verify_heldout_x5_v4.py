"""Strict offline verifier for the held-out X5 v4 ROMs: SRAM telemetry contract, USB event trace (CRC-bound to the SRAM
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIELDS = re.compile(r"([A-Za-z0-9_]+)=([^,\s]+)")
STAGES = ["embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore", "aquant", "akey", "asoft", "aval", "afin",
          "act", "head", "argmax"]
EV = {1: "PI_ISSUE", 2: "PI_COMPLETE", 3: "ISR_ENTER", 4: "ISR_EXIT", 5: "SD_READ_BEG", 6: "SD_READ_END",
      7: "SD_ASYNC_ISSUE", 8: "SD_ASYNC_READY", 9: "RSP_SUBMIT", 10: "RSP_WAIT_BEG", 11: "RSP_WAIT_END",
      12: "STAGE_BEG", 13: "STAGE_END", 14: "FENCE_BEG", 15: "FENCE_END", 16: "CACHE_BEG", 17: "CACHE_END",
      18: "SLOT", 19: "PASS_BEG", 20: "PASS_END", 21: "SD_PI_WAIT_BEG", 22: "SD_PI_WAIT_END", 23: "ENGRAM_BEG",
      24: "ENGRAM_END", 25: "SD_JOB_BEG", 26: "SD_JOB_END", 27: "SD_DEADLINE_HIT", 28: "TOKEN_BEG", 29: "TOKEN_END"}
ENAME = {v: k for k, v in EV.items()}
SLOT_STATES = {1: "LOADING", 2: "LOADED", 3: "READY"}
CACHE_KINDS = {1: "writeback", 2: "invalidate", 3: "writeback_invalidate", 4: "fence_invalidate"}
RSP_KINDS = {0: "gemv", 1: "key", 2: "val", 3: "engram"}
# interval pairs: (begin, end) -> (engine tid, label)
TID = {"CPU": 1, "ISR": 2, "RSP": 3, "PI": 4, "SD": 5}
STUB_ERROR = "ERROR,X5V4_ASYNC_STUB"
PROMPT_LEN = 128
X5E_START_LBA, X5E_SECTORS = 8192, 524288 - 8192 + 1


def records(log: str, marker: str) -> list[dict[str, str]]:
    return [dict(FIELDS.findall(line)) for line in log.splitlines() if marker in line]


# ---------------------------------------------------------------- Engram oracle (python port of x5v4_engram.h)
def _murmur2(key: bytes, seed: int) -> int:
    m, r, h = 0x5BD1E995, 24, (seed ^ len(key)) & 0xFFFFFFFF
    for i in range(0, len(key) - len(key) % 4, 4):
        k = int.from_bytes(key[i:i + 4], "little")
        k = (k * m) & 0xFFFFFFFF; k ^= k >> r; k = (k * m) & 0xFFFFFFFF
        h = (h * m) & 0xFFFFFFFF; h ^= k
    tail = key[len(key) - len(key) % 4:]
    if tail:
        for idx in range(len(tail) - 1, -1, -1):
            h ^= tail[idx] << (8 * idx)
        h = (h * m) & 0xFFFFFFFF
    h ^= h >> 13; h = (h * m) & 0xFFFFFFFF; h ^= h >> 15
    return h


def calc_lba(prev: int, cur: int) -> tuple[int, int]:
    key = bytes([(prev >> 8) & 255, prev & 255, (cur >> 8) & 255, cur & 255])
    idx = _murmur2(key, 0x9747B28C) % (X5E_SECTORS * 4)
    return X5E_START_LBA + idx // 4, idx % 4


def lookup(ids: list[int], i: int, j: int) -> tuple[int, int]:
    cur = ids[i]; p1 = ids[i - 1] if i >= 1 else 0; p2 = ids[i - 2] if i >= 2 else 0
    order, head = divmod(j, 4)
    a = p1 if order == 0 else ((p2 * 8209 + p1) & 0xFFFF)
    return calc_lba((a * 40503 + head * 0x9E37 + order * 0x1234) & 0xFFFF, cur)


def fp16_to_f32(h: int) -> np.float32:
    exp, man, sign = (h >> 10) & 31, h & 1023, h >> 15
    if exp in (0, 31):
        return np.float32(0.0)
    bits = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13)
    return np.frombuffer(struct.pack("<I", bits), dtype="<f4")[0]


def engram_oracle(sectors: list[bytes], entries: list[int], proj: bytes) -> dict:
    """Dequantize 8 rows -> 512 floats -> quantize (t64_quantize_act) -> 512x512 INT4 GEMV (t64_gemv_i4_q6) -> CRC32."""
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
    """case -> {'m': bytes, 'i': bytes} from X5TR lines (ordered by i)."""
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


def analyze_trace(events: list[dict], t_end: int, step: int, sd_case: bool, tps: int) -> dict:
    """Invariant checks and per-engine busy/idle for one traced decode token. `events` are merged and tick-relative."""
    errors: list[str] = []
    by = lambda name: [e for e in events if e["type"] == name]
    # 1. PI DMA in flight: at most one; a COMPLETE with no preceding ISSUE means the DMA was issued before the window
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
        if state[id(beg)] != 0 or any(e["type"] == "PI_ISSUE" and beg["t"] <= e["t"] <= end["t"] for e in events):
            errors.append(f"SD read {beg['arg']} overlaps a PI DMA (t={beg['t']}..{end['t']})")
    # 3. slot overwrite only after the owner's last pass ended
    pass_end = {e["arg"]: e["t"] for e in by("PASS_END")}
    window_loads = {pass_load(p, step)[0] for p in range(12)}
    for e in by("PI_ISSUE"):
        k = e["arg"]; owner = k - 3
        if owner in window_loads:
            last = max(p for p in range(12) if pass_load(p, step) == (owner, True))
            if last not in pass_end or pass_end[last] > e["t"]:
                errors.append(f"load {k} issued at t={e['t']} before load {owner} finished its last pass (pass {last})")
    # 4. no read of a slot before its fence (READY)
    ready = {e["arg"] & 1023: e["t"] for e in by("SLOT") if (e["arg"] >> 12) == 3}
    loaded = {e["arg"] & 1023: e["t"] for e in by("SLOT") if (e["arg"] >> 12) == 2}
    # a load made READY before the window (polled ring: the previous step's poll completes + invalidates it) has no in-window
    # SLOT or PI event; accept it only if its fence ended in the window before the pass (the fence re-checks completion)
    slot_seen = {e["arg"] & 1023 for e in by("SLOT")}
    window_dma = {e["arg"] for e in events if e["type"] in ("PI_ISSUE", "PI_COMPLETE")}
    fence_end: dict[int, int] = {}
    for e in by("FENCE_END"): fence_end.setdefault(e["arg"], e["t"])
    for e in by("PASS_BEG"):
        load = pass_load(e["arg"], step)[0]
        if (load not in slot_seen and load not in window_dma and (load & 0xFFFF) in fence_end
                and fence_end[load & 0xFFFF] <= e["t"]):
            continue
        if load not in ready or ready[load] > e["t"]:
            errors.append(f"pass {e['arg']} began before load {load} was fenced/READY")
        elif load in loaded and loaded[load] > ready[load]:
            errors.append(f"load {load} marked READY before its DMA completion was observed")
    for load, t in ready.items():
        if load in loaded and loaded[load] > t:
            errors.append(f"load {load} READY at {t} precedes LOADED at {loaded[load]}")
    # 5. Engram rows ready before layer-pass 1
    pb = {e["arg"]: e["t"] for e in by("PASS_BEG")}; pe = {e["arg"]: e["t"] for e in by("PASS_END")}
    if sd_case:
        eb, ee = by("ENGRAM_BEG"), by("ENGRAM_END")
        job_end = [e["t"] for e in by("SD_JOB_END")]
        if len(eb) != 1 or len(ee) != 1: errors.append(f"expected one Engram stand-in, saw {len(eb)}/{len(ee)}")
        elif not job_end or max(job_end) > eb[0]["t"]: errors.append("Engram rows not read before the stand-in started")
        elif 0 not in pe or pe[0] > eb[0]["t"]: errors.append("Engram stand-in started before layer-pass 0 ended")
        elif 1 not in pb or ee[0]["t"] > pb[1]: errors.append("Engram stand-in not finished before layer-pass 1 began")
        if len(job_end) != 1: errors.append(f"expected one SD job in the decoded token, saw {len(job_end)}")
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


def to_chrome(events: list[dict], case: str, tps: int, step: int) -> dict:
    us = lambda t: t * 1e6 / tps
    out = [{"ph": "M", "pid": 1, "name": "process_name", "args": {"name": f"x5v4 {case}"}}]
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
        elif t in ("SD_DEADLINE_HIT", "TOKEN_BEG", "TOKEN_END", "SD_ASYNC_ISSUE", "SD_ASYNC_READY"): I(e, TID["CPU"], t, "mark")
    for b, e in pair_intervals(events, "ISR_ENTER", "ISR_EXIT"): X(b, e, TID["ISR"], "PI ISR", "isr")
    for b, e in pair_intervals(events, "RSP_SUBMIT", "RSP_WAIT_END", key=lambda e: e["arg"]):
        X(b, e, TID["RSP"], f"RSP {RSP_KINDS.get(b['arg'] >> 12, '?')} #{b['arg'] & 4095}", "rsp")
    for b, e in pair_intervals(events, "RSP_WAIT_BEG", "RSP_WAIT_END", key=lambda e: e["arg"]):
        X(b, e, TID["CPU"], "wait RSP", "cpu_wait")
    for b, e in pair_intervals(events, "SD_READ_BEG", "SD_READ_END", key=lambda e: e["arg"]): X(b, e, TID["SD"], f"SD read {b['arg']}", "sd")
    for b, e in pair_intervals(events, "SD_JOB_BEG", "SD_JOB_END"): X(b, e, TID["CPU"], "SD job", "sd_job")
    for b, e in pair_intervals(events, "SD_PI_WAIT_BEG", "SD_PI_WAIT_END"): X(b, e, TID["CPU"], "wait PI idle (SD)", "cpu_wait")
    for b, e in pair_intervals(events, "FENCE_BEG", "FENCE_END", key=lambda e: e["arg"]): X(b, e, TID["CPU"], f"fence load {b['arg']}", "cpu_wait")
    for b, e in pair_intervals(events, "STAGE_BEG", "STAGE_END", key=lambda e: e["arg"]):
        X(b, e, TID["CPU"], f"stage {STAGES[b['arg']] if b['arg'] < len(STAGES) else b['arg']}", "stage")
    for b, e in pair_intervals(events, "CACHE_BEG", "CACHE_END", key=lambda e: e["arg"]): X(b, e, TID["CPU"], f"cache {CACHE_KINDS.get(b['arg'], b['arg'])}", "cache")
    for b, e in pair_intervals(events, "ENGRAM_BEG", "ENGRAM_END"): X(b, e, TID["CPU"], "Engram stand-in", "engram")
    for b, e in pair_intervals(events, "PASS_BEG", "PASS_END", key=lambda e: e["arg"]):
        load, last = pass_load(b["arg"], step)
        X(b, e, TID["CPU"], f"layer-pass {b['arg']} (load {load})", "pass", {"load": load, "last_pass": last})
    return {"traceEvents": out, "displayTimeUnit": "ms"}


def to_csv(events: list[dict]) -> str:
    rows = ["t_ticks,engine_src,type,arg,detail"]
    for e in events:
        detail = ""
        if e["type"] == "SLOT": detail = f"slot={(e['arg'] >> 10) & 3} state={SLOT_STATES.get(e['arg'] >> 12, '?')} load={e['arg'] & 1023}"
        elif e["type"].startswith("STAGE"): detail = STAGES[e["arg"]] if e["arg"] < len(STAGES) else str(e["arg"])
        elif e["type"] == "RSP_SUBMIT": detail = f"{RSP_KINDS.get(e['arg'] >> 12, '?')}#{e['arg'] & 4095}"
        elif e["type"].startswith("CACHE"): detail = CACHE_KINDS.get(e["arg"], str(e["arg"]))
        rows.append(f"{e['t']},{'isr' if e['src'] else 'main'},{e['type']},{e['arg']},{detail}")
    return "\n".join(rows) + "\n"


# ---------------------------------------------------------------- SRAM telemetry contract
def validate_capture(manifest: dict, log: str, usb: str | None = None, proj: bytes | None = None,
                     prompt_ids: list[int] | None = None, out_dir: Path | None = None) -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    extras: dict = {"cases": {}, "stubs": []}
    if manifest.get("schema") != "tensor64-x5v4-build-v1":
        errors.append("wrong manifest schema")
    cases, stubs = manifest.get("case_ids", []), set(manifest.get("stub_cases", []))
    status_ok = "STATUS,heldout_x5_v4,passed_with_async_stub_failure" if stubs else "STATUS,heldout_x5_v4,passed"
    if status_ok not in log or "X5V4_DONE,1" not in log:
        errors.append(f"missing status/done marker ({status_ok})")
    if "T64HW,TRUNCATED" in log: errors.append("telemetry is truncated")
    for line in log.splitlines():
        if ("ERROR," in line or "CRASH" in line) and not any(line.startswith(f"{STUB_ERROR},case={c},") for c in stubs):
            errors.append("capture contains error/crash: " + line[:160])
    limit = int(manifest.get("rdram_limit_bytes", 0))
    expected = manifest.get("expected", {})
    tok = {r["case"]: r for r in records(log, "T64BENCH,E2E_TOK,") if r.get("rep") == "0" and r.get("i") == "0"}
    io = {r["case"]: r for r in records(log, "T64BENCH,X5_CASE_IO,") if r.get("rep") == "0"}
    trc = {r["case"]: r for r in records(log, "T64BENCH,X5_TRACE,") if r.get("rep") == "0"}
    sdr = {r["case"]: r for r in records(log, "T64BENCH,X5_SD,") if r.get("rep") == "0"}
    stub_rows = {r["case"]: r for r in records(log, "T64BENCH,X5V4_ASYNC_STUB,")}
    traces = parse_trace_usb(usb) if usb is not None else {}
    sectors_usb: dict[tuple[str, int], dict[int, bytes]] = {}
    if usb is not None:
        for line in usb.splitlines():
            if line.startswith("X5SEC,"):
                f = dict(FIELDS.findall(line))
                try: sectors_usb.setdefault((f["case"], int(f["j"])), {})[int(f["half"])] = bytes.fromhex(f["hex"])
                except (KeyError, ValueError): errors.append("malformed X5SEC line")
    ids = prompt_ids
    tps = None
    for case in cases:
        info: dict = {}
        extras["cases"][case] = info
        if case in stubs:
            if case not in stub_rows: errors.append(f"{case}: missing documented stub failure record")
            else: extras["stubs"].append({"case": case, "reason": stub_rows[case].get("reason"), "evidence": stub_rows[case].get("evidence")})
            if case in tok: errors.append(f"{case}: stub case unexpectedly produced a token")
            continue
        row, exp = tok.get(case), expected.get(case)
        if row is None: errors.append(f"{case}: missing E2E_TOK"); continue
        if exp is None: errors.append(f"unexpected case {case}"); continue
        if int(row.get("id", "-1")) != int(exp["token_id"]): errors.append(f"{case}: wrong token id")
        if row.get("crc", "").lower() != str(exp["logits_crc32"]).lower(): errors.append(f"{case}: wrong logits CRC")
        r = io.get(case)
        if r is None: errors.append(f"{case}: missing X5_CASE_IO"); continue
        tps = int(r.get("ticks_per_sec", "46875000"))
        for field in ("kernel_cache_ticks", "pre_dma_cache_ticks", "post_fence_cache_ticks"):
            if int(r.get(field, "-1")) < 0: errors.append(f"{case}: missing or invalid {field}")
        for field, value in manifest.get("plan", {}).get(case, {}).items():
            if r.get(field) != str(value): errors.append(f"{case}: {field}={r.get(field)} expected {value}")
        if int(r.get("max_dma_in_flight", "0")) != 1: errors.append(f"{case}: max_dma_in_flight != 1")
        peak = int(r.get("rdram_highwater_bytes", "0"))
        if peak >= limit: errors.append(f"{case}: RDRAM high-water {peak} exceeds limit {limit}")
        if int(r.get("window_prints", "-1")) != 0: errors.append(f"{case}: output occurred in a timed window")
        info.update(ms_per_decoded_token=1000.0 * int(row["ticks"]) / tps, compute_ms=1000.0 * int(row["compute_ticks"]) / tps,
                    rdram_highwater_bytes=peak, pi_wait_ms=1000.0 * int(r["pi_wait_ticks"]) / tps,
                    isr_issued=int(r["isr_issued"]), poll_issued=int(r["poll_issued"]), isr_stale=int(r["isr_stale"]))
        t = trc.get(case)
        if t is None: errors.append(f"{case}: missing X5_TRACE"); continue
        traced = case != manifest.get("notrace_case")
        if traced and usb is not None:
            raw = traces.get(case, {})
            tm = decode_events(raw.get("m", b""), int(t["t0"])); ti = decode_events(raw.get("i", b""), int(t["t0"]))
            if len(tm) != int(t["main_events"]) or len(ti) != int(t["isr_events"]):
                errors.append(f"{case}: USB trace has {len(tm)}/{len(ti)} events, SRAM says {t['main_events']}/{t['isr_events']}")
            if int(t["dropped"]) != 0: errors.append(f"{case}: trace buffer dropped {t['dropped']} events")
            if f"{zlib.crc32(raw.get('m', b'')) & 0xFFFFFFFF:08x}" != t["crc_main"].lower() or f"{zlib.crc32(raw.get('i', b'')) & 0xFFFFFFFF:08x}" != t["crc_isr"].lower():
                errors.append(f"{case}: USB trace CRC differs from the SRAM record")
            ev = merge(tm, ti)
            t_end = (int(t["t1"]) - int(t["t0"])) & 0xFFFFFFFF
            if ev and (ev[0]["type"] != "TOKEN_BEG" or ev[-1]["type"] != "TOKEN_END"): errors.append(f"{case}: trace does not start/end at the token window")
            a = analyze_trace(ev, t_end, PROMPT_LEN - 1, case in manifest.get("sd_cases", []), tps)
            errors.extend(f"{case}: {e}" for e in a.pop("errors"))
            info["trace"] = a
            if out_dir is not None:
                (out_dir / "trace").mkdir(parents=True, exist_ok=True)
                (out_dir / "trace" / f"{case}.json").write_text(json.dumps(to_chrome(ev, case, tps, PROMPT_LEN - 1)) + "\n")
                (out_dir / "trace" / f"{case}.csv").write_text(to_csv(ev))
        elif traced and usb is None:
            errors.append(f"{case}: USB trace log not supplied")
        if case in manifest.get("sd_cases", []):
            s = sdr.get(case)
            if s is None: errors.append(f"{case}: missing X5_SD"); continue
            sd = {k: s[k] for k in s}
            reads = [int(x) for x in s["read_ticks"].split(":")]
            info["sd"] = {"read_ms": [1000.0 * x / tps for x in reads], "read_p50_ms": 1000.0 * median(reads) / tps,
                          "job_ms": 1000.0 * int(s["job_ticks"]) / tps, "sd_pi_wait_ms": 1000.0 * int(s["sd_pi_wait_ticks"]) / tps,
                          "deadline_hits": int(s["deadline_hits"]), "forced_jobs": int(s["forced_jobs"]),
                          "job_start_after_token_start_ms": 1000.0 * int(s["job_start_after_token_start_ticks"]) / tps,
                          "engram_ms": 1000.0 * int(s["engram_ticks"]) / tps}
            if s.get("cpu_ref_match") != "1": errors.append(f"{case}: RSP scratch differs from the CPU reference")
            if s.get("reread_match") != "1": errors.append(f"{case}: SD sectors changed between reads")
            if int(s.get("window_prints", "-1")) != 0: errors.append(f"{case}: SD record printed in a window")
            if s["scratch_crc"] != s["cpu_ref_crc"]: errors.append(f"{case}: scratch CRC != CPU reference CRC")
            if ids is not None:
                want = [lookup(ids, PROMPT_LEN - 1, j) for j in range(8)]
                if [int(x) for x in s["lba"].split(":")] != [w[0] for w in want] or [int(x) for x in s["entry"].split(":")] != [w[1] for w in want]:
                    errors.append(f"{case}: logged LBAs differ from the host hash")
            secs = []
            for j in range(8):
                halves = sectors_usb.get((case, j), {})
                if usb is not None and set(halves) != {0, 1}: errors.append(f"{case}: sector {j} dump incomplete"); secs = []; break
                secs.append(halves.get(0, b"") + halves.get(1, b""))
            if secs:
                got = [f"{zlib.crc32(x) & 0xFFFFFFFF:08x}" for x in secs]
                if got != [c.lower() for c in s["sector_crc"].split(":")]: errors.append(f"{case}: sector dump CRC differs from SRAM")
                elif proj is not None:
                    o = engram_oracle(secs, [int(x) for x in s["entry"].split(":")], proj)
                    info["sd"]["host_oracle"] = o
                    if o.get("overflow") or f"{o['crc32']:08x}" != s["scratch_crc"].lower():
                        errors.append(f"{case}: host Engram oracle CRC {o} != device {s['scratch_crc']}")
    unexpected = set(tok) - set(cases)
    if unexpected: errors.append("unexpected cases: " + ",".join(sorted(unexpected)))
    # tracing overhead
    if "p5" in extras["cases"] and "p5_notrace" in extras["cases"]:
        a, b = extras["cases"]["p5"].get("ms_per_decoded_token"), extras["cases"]["p5_notrace"].get("ms_per_decoded_token")
        if a is not None and b is not None:
            extras["trace_overhead_ms"] = a - b
            extras["trace_overhead_target_ms"] = 0.5
            extras["trace_overhead_within_target"] = (a - b) < 0.5
    control = "ring_cr" if "ring_cr" in extras["cases"] else "p5"
    base_ms = extras["cases"].get(control, {}).get("ms_per_decoded_token")
    for c, i in extras["cases"].items():
        if base_ms is not None and "ms_per_decoded_token" in i: i[f"delta_ms_vs_{control}"] = i["ms_per_decoded_token"] - base_ms
    return not errors, errors, extras


def load_prompt_ids(directory: Path) -> list[int] | None:
    try:
        return json.loads((directory / "expected.json").read_text())["prompt_ids"]
    except (OSError, KeyError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", type=Path, help="HIL capture dir (manifest.json, capture/telemetry.sav or telemetry.txt, guest_usb.log)")
    ap.add_argument("--build", type=Path, help="build dir with engram_proj.bin and expected.json (for the Engram oracle)")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    from scripts.verify_grouped_stream_physical import read_crc_checked_payload
    d = a.capture
    manifest = json.loads((d / "manifest.json").read_text())
    sav = d / "capture/telemetry.sav"
    log = read_crc_checked_payload(sav.read_bytes())[0] if sav.exists() else (d / "telemetry.txt").read_text()
    usb = (d / "guest_usb.log").read_text(errors="replace") if (d / "guest_usb.log").exists() else None
    build = a.build or d
    proj = (build / "engram_proj.bin").read_bytes() if (build / "engram_proj.bin").exists() else None
    out = a.output or d
    ok, errors, extras = validate_capture(manifest, log, usb, proj, load_prompt_ids(build), out)
    result = {"schema": "tensor64-x5v4-capture-v1", "passed": ok, "errors": errors, **extras}
    (out / "strict.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
