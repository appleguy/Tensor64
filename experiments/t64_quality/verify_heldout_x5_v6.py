"""Strict offline verifier for the held-out X5 v6 ROMs: SRAM telemetry contract, USB event trace (CRC-bound to the SRAM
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
      24: "ENGRAM_END", 25: "SD_JOB_BEG", 26: "SD_JOB_END", 27: "SD_DEADLINE_HIT", 28: "TOKEN_BEG", 29: "TOKEN_END", 30: "BRAM_COPY_BEG", 31: "BRAM_COPY_END",
      32: "OVL_KEY_ISSUE", 33: "OVL_KEY_DONE", 34: "OVL_SOFTMAX",
      35: "OVL_VAL_ISSUE", 36: "OVL_VAL_DONE", 37: "OVL_FFN_ISSUE",
      38: "OVL_FFN_DONE", 39: "OVL_FFN_CPU_BEG", 40: "OVL_FFN_CPU_END"}
ENAME = {v: k for k, v in EV.items()}
SLOT_STATES = {1: "LOADING", 2: "LOADED", 3: "READY"}
CACHE_KINDS = {1: "writeback", 2: "invalidate", 3: "writeback_invalidate", 4: "fence_invalidate"}
RSP_KINDS = {0: "gemv", 1: "key", 2: "val", 3: "engram"}
TID = {"CPU": 1, "ISR": 2, "RSP": 3, "PI": 4, "SD": 5}
PROMPT_LEN = 128
X5E_START_LBA, X5E_SECTORS = 8192, 524288 - 8192 + 1


def records(log: str, marker: str) -> list[dict[str, str]]:
    return [dict(FIELDS.findall(line)) for line in log.splitlines() if marker in line]


# ---------------------------------------------------------------- Engram oracle (python port of x5v6_engram.h)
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


# ---------------------------------------------------------------- SOL11 real Engram v2 hash / LBA map
REAL_ROWS = (98317, 163841)
REAL_SECTORS = tuple((r + 3) // 4 for r in REAL_ROWS)
REAL_SENTINEL = 8192
REAL_BASE_LBA = 8192
REAL_LAST_LBA = REAL_BASE_LBA + 4 * sum(REAL_SECTORS) - 1       # 270355
REAL_ROW_BYTES = 34


_M64, _M32 = (1 << 64) - 1, (1 << 32) - 1


def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


def engram_v2_hash(n: int, k: int, tokens: list[int], num_rows: int, seed: int = 0) -> int:
    """Copy of experiments/t64_quality/export_engram_v2.py engram_v2_hash (that module imports torch; test_heldout_x5_v6.py
    asserts the two agree on random contexts)."""
    base = _splitmix((seed << 16) ^ (n << 8) ^ k)
    mult = []
    for i in range(n + 1):
        base = _splitmix(base + i)
        mult.append((base & _M32) | 1)
    h = 0
    for j in range(n):
        h ^= (int(tokens[j]) * mult[j]) & _M32
    h = (h ^ (h >> 15)) & _M32
    h = (h * mult[n]) & _M32
    h ^= h >> 13
    return (h & _M32) % num_rows


def real_lookup(ids: list[int], i: int, j: int, rows: tuple[int, int] = REAL_ROWS,
                per_sector: int = 4, sectors: tuple[int, int] | None = None) -> tuple[int, int]:
    """(lba, entry) of table j (order 2 heads 0..3, then order 3) for position i."""
    cur = ids[i]; p1 = ids[i - 1] if i >= 1 else REAL_SENTINEL; p2 = ids[i - 2] if i >= 2 else REAL_SENTINEL
    order, head = divmod(j, 4)
    gram = [p1, cur] if order == 0 else [p2, p1, cur]
    idx = engram_v2_hash(len(gram), head, gram, rows[order])
    if sectors is None:
        sectors = tuple((r + per_sector - 1) // per_sector for r in rows)
    start = REAL_BASE_LBA + (head * sectors[0] if order == 0 else 4 * sectors[0] + head * sectors[1])
    return start + idx // per_sector, idx % per_sector


def expected_sd_lookups(ids: list[int], real: bool, rows: tuple[int, int] = REAL_ROWS, per_sector: int = 4,
                        sectors: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    """Host (lba, entry) for the eight SD lookups of the last prompt position, real Engram v2 or the stand-in hash."""
    pos = PROMPT_LEN - 1
    if real:
        return [real_lookup(ids, pos, j, rows=rows, per_sector=per_sector, sectors=sectors) for j in range(8)]
    return [lookup(ids, pos, j) for j in range(8)]


def run_replay(build: Path, manifest: dict, rows: list[bytes]) -> list[dict]:
    """Run the host replay (shared header + CPU kernels) on the logged 8x34 B rows of the four timed tokens."""
    import subprocess, tempfile
    rp = manifest["replay"]
    exe = Path(rp["exe"]) if Path(rp["exe"]).is_absolute() else build / rp["exe"]
    with tempfile.TemporaryDirectory() as td:
        rows_path = Path(td) / "rows.bin"; rows_path.write_bytes(b"".join(rows))
        argv = [str(exe), str(build / rp["weights"]), str(build / rp["prompts"]), str(build / rp["fused"]),
                str(build / rp["norms"]), str(rows_path)]
        if "moe_experts" in rp:
            argv.append(str(build / rp["moe_experts"]))
        cp = subprocess.run(argv, capture_output=True, text=True)
    if cp.returncode:
        raise RuntimeError(f"host replay exited {cp.returncode}")
    out = []
    for line in cp.stdout.strip().splitlines():
        t = line.split()
        out.append({"id": int(t[0]), "logits_crc": t[1], "x_before_crc": t[2], "k_q6_crc": t[3], "v_q6_crc": t[4],
                    "x_after_crc": t[5], "scales_rewritten": int(t[6])})
    return out


def check_real_engram(case: str, log: str, ids: list[int] | None, manifest: dict, build: Path | None, secs_last: list[bytes],
                      tok_rows: list[dict], eng_tok: list[dict]) -> tuple[list[str], dict]:
    errors: list[str] = []; info: dict = {}
    layout = manifest.get("engram_layout", {}) if manifest else {}
    per_sector = layout.get("per_sector", 4)
    stride = layout.get("stride", layout.get("entry_bytes", 128))
    last_lba = layout.get("last_lba", REAL_LAST_LBA)
    if "rows_o2" in layout and "rows_o3" in layout:
        rows = (int(layout["rows_o2"]), int(layout["rows_o3"]))
    elif "rows_per_table" in layout:
        rows = (int(layout["rows_per_table"][0]), int(layout["rows_per_table"][4]))
    else:
        rows = REAL_ROWS
    sectors = tuple((r + per_sector - 1) // per_sector for r in rows)
    rows_rec = sorted([r for r in records(log, "T64BENCH,X5_ENGRAM_ROWS,") if r.get("case") == case and r.get("rep") == "0"],
                      key=lambda r: int(r.get("j", "0")))
    if len(rows_rec) != 4: return [f"{case}: expected 4 X5_ENGRAM_ROWS records, saw {len(rows_rec)}"], info
    if len(eng_tok) != 4: errors.append(f"{case}: expected 4 X5_ENGRAM_TOK records, saw {len(eng_tok)}")
    row_bytes: list[bytes] = []
    for j, r in enumerate(rows_rec):
        pos = PROMPT_LEN - 4 + j
        hx = r.get("rows", "")
        if len(hx) != 8 * REAL_ROW_BYTES * 2: errors.append(f"{case} tok{j}: rows payload is {len(hx) // 2} B, expected {8 * REAL_ROW_BYTES}"); continue
        row_bytes.append(bytes.fromhex(hx))
        lbas = [int(x) for x in r["lba"].split(":")]
        ents = [int(x) for x in r["entry"].split(":")]
        for l in lbas:
            if not (REAL_BASE_LBA <= l <= last_lba):
                errors.append(f"{case} tok{j}: logged LBA {l} out of range [{REAL_BASE_LBA}, {last_lba}]")
        for e in ents:
            if not (0 <= e < per_sector):
                errors.append(f"{case} tok{j}: logged entry {e} out of range [0, {per_sector - 1}]")
        if ids is None:
            errors.append(f"{case} tok{j}: no prompt ids (expected.json) to recompute the real Engram v2 LBAs")
        else:
            want = [real_lookup(ids, pos, t, rows=rows, per_sector=per_sector, sectors=sectors) for t in range(8)]
            if lbas != [w[0] for w in want] or ents != [w[1] for w in want]:
                errors.append(f"{case} tok{j}: logged LBA/entry differ from the real Engram v2 hash")
            if int(r["pos"]) != pos or int(r["token"]) != ids[pos]: errors.append(f"{case} tok{j}: pos/token differ from the prompt")
    if len(row_bytes) == 4 and len(secs_last) == 8:
        ent = [int(x) for x in rows_rec[3]["entry"].split(":")]
        for t in range(8):
            if secs_last[t][ent[t] * stride:ent[t] * stride + REAL_ROW_BYTES] != row_bytes[3][t * REAL_ROW_BYTES:(t + 1) * REAL_ROW_BYTES]:
                errors.append(f"{case}: logged row {t} differs from the dumped sector bytes")
    if len(row_bytes) == 4 and build is not None and "replay" in manifest:
        try:
            rep = run_replay(build, manifest, row_bytes)
        except (RuntimeError, OSError, ValueError) as exc:
            errors.append(f"{case}: host replay failed: {exc}"); rep = []
        if len(rep) != 4: errors.append(f"{case}: host replay returned {len(rep)} tokens")
        for j, h in enumerate(rep[:4]):
            r = rows_rec[j]
            if j < len(tok_rows):
                t = tok_rows[j]
                if h["id"] != int(t.get("id", "-1")) or h["logits_crc"] != t.get("crc", "").lower():
                    errors.append(f"{case} tok{j}: replay id/logits CRC {h['id']}/{h['logits_crc']} != device {t.get('id')}/{t.get('crc')}")
            for fld in ("x_before_crc", "k_q6_crc", "v_q6_crc", "x_after_crc"):
                if h[fld] != r.get(fld, "").lower(): errors.append(f"{case} tok{j}: replay {fld} {h[fld]} != device {r.get(fld)}")
            if j < len(eng_tok) and h["scales_rewritten"] != int(eng_tok[j].get("scales_rewritten", "-1")):
                errors.append(f"{case} tok{j}: replay scales_rewritten {h['scales_rewritten']} != device {eng_tok[j].get('scales_rewritten')}")
        info["replay"] = rep
    elif len(row_bytes) == 4:
        errors.append(f"{case}: no host replay available (manifest.replay / build dir missing)")
    return errors, info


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


# The ROM reads the SD-wait counter (TICKS_READ) just inside the traced SD_PI_WAIT_BEG/END stamps, and an ISR may run in
# between, so the trace interval may exceed the counter by a few ticks per wait; it may never be shorter.
SD_WAIT_SLACK_TICKS = 2048   # per wait pair, ~44 us at 46.875 MHz


def sd_wait_agrees(counter_ticks: int, trace_ticks: int, pairs: int) -> bool:
    return 0 <= trace_ticks - counter_ticks <= SD_WAIT_SLACK_TICKS * pairs


def union_len(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None: total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_s if cur_e is not None else 0)


def pass_load(p: int, step: int, groups: int = 3, loops: int = 2) -> tuple[int, bool]:
    """Layer-pass p of a step -> (load id, is that layer's last pass). Load k = step*2G + group*2 + layer."""
    g, loop, layer = p // (2 * loops), (p % (2 * loops)) // 2, p % 2
    return step * 2 * groups + g * 2 + layer, loop == loops - 1


def analyze_trace(events: list[dict], t_end: int, step: int, sd_case: bool, tps: int, steady: bool = False,
                  groups: int = 3, loops: int = 2, sd_bram: bool = False) -> dict:
    """Invariant checks and per-engine busy/idle. In steady mode, checks all 4 tokens."""
    errors: list[str] = []
    by = lambda name: [e for e in events if e["type"] == name]
    steps = [step - 3, step - 2, step - 1, step] if steady else [step]
    passes = 2 * groups * loops      # layer-passes per step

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

    # 2. libcart SD is serialized. BRAM SD_READ runs concurrently with weight PI.
    #    Only the issuing register write and 512B BRAM copy require idle PI.
    state = {id(e): n for e, n in zip(events, inflight_at)}
    sd_intervals = pair_intervals(events, "SD_READ_BEG", "SD_READ_END", key=lambda e: e["arg"])
    if not sd_bram:
        for beg, end in sd_intervals:
            if state[id(beg)] != 0 or any(e["type"] == "PI_ISSUE" and beg["t"] <= e["t"] <= end["t"] for e in events):
                errors.append(f"SD read {beg['arg']} overlaps a PI DMA (t={beg['t']}..{end['t']})")
    else:
        # Marks begin after the raw SD_READ register write (in a PI gap); end after DMA copy.
        copy_intervals = pair_intervals(events, "BRAM_COPY_BEG", "BRAM_COPY_END", key=lambda e: e["arg"])
        if len(copy_intervals) != len(sd_intervals):
            errors.append(f"BRAM copy/read mismatch: {len(copy_intervals)}/{len(sd_intervals)}")
        for beg, end in copy_intervals:
            if state[id(beg)] != 0 or any(e["type"] == "PI_ISSUE" and beg["t"] <= e["t"] <= end["t"] for e in events):
                errors.append(f"BRAM copy {beg['arg']} collides with weight DMA")
            if any(a["t"] < end["t"] and b["t"] > beg["t"]
                   for a,b in copy_intervals if a is not beg):
                errors.append(f"overlapping BRAM copies at t={beg['t']}")
        for beg,end in sd_intervals:
            if state[id(beg)] != 0:
                errors.append(f"BRAM command issue {beg['arg']} happened during a weight DMA")

    # 3. slot overwrite only after the owner's last pass ended
    # Find all loads whose last pass occurs in any timed step
    timed_last_passes: dict[int, tuple[int, int]] = {}  # load -> (step, pass_idx)
    for s in steps:
        for p in range(passes):
            load, is_last = pass_load(p, s, groups, loops)
            if is_last:
                timed_last_passes[load] = (s, p)

    pass_end: dict[tuple[int, int], int] = {}
    current_token_idx = 0
    for e in events:
        if e["type"] == "TOKEN_BEG":
            current_token_idx = e["arg"]
        elif e["type"] == "PASS_END":
            s = steps[current_token_idx] if current_token_idx < len(steps) else steps[-1]
            pass_end[(s, e["arg"])] = e["t"]

    for e in by("PI_ISSUE"):
        k = e["arg"]
        owner = k - 3
        if owner in timed_last_passes:
            s, last_p = timed_last_passes[owner]
            if (s, last_p) not in pass_end or pass_end[(s, last_p)] > e["t"]:
                errors.append(f"load {k} issued at t={e['t']} before load {owner} finished its last pass (pass {last_p})")

    # 4. no read of a slot before its fence (READY)
    ready = {}
    loaded = {}
    for e in by("SLOT"):
        st = e["arg"] >> 12
        ld = e["arg"] & 1023
        if st == 3: ready[ld] = e["t"]
        elif st == 2: loaded[ld] = e["t"]

    slot_seen = {e["arg"] & 1023 for e in by("SLOT")}
    window_dma = {e["arg"] for e in events if e["type"] in ("PI_ISSUE", "PI_COMPLETE")}
    fence_end: dict[int, int] = {}
    for e in by("FENCE_END"): fence_end.setdefault(e["arg"], e["t"])

    pass_beg_events = by("PASS_BEG")
    for idx, pb in enumerate(pass_beg_events):
        tok_idx = min(idx // passes, len(steps) - 1) if steady else 0
        step_val = steps[tok_idx]
        p = pb["arg"]
        load = pass_load(p, step_val, groups, loops)[0]
        load_10b = load & 1023
        if (load_10b not in slot_seen and load not in window_dma and (load & 0xFFFF) in fence_end
                and fence_end[load & 0xFFFF] <= pb["t"]):
            continue
        if load_10b not in ready or ready[load_10b] > pb["t"]:
            errors.append(f"pass {p} began before load {load} was fenced/READY")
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
        if not sd_bram and len(job_end) != expected_eng:
            errors.append(f"expected {expected_eng} SD job(s), saw {len(job_end)}")
        for tok_i in range(len(eb)):
            if not sd_bram and tok_i < len(job_end) and job_end[tok_i] > eb[tok_i]["t"]:
                errors.append(f"token {tok_i}: Engram rows not read before the stand-in started")
            pass1_begs = [pb["t"] for idx, pb in enumerate(pass_beg_events)
                          if (idx // passes if steady else 0) == tok_i and pb["arg"] == 1]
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


def to_chrome(events: list[dict], case: str, tps: int, step: int, steady: bool = False, groups: int = 3, loops: int = 2) -> dict:
    us = lambda t: t * 1e6 / tps
    out = [{"ph": "M", "pid": 1, "name": "process_name", "args": {"name": f"x5v6 {case}"}}]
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
    for b, e in pair_intervals(events, "TOKEN_BEG", "TOKEN_END", key=lambda e: e["arg"]):
        X(b, e, TID["CPU"], f"Token {b['arg']} Window", "token", {"token_index": b["arg"]})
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
    steps = [step - 3, step - 2, step - 1, step] if steady else [step]
    pass_events = pair_intervals(events, "PASS_BEG", "PASS_END", key=lambda e: e["arg"])
    for idx, (b, e) in enumerate(pass_events):
        tok_idx = min(idx // (2 * groups * loops), len(steps) - 1) if steady else 0
        s_val = steps[tok_idx]
        load, last = pass_load(b["arg"], s_val, groups, loops)
        X(b, e, TID["CPU"], f"layer-pass {b['arg']} (load {load})", "pass", {"load": load, "last_pass": last, "step": s_val})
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
def check_bram_telemetry(case: str, rows: list[dict[str,str]], totals: list[dict[str,str]],
                         manifest: dict) -> list[str]:
    """Fail-closed BRAM delivery and independent re-read contract."""
    errors: list[str] = []
    if len(rows) != 4: errors.append(f"{case}: BRAM telemetry needs 4 tokens, got {len(rows)}")
    for j,r in enumerate(rows):
        if r.get("j") != str(j): errors.append(f"{case}: wrong BRAM token index {r.get('j')}")
        if int(r.get("issued","-1")) != 8:
            errors.append(f"{case}: token {j} missing BRAM issues")
        for field in ("deadline_busy","copy_ticks","exposed_wait_ticks"):
            if int(r.get(field,"-1")) < 0: errors.append(f"{case}: token {j} missing {field}")
        if r.get("integrity") != "1": errors.append(f"{case}: token {j} integrity not verified")
    if len(totals) != 1: errors.append(f"{case}: expected one BRAM totals record")
    else:
        r=totals[0]
        expected_reads=(int(manifest.get("context_tokens",128))-1)*8
        for k in ("issued","copied","reread_ok"):
            if int(r.get(k,"-1")) != expected_reads:
                errors.append(f"{case}: {k}={r.get(k)} expected {expected_reads}")
        if r.get("reread_fail") != "0": errors.append(f"{case}: BRAM re-read failures")
    if not manifest.get("sd_bram_schedule") or manifest["sd_bram_schedule"].get("consumer") != "next token pass1":
        errors.append(f"{case}: missing BRAM schedule receipt")
    return errors


def validate_capture(manifest: dict, log: str, usb: str | None = None, proj: bytes | None = None,
                     prompt_ids: list[int] | None = None, out_dir: Path | None = None,
                     build: Path | None = None) -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    extras: dict = {"cases": {}}
    real = manifest.get("engram") == "real"
    extras["engram"] = "real" if real else "standin"
    layout = manifest.get("engram_layout", {}) if manifest else {}
    per_sector = layout.get("per_sector", 4)
    last_lba = layout.get("last_lba", REAL_LAST_LBA)
    if "rows_o2" in layout and "rows_o3" in layout:
        rows = (int(layout["rows_o2"]), int(layout["rows_o3"]))
    elif "rows_per_table" in layout:
        rows = (int(layout["rows_per_table"][0]), int(layout["rows_per_table"][4]))
    else:
        rows = REAL_ROWS
    sectors = tuple((r + per_sector - 1) // per_sector for r in rows)
    if manifest.get("schema") != "tensor64-x5v6-build-v1":
        errors.append("wrong manifest schema")
    cases = manifest.get("case_ids", [])
    if "STATUS,heldout_x5_v6,passed" not in log or "X5V6_DONE,1" not in log:
        errors.append("missing status/done marker (STATUS,heldout_x5_v6,passed)")
    if "T64HW,TRUNCATED" in log:
        errors.append("telemetry is truncated")
    for line in log.splitlines():
        if "ERROR," in line or "CRASH" in line:
            errors.append("capture contains error/crash: " + line[:160])
    limit = int(manifest.get("rdram_limit_bytes", 0))
    groups, loops = int(manifest.get("groups", 3)), int(manifest.get("loops_per_group", 2))
    expected = manifest.get("expected", {})

    all_tok_rows = records(log, "T64BENCH,E2E_TOK,")
    steady_rows = {r["case"]: r for r in records(log, "T64BENCH,STEADY,") if r.get("rep") == "0"}
    io = {r["case"]: r for r in records(log, "T64BENCH,X5_CASE_IO,") if r.get("rep") == "0"}
    trc = {r["case"]: r for r in records(log, "T64BENCH,X5_TRACE,") if r.get("rep") == "0"}
    sdr_all = records(log, "T64BENCH,X5_SD,")
    sd_tok_all = records(log, "T64BENCH,X5_SD_TOK,")
    bram_tok_all = records(log, "T64BENCH,X5_SD_BRAM,")
    bram_total_all = records(log, "T64BENCH,X5_SD_BRAM_TOTAL,")
    traces = parse_trace_usb(usb) if usb is not None else {}
    sectors_usb: dict[tuple[str, int], dict[int, bytes]] = {}
    if usb is not None:
        for line in usb.splitlines():
            if line.startswith("X5SEC,"):
                f = dict(FIELDS.findall(line))
                try: sectors_usb.setdefault((f["case"], int(f["j"])), {})[int(f["half"])] = bytes.fromhex(f["hex"])
                except (KeyError, ValueError): errors.append("malformed X5SEC line")
    ids = prompt_ids

    for case in cases:
        info: dict = {}
        extras["cases"][case] = info
        is_steady = case in manifest.get("steady_cases", []) or case.endswith("_steady")
        sd_bram = case == "p5_sd8_bram_steady"
        exp_list = expected.get(case, [])
        real_sd = real and case in manifest.get("sd_cases", [])      # card-dependent: judged by the host replay
        if not exp_list and not real_sd:
            errors.append(f"unexpected case {case}"); continue

        case_tok_rows = [r for r in all_tok_rows if r.get("case") == case and r.get("rep") == "0"]
        case_tok_rows.sort(key=lambda r: int(r.get("i", "0")))

        if is_steady:
            if len(exp_list) != 4 and not real_sd:
                errors.append(f"{case}: manifest has {len(exp_list)} expected tokens, steady needs 4")
            if len(case_tok_rows) != 4:
                errors.append(f"{case}: expected 4 E2E_TOK records, saw {len(case_tok_rows)}")
            for j, exp in enumerate(exp_list if not real_sd else []):
                if j >= len(case_tok_rows): break
                row = case_tok_rows[j]
                if int(row.get("id", "-1")) != int(exp["token_id"]):
                    errors.append(f"{case} tok{j}: wrong token id (saw {row.get('id')}, exp {exp['token_id']})")
                if row.get("crc", "").lower() != str(exp["logits_crc32"]).lower():
                    errors.append(f"{case} tok{j}: wrong logits CRC (saw {row.get('crc')}, exp {exp['logits_crc32']})")
            st_row = steady_rows.get(case)
            if not st_row:
                errors.append(f"{case}: missing STEADY record")
            else:
                for req_f in ("tok0_ms", "tok1_ms", "tok2_ms", "tok3_ms", "steady_ms", "period0_ms", "period1_ms", "period2_ms", "gap_max_ms"):
                    if req_f not in st_row:
                        errors.append(f"{case}: missing {req_f} in STEADY record")
                info["steady"] = {
                    "tok0_ms": float(st_row.get("tok0_ms", 0.0)),
                    "tok1_ms": float(st_row.get("tok1_ms", 0.0)),
                    "tok2_ms": float(st_row.get("tok2_ms", 0.0)),
                    "tok3_ms": float(st_row.get("tok3_ms", 0.0)),
                    "steady_ms": float(st_row.get("steady_ms", 0.0)),
                    "period0_ms": float(st_row.get("period0_ms", 0.0)),
                    "period1_ms": float(st_row.get("period1_ms", 0.0)),
                    "period2_ms": float(st_row.get("period2_ms", 0.0)),
                    "gap_max_ms": float(st_row.get("gap_max_ms", 0.0)),
                }
        else:
            if len(case_tok_rows) != 1:
                errors.append(f"{case}: expected 1 E2E_TOK record, saw {len(case_tok_rows)}")
            if not case_tok_rows: continue
            row, exp = case_tok_rows[0], exp_list[0]
            if int(row.get("id", "-1")) != int(exp["token_id"]):
                errors.append(f"{case}: wrong token id")
            if row.get("crc", "").lower() != str(exp["logits_crc32"]).lower():
                errors.append(f"{case}: wrong logits CRC")

        r = io.get(case)
        if r is None: errors.append(f"{case}: missing X5_CASE_IO"); continue
        if "ticks_per_sec" not in r:
            errors.append(f"{case}: missing ticks_per_sec")
            tps = 46_875_000
        else:
            tps = int(r["ticks_per_sec"])

        for field in ("kernel_cache_ticks", "pre_dma_cache_ticks", "post_fence_cache_ticks"):
            if int(r.get(field, "-1")) < 0: errors.append(f"{case}: missing or invalid {field}")
        for field, value in manifest.get("plan", {}).get(case, {}).items():
            if r.get(field) != str(value): errors.append(f"{case}: {field}={r.get(field)} expected {value}")
        if int(r.get("max_dma_in_flight", "0")) != 1: errors.append(f"{case}: max_dma_in_flight != 1")
        peak = int(r.get("rdram_highwater_bytes", "0"))
        if peak >= limit: errors.append(f"{case}: RDRAM high-water {peak} exceeds limit {limit}")
        strict_limit = int(manifest.get("rdram_strict_bytes", 0))
        info["rdram_over_strict_bytes"] = max(peak - strict_limit, 0) if strict_limit else None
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
            a = analyze_trace(ev, t_end, PROMPT_LEN - 1, case in manifest.get("sd_cases", []), tps, steady=is_steady,
                              groups=groups, loops=loops, sd_bram=sd_bram)
            errors.extend(f"{case}: {e}" for e in a.pop("errors"))
            info["trace"] = a
            if out_dir is not None:
                (out_dir / "trace").mkdir(parents=True, exist_ok=True)
                (out_dir / "trace" / f"{case}.json").write_text(json.dumps(to_chrome(ev, case, tps, PROMPT_LEN - 1, steady=is_steady, groups=groups, loops=loops)) + "\n")
                (out_dir / "trace" / f"{case}.csv").write_text(to_csv(ev))
        else:
            errors.append(f"{case}: USB trace log not supplied")

        if case in manifest.get("sd_cases", []):
            case_sd_rows = [s for s in sdr_all if s.get("case") == case and s.get("rep") == "0"]
            if not case_sd_rows:
                errors.append(f"{case}: missing X5_SD")
            else:
                s = case_sd_rows[-1]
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
                lbas = [int(x) for x in s["lba"].split(":")]
                entries = [int(x) for x in s["entry"].split(":")]
                if real:
                    for l in lbas:
                        if not (REAL_BASE_LBA <= l <= last_lba):
                            errors.append(f"{case}: logged LBA {l} out of range [{REAL_BASE_LBA}, {last_lba}]")
                    for e in entries:
                        if not (0 <= e < per_sector):
                            errors.append(f"{case}: logged entry {e} out of range [0, {per_sector - 1}]")
                if ids is not None:
                    want = expected_sd_lookups(ids, real, rows, per_sector, sectors)
                    if lbas != [w[0] for w in want] or entries != [w[1] for w in want]:
                        errors.append(f"{case}: logged LBAs differ from the host hash")
                secs = []
                for j in range(8):
                    halves = sectors_usb.get((case, j), {})
                    if usb is not None and set(halves) != {0, 1}: errors.append(f"{case}: sector {j} dump incomplete"); secs = []; break
                    secs.append(halves.get(0, b"") + halves.get(1, b""))
                if secs:
                    got = [f"{zlib.crc32(x) & 0xFFFFFFFF:08x}" for x in secs]
                    if got != [c.lower() for c in s["sector_crc"].split(":")]: errors.append(f"{case}: sector dump CRC differs from SRAM")
                    elif real:
                        eng_tok = sorted([r for r in records(log, "T64BENCH,X5_ENGRAM_TOK,") if r.get("case") == case and r.get("rep") == "0"],
                                         key=lambda r: int(r.get("j", "0")))
                        e2, rinfo = check_real_engram(case, log, ids, manifest, build, secs, case_tok_rows, eng_tok)
                        errors.extend(e2); info["sd"]["real"] = rinfo
                    elif proj is not None:
                        o = engram_oracle(secs, [int(x) for x in s["entry"].split(":")], proj)
                        info["sd"]["host_oracle"] = o
                        if o.get("overflow") or f"{o['crc32']:08x}" != s["scratch_crc"].lower():
                            errors.append(f"{case}: host Engram oracle CRC {o} != device {s['scratch_crc']}")

            et = sorted([r for r in records(log, "T64BENCH,X5_ENGRAM_TOK,") if r.get("case") == case and r.get("rep") == "0"],
                        key=lambda r: int(r.get("j", "0")))
            if (real or et) and len(et) != (4 if is_steady else 1):   # flag-0 captures predating X5_ENGRAM_TOK still verify
                errors.append(f"{case}: expected {4 if is_steady else 1} X5_ENGRAM_TOK records, saw {len(et)}")
            info["engram_tok"] = [{k: (int(r[k]) if k in r and k != "engram" else r.get(k)) for k in
                                   ("decode_ticks", "quant_ticks", "gemv_ticks", "epilogue_ticks", "engram_ticks", "scales_rewritten")}
                                  for r in et]
            if is_steady:
                tok_sd_rows = [r for r in sd_tok_all if r.get("case") == case and r.get("rep") == "0"]
                tok_sd_rows.sort(key=lambda r: int(r.get("j", "0")))
                if len(tok_sd_rows) != 4:
                    errors.append(f"{case}: expected 4 X5_SD_TOK records, saw {len(tok_sd_rows)}")
                else:
                    info["steady_sd"] = {
                        "tokens": [
                            {
                                "j": int(r["j"]),
                                "job_ms": 1000.0 * int(r["job_ticks"]) / tps,
                                "sd_pi_wait_ms": 1000.0 * int(r["sd_pi_wait_ticks"]) / tps,
                                "deadline_hits": int(r["deadline_hits"]),
                                "forced_jobs": int(r["forced_jobs"]),
                                "job_reason": int(r["job_reason"]),
                                "job_start_after_token_start_ms": 1000.0 * int(r["job_start_after_token_start_ticks"]) / tps,
                            }
                            for r in tok_sd_rows
                        ]
                    }
                    if usb is not None and "trace" in info and not sd_bram:
                        # Cross-check trace SD events vs X5_SD_TOK
                        for j in range(4):
                            t_beg = next((e["t"] for e in ev if e["type"] == "TOKEN_BEG" and e["arg"] == j), None)
                            t_end_j = next((e["t"] for e in ev if e["type"] == "TOKEN_END" and e["arg"] == j), None)
                            if t_beg is not None and t_end_j is not None:
                                tok_evs = [e for e in ev if t_beg <= e["t"] <= t_end_j]
                                trace_hits = sum(1 for e in tok_evs if e["type"] == "SD_DEADLINE_HIT")
                                trace_reasons = [e["arg"] for e in tok_evs if e["type"] == "SD_JOB_BEG"]
                                trace_waits = pair_intervals(tok_evs, "SD_PI_WAIT_BEG", "SD_PI_WAIT_END")
                                trace_wait_ticks = sum(e["t"] - b["t"] for b, e in trace_waits)
                                rec = tok_sd_rows[j]
                                if int(rec["deadline_hits"]) != trace_hits:
                                    errors.append(f"{case} tok{j}: X5_SD_TOK deadline_hits={rec['deadline_hits']} differs from trace={trace_hits}")
                                if trace_reasons and int(rec["job_reason"]) != trace_reasons[0]:
                                    errors.append(f"{case} tok{j}: X5_SD_TOK job_reason={rec['job_reason']} differs from trace={trace_reasons[0]}")
                                if not sd_wait_agrees(int(rec["sd_pi_wait_ticks"]), trace_wait_ticks, len(trace_waits)):
                                    errors.append(f"{case} tok{j}: X5_SD_TOK sd_pi_wait_ticks={rec['sd_pi_wait_ticks']} differs from trace={trace_wait_ticks}")

    if "p5_sd8_bram_steady" in cases:
        case = "p5_sd8_bram_steady"
        rows = sorted((r for r in bram_tok_all if r.get("case")==case and r.get("rep")=="0"),
                      key=lambda r:int(r.get("j","-1")))
        totals = [r for r in bram_total_all if r.get("case")==case and r.get("rep")=="0"]
        errors.extend(check_bram_telemetry(case,rows,totals,manifest))

    unexpected = {r.get("case") for r in all_tok_rows} - set(cases)
    if unexpected: errors.append("unexpected cases: " + ",".join(sorted(map(str, unexpected))))
    if "p5" in extras["cases"]:
        p5_ms = extras["cases"]["p5"].get("ms_per_decoded_token", 0.0)
        extras["delta_ms_vs_p5"] = {c: extras["cases"][c].get("ms_per_decoded_token", 0.0) - p5_ms for c in cases if c in extras["cases"]}
    return len(errors) == 0, errors, extras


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
    ok, errors, extras = validate_capture(manifest, log, usb, proj, load_prompt_ids(build), out, build)
    result = {"schema": "tensor64-x5v6-capture-v1", "passed": ok, "errors": errors, **extras}
    (out / "strict.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
