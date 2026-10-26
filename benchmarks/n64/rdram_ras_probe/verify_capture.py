#!/usr/bin/env python3
"""Strict verifier + summarizer for an R-P3 (rdram_ras_probe) USB log.

Fails unless: START first; one META (schema, build id, count_hz, 8 MiB); ADDR keeps text/data/BSS, heap, and
harness buffers below 512 KiB of chip 0 and the stack inside chip 0; REG for chips 0/2/4/6 (a stale RAS may be repaired, never left);
the PI reference CRC equals the host CRC of the embedded payload window; each device under test (chip 2, then
chip 4; META pak=1: chip 4 only, ISO one step tighter, chip 6 exempt from the isolation gate, no SLOW, descent floor 1) replays exactly the ROM's run_dut control flow (ISO register isolation proven, a passing RESTORE after it,
BASE passes, SLOW boot+1 probes each followed by a passing RESTORE, one-field descending
steps that stop at the first failure, a passing RESTORE after every failure, COMBO back-off, BASE_END passes,
DUT_DONE consistent); FINAL shows all four chips back at boot RAS; DONE status=passed with lines and crc32
equal to the count and CRC-32 of every emitted line (text incl. newline, log order); no ERROR; nothing but
AUX_IDLE after DONE.  Output: per chip, the last passing value of every field, the first failing value and
how it failed, the combined aggressive setting, and timing deltas vs BASE.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from pathlib import Path

TOKEN = "T64RAS,"
SCHEMA = "t64_rdram_ras_v3"
COUNT_HZ = 46_875_000
NS_PER_TICK = 1e9 / COUNT_HZ
MIB = 1024 * 1024
PI_ASSET_BYTES = 196_608
PI_BYTES = 65_536
CHIPS = (0, 2, 4, 6)
DUTS = (2, 4)
FIELDS = ("precharge", "sense", "imp_restore", "exp_restore")  # order in fields=a/b/c/d and in RAS bytes 0..3
SWEEP = ("sense", "imp_restore", "exp_restore", "precharge")  # main.c k_sweep_order
MAX_COMBO_TRIES = 4
PAIR_N = 2048  # k_pair loads per hit/miss sample
FILL_MISS_N = 256
SEQ_BYTES = 65_536
SP_BYTES = 16 * 4096
# CRC covers emit() lines only; these go through plain debugf
NOT_EMITTED = {"START", "TRY", "DONE", "AUX_IDLE", "ERROR"}
TIMES = ("t_hit", "t_miss", "t_fill_miss", "t_fill_seq", "t_sp64k")


class VerifyError(ValueError):
    pass


def fields(text: str) -> dict[str, str]:
    out = {}
    for part in text.split(","):
        if "=" in part:
            k, _, v = part.partition("=")
            out[k] = v
    return out


def payload(size: int) -> bytes:
    """Same generator as benchmarks/n64/gen_pi_payload.py."""
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(b"Tensor64-PI-benchmark-v1" + counter.to_bytes(8, "big")).digest()
        counter += 1
    return bytes(out[:size])


def bitswap5(x: int) -> int:
    return int(f"{x & 0x1F:05b}"[::-1], 2)


def ras_make(f: list[int]) -> int:
    return sum(bitswap5(v) << (8 * i) for i, v in enumerate(f))


def ras_split(logical: int) -> list[int]:
    return [bitswap5((logical >> (8 * i)) & 0x1F) for i in range(4)]


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise VerifyError(msg)


class Records:
    """T64RAS records in log order, TRY lines skipped (kept for hang diagnostics)."""

    def __init__(self, recs: list[tuple[str, str, str]]):
        self.recs = [r for r in recs if r[0] != "TRY"]
        self.i = 0

    def next(self, what: str) -> tuple[str, dict]:
        need(self.i < len(self.recs), f"log ends where {what} was expected")
        kind, rest, _ = self.recs[self.i]
        self.i += 1
        return kind, fields(rest)


def int16(f: dict, k: str) -> int:
    return int(f[k], 16)


def candidate(rs: Records, chip: int, tag: str, f: list[int], full: bool, out: list) -> bool:
    kind, r = rs.next(f"{tag} chip {chip}")
    need(kind == tag, f"chip {chip}: expected {tag}, got {kind}")
    need(int(r["chip"]) == chip, f"{tag}: chip {r['chip']} != {chip}")
    got = [int(x) for x in r["fields"].split("/")]
    need(got == f, f"chip {chip} {tag}: fields {got} != expected {f}")
    need(int16(r, "ras") == ras_make(f), f"chip {chip} {tag}: ras {r['ras']} != encoded {ras_make(f):08x}")
    need(r["full"] == ("1" if full else "0"), f"chip {chip} {tag}: full={r['full']}")
    errs = {k: int(r[k]) for k in ("mm", "mm_cached", "dwell_mm", "pi_bad")}
    rb_ok = int16(r, "rb") == int16(r, "ras")
    passed = r["pass"] == "1"
    if passed:
        need(rb_ok and not any(errs.values()), f"chip {chip} {tag}: pass=1 with errors or readback mismatch")
    t = {k: int(r[k]) for k in TIMES}
    out.append({"tag": tag, "fields": f, "ras": r["ras"], "rb": r["rb"], "full": full, "pass": passed,
                "errors": errs, "readback_ok": rb_ok, "first": r["first"], "ri_err": r["ri_err"], **t})
    return passed


def restore(rs: Records, chip: int, boot_ras: int, out: list) -> None:
    kind, r = rs.next(f"RESTORE chip {chip}")
    need(kind == "RESTORE", f"chip {chip}: expected RESTORE, got {kind}")
    need(int(r["chip"]) == chip and int16(r, "ras") == boot_ras, f"chip {chip}: RESTORE chip/ras mismatch")
    need(r["pass"] == "1" and r["rb_ok"] == "1", f"chip {chip}: RESTORE failed ({r})")
    out.append({"tag": "RESTORE", "pass": True})


def walk_dut(rs: Records, chip: int, boot_ras: int, pak: bool = False) -> dict:
    """Mirror of main.c run_dut(); the pass bits come from the log, the order from the code."""
    boot = ras_split(boot_ras)
    seq: list = []
    kind, r = rs.next(f"ISO chip {chip}")
    need(kind == "ISO" and int(r["chip"]) == chip, f"chip {chip}: expected ISO, got {kind}")
    need(r["wrote"] == "1" and r["others_unchanged"] == "1" and r["restored"] == "1",
         f"chip {chip}: isolation not proven ({r})")
    iso = {"mm": int(r["mm"]), "ri_err": r["ri_err"],
           "readback": dict(zip((f"chip{c}" for c in CHIPS), r["rb"].split(":")))}
    restore(rs, chip, boot_ras, seq)
    need(candidate(rs, chip, "BASE", boot, True, seq), f"chip {chip}: BASE failed")
    slow: dict[str, dict] = {}
    for name in () if pak else SWEEP:
        fi = FIELDS.index(name)
        f = list(boot)
        f[fi] = boot[fi] + 1
        ok = candidate(rs, chip, f"SLOW_{name}", f, False, seq)
        slow[name] = {"value": f[fi], "pass": ok, "errors": seq[-1]["errors"], "ri_err": seq[-1]["ri_err"]}
        restore(rs, chip, boot_ras, seq)

    last = list(boot)
    per_field: dict[str, dict] = {}
    for name in SWEEP:
        fi = FIELDS.index(name)
        entry = {"boot": boot[fi], "last_pass": boot[fi], "first_fail": None, "fail_errors": None}
        for val in range(boot[fi] - 1, 0 if pak else -1, -1):
            f = list(boot)
            f[fi] = val
            if not candidate(rs, chip, f"STEP_{name}", f, False, seq):
                entry["first_fail"] = val
                entry["fail_errors"] = seq[-1]["errors"] | {"readback_ok": seq[-1]["readback_ok"]}
                restore(rs, chip, boot_ras, seq)
                break
            last[fi] = val
        entry["last_pass"] = last[fi]
        entry["steps_gained"] = boot[fi] - last[fi]
        per_field[name] = entry

    agg = list(last)
    agg_ok = False
    combo_tries = []
    for _ in range(MAX_COMBO_TRIES):
        if agg == boot:
            break
        ok = candidate(rs, chip, "COMBO_AGG", agg, True, seq)
        combo_tries.append({"fields": list(agg), "pass": ok})
        if ok:
            agg_ok = True
            break
        restore(rs, chip, boot_ras, seq)
        agg = [a + 1 if a < b else a for a, b in zip(agg, boot)]
    margin = None
    if agg_ok:
        mar = [a + 1 if a < b else a for a, b in zip(agg, boot)]
        ok = candidate(rs, chip, "COMBO_MARGIN", mar, True, seq)
        margin = {"fields": mar, "pass": ok}
        if not ok:
            restore(rs, chip, boot_ras, seq)
    restore(rs, chip, boot_ras, seq)
    need(candidate(rs, chip, "BASE_END", boot, False, seq), f"chip {chip}: BASE_END failed (drift)")
    kind, r = rs.next(f"DUT_DONE chip {chip}")
    need(kind == "DUT_DONE" and int(r["chip"]) == chip, f"chip {chip}: expected DUT_DONE, got {kind}")
    need(r["agg_found"] == ("1" if agg_ok else "0"), f"chip {chip}: DUT_DONE agg_found mismatch")
    need([int(x) for x in r["agg"].split("/")] == agg, f"chip {chip}: DUT_DONE agg mismatch")
    return {"boot_ras": f"{boot_ras:08x}", "boot_fields": dict(zip(FIELDS, boot)), "iso": iso, "slow": slow,
            "per_field": per_field,
            "combo_tries": combo_tries, "agg_found": agg_ok, "agg_fields": dict(zip(FIELDS, agg)) if agg_ok else None,
            "agg_ras": f"{ras_make(agg):08x}" if agg_ok else None, "margin": margin, "sequence": seq}


def timing_summary(seq: list, ovh_ticks: int) -> dict:
    base = next(c for c in seq if c.get("tag") == "BASE")

    def derived(c: dict) -> dict:
        return {
            "hit_ns_per_load": (c["t_hit"] - ovh_ticks) / PAIR_N * NS_PER_TICK,
            "miss_ns_per_load": (c["t_miss"] - ovh_ticks) / PAIR_N * NS_PER_TICK,
            "fill_miss_ns_per_line": c["t_fill_miss"] / FILL_MISS_N * NS_PER_TICK,
            "fill_seq_MBps": SEQ_BYTES / (c["t_fill_seq"] / COUNT_HZ) / 1e6,
            "sp_dma_MBps": SP_BYTES / (c["t_sp64k"] / COUNT_HZ) / 1e6,
        }

    b = derived(base)
    rows = []
    for c in seq:
        if "t_miss" not in c or not c["pass"]:
            continue
        d = derived(c)
        rows.append({"tag": c["tag"], "fields": c["fields"], **d,
                     "delta_vs_base": {k: d[k] - b[k] for k in d},
                     "hit_rel_change": (c["t_hit"] - base["t_hit"]) / base["t_hit"]})
    return {"base": b, "passing": rows}


def verify(lines: list[str], build_id: str) -> dict:
    recs = []
    last_try = None
    for line in lines:
        pos = line.find(TOKEN)
        if pos < 0:
            continue
        raw = line[pos:].rstrip("\r\n")
        kind, _, rest = raw[len(TOKEN):].partition(",")
        recs.append((kind, rest, raw + "\n"))
        if kind == "TRY":
            last_try = raw
    need(bool(recs) and recs[0][0] == "START", "log does not begin with T64RAS,START")
    need(sum(r[0] == "START" for r in recs) == 1, "multiple START lines")
    errors = [r[1] for r in recs if r[0] == "ERROR"]
    need(not errors, "ERROR line(s): " + "; ".join(errors) + f" (last TRY: {last_try})")
    done = [i for i, r in enumerate(recs) if r[0] == "DONE"]
    need(len(done) == 1, f"expected exactly one DONE line (last TRY: {last_try})")
    need(all(r[0] == "AUX_IDLE" for r in recs[done[0] + 1:]), "non-AUX_IDLE line after DONE")

    crc, n = 0, 0
    for kind, _, text in recs[:done[0]]:
        if kind not in NOT_EMITTED:
            crc = zlib.crc32(text.encode(), crc)
            n += 1
    d = fields(recs[done[0]][1])
    need(d.get("status") == "passed", f"DONE status {d.get('status')!r}")
    need(int(d["lines"]) == n, f"DONE lines {d['lines']} != counted {n}")
    need(int(d["crc32"], 16) == crc, f"DONE crc32 {d['crc32']} != computed {crc:08x}")

    rs = Records(recs[1:done[0]])
    kind, meta = rs.next("META")
    need(kind == "META", f"expected META, got {kind}")
    need(meta.get("schema") == SCHEMA, f"schema {meta.get('schema')!r}")
    need(meta.get("build_id") == build_id, f"META build_id {meta.get('build_id')!r} != {build_id!r}")
    need(int(meta["count_hz"]) == COUNT_HZ, "count_hz mismatch")
    need(int(meta["memory_size"]) == 8 * MIB, "console is not an 8 MiB expanded system")

    kind, addr = rs.next("ADDR")
    need(kind == "ADDR", f"expected ADDR, got {kind}")
    for key in ("heap_end", "text_end", "data_end", "bss_end", "ovh_buf", "canary"):
        need(int16(addr, key) < 0x80000, f"ADDR.{key} outside chip-0 low-memory area")
    need(int16(addr, "heap_top") == 0x80000, "ADDR.heap_top is not capped at physical 0x80000")
    stack = int16(addr, "stack")
    need(0x80000 <= stack < 0x200000, f"ADDR.stack {stack:08x} outside chip 0")

    boot: dict[int, int] = {}
    regs = []
    for chip in CHIPS:
        kind, r = rs.next(f"REG chip {chip}")
        need(kind == "REG" and int(r["chip"]) == chip, f"expected REG chip {chip}, got {kind}")
        need(r["repaired"] in ("0", "1"), f"chip {chip}: stale RAS repair failed")
        if r["repaired"] == "0":
            need(r["ras"] == r["boot_ras"], f"chip {chip}: boot_ras differs from the read value without a repair")
        boot[chip] = int16(r, "boot_ras")
        regs.append(r)

    kind, pi = rs.next("PI")
    need(kind == "PI", f"expected PI, got {kind}")
    off = int16(pi, "src") - int16(pi, "asset")
    need(0 <= off and off + PI_BYTES <= PI_ASSET_BYTES and int16(pi, "src") % 0x10000 == 0, "PI source window invalid")
    host_crc = zlib.crc32(payload(PI_ASSET_BYTES)[off:off + PI_BYTES])
    need(int16(pi, "ref_crc32") == host_crc, f"PI reference crc {pi['ref_crc32']} != host {host_crc:08x}")
    ovh = int(pi["ovh_pair_ticks"])

    pak = meta.get("pak") == "1"
    dut_list = (4,) if pak else DUTS
    duts = {}
    for chip in dut_list:
        duts[chip] = walk_dut(rs, chip, boot[chip], pak)
        duts[chip]["timing"] = timing_summary(duts[chip]["sequence"], ovh)
    for chip in CHIPS:
        kind, r = rs.next(f"FINAL chip {chip}")
        need(kind == "FINAL" and int(r["chip"]) == chip, f"expected FINAL chip {chip}, got {kind}")
        need(r["match"] == "1" and int16(r, "ras") == boot[chip], f"chip {chip}: not restored to boot RAS")
    need(rs.i == len(rs.recs), f"unexpected record after FINAL: {rs.recs[rs.i][0] if rs.i < len(rs.recs) else ''}")

    return {
        "schema": "t64_rdram_ras_summary_v1",
        "build_id": build_id,
        "meta": meta,
        "addr": addr,
        "regs": regs,
        "pi": {**pi, "host_crc32": f"{host_crc:08x}"},
        "emitted_lines": n,
        "crc32": f"{crc:08x}",
        "pak_mode": pak,
        "chips": {str(c): {"device": "onboard" if c < 4 else "expansion_pak", **duts[c]} for c in dut_list},
        "evidence_class": "MEASURED-PHYS when captured on the console; otherwise synthetic",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True, help="usb_log.txt from scripts/run_rdram_probe_physical.py")
    ap.add_argument("--build-id", required=True, help="T64_RAS_BUILD_ID the ROM was built with")
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()
    try:
        result = verify(args.log.read_text(encoding="utf-8", errors="replace").splitlines(), args.build_id)
    except (VerifyError, KeyError, ValueError, StopIteration) as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
