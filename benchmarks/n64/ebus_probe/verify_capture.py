#!/usr/bin/env python3
"""Strict verifier + prediction scorer for an A-P1 (ebus_probe) USB log.

Fails unless: START first, META schema/build id match the build receipt, the SAFE line shows RSP halted and idle,
PI idle, AI off, VI blanked, every window of the build's case list has a PRE line followed by a WIN line with the
same seq and matching case/sub/rep/op/width/address/write value, EBUS is off after every window, FINAL shows EBUS
off and VI blank, END status is passed with the right window count and a CRC-32 over every SAFE/PRE/WIN/FINAL line
(text incl. newline, log order), DONE follows END.  A PRE with no WIN (or a log that stops early) is reported as the
hang location: VerifyError by default, or a partial summary with --partial (prediction (g) = MISS).  Windows whose
MI_MODE readback after the set write shows bit 8 clear did not enter EBUS mode: they are 'invalid' and excluded
from scoring.  Scores the frozen predictions (a)-(g) of 2026-10-19_rdram_9th_bit_and_tuning_research_v1.md A5 and
applies its decision rule.  Output: summary JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import zlib
from pathlib import Path

TOKEN = "T64EBUS,"
COUNT_HZ = 46_875_000
SCHEMA = "t64_ebus_ap1_v1"
KSEG1_BASE = 0xA0000000
EBUS_BIT = 0x100
READ_OPS = {"RD_W", "RD_H", "RD_B", "RD_D", "WR_W", "WR_H", "WR_B", "WR_D", "T_LW", "T_LD"}
CRC_KINDS = {"SAFE", "PRE", "WIN", "FINAL"}
OP_NAMES = ["TOGGLE", "RD_W", "RD_H", "RD_B", "RD_D", "WR_W", "WR_H", "WR_B", "WR_D", "T_LW", "T_LD", "T_SW"]


class VerifyError(ValueError):
    pass


def fields(text: str) -> dict[str, str]:
    out = {}
    for part in text.split(","):
        if "=" in part:
            k, _, v = part.partition("=")
            out[k] = v
    return out


def score(wins: list[dict], complete: bool) -> dict:
    """wins: parsed WIN records (valid ones flagged) -> prediction results."""
    valid = [w for w in wins if w["valid"]]
    invalid = [w for w in wins if not w["valid"]]

    def sel(case, op=None, prefix=None):
        return [w for w in valid if w["case"] == case and (op is None or w["op"] == op)
                and (prefix is None or w["sub"].startswith(prefix))]

    def res(hit, detail, predicted):
        return {"predicted": predicted, "result": "HIT" if hit else "MISS", "detail": detail}

    out: dict = {}
    # (a) EBUS lw returns the value in bits 3:0 only, upper bits zero
    lw = [w for w in valid if w["case"] in ("c1", "c2", "c3") and w["width"] == 4]
    a_ok = bool(lw) and all(w["r32"] <= 0xF for w in lw)
    out["a"] = res(a_ok, {"windows": len(lw), "max_r32": max((w["r32"] for w in lw), default=None)}, "70%")
    # (b) normal sw 0x1 reads 0b0011, normal sw 0x00010000 reads 0b1100
    obs = {}
    for sub, want in (("sw00000001", 0x3), ("sw00010000", 0xC), ("swffffffff", None), ("sw00000000", None)):
        obs[sub] = sorted({w["r32"] for w in sel("c1") if w["sub"] == sub})
    b_ok = obs["sw00000001"] == [0x3] and obs["sw00010000"] == [0xC]
    out["b"] = res(b_ok, {"observed_nibbles": obs}, "55%")
    # (c) EBUS write-then-read returns the written nibble
    c2 = sel("c2", "WR_W")
    c_ok = bool(c2) and all(w["r32"] == w["wval"] for w in c2)
    out["c"] = res(c_ok, {"windows": len(c2), "mismatches": [(w["sub"], w["rep"], w["r32"]) for w in c2 if w["r32"] != w["wval"]][:8]}, "85%")
    # (d) EBUS write also overwrites the data word
    d_state = None
    if c2:
        over = [w["post"] >> 32 == w["wval"] for w in c2]
        kept = [w["post"] >> 32 == w["pre"] >> 32 for w in c2]
        d_state = "overwritten" if all(over) else ("survived" if all(kept) else "mixed")
    out["d"] = res(d_state == "overwritten", {"state": d_state, "windows": len(c2)}, "60%")
    # (e) a normal data store afterwards changes the nibble
    seqs: dict[tuple[str, int], list[int]] = {}
    for w in valid:
        if w["case"] == "c3" and w["sub"].startswith("n"):
            seqs.setdefault((w["sub"].split("_")[0], w["rep"]), []).append((w["seq"], w["r32"]))
    changed, ares_exact, full = [], [], []
    for (n, rep), steps in sorted(seqs.items()):
        steps.sort()
        vals = [v for _, v in steps]
        if len(vals) != 5:
            continue
        full.append((n, rep))
        changed.append(any(vals[i] != vals[i - 1] for i in range(1, 5)))
        want, cur = [], int(n[1:], 16)
        want.append(cur)
        for k in range(4):
            bit = 1 << (3 - k)
            cur = (cur | bit) if (k & 1) else (cur & ~bit)
            want.append(cur)
        ares_exact.append(vals == want)
    n_a = [c for (n, _), c in zip(full, changed) if n == "na"]
    e_true = (bool(n_a) and all(n_a)) if full else None
    out["e"] = res(bool(e_true), {"sequences": len(full), "nibble_changed_in_na_sequences": n_a,
                                  "matches_ares_trajectory_exactly": bool(ares_exact) and all(ares_exact)}, "75%")
    # (f) uncached hidden-read cost and MB/s
    timing = {}
    for sub, bytes_per in (("lw", 0.5), ("ld", 1.0), ("sw", 0.5)):
        ws = [w for w in valid if w["case"] == "c5" and w["sub"] == sub]
        if ws:
            per = [w["ticks"] / w["iters_accesses"] for w in ws]
            tpa = statistics.median(per)
            timing[sub] = {"ticks_per_access_median": tpa, "ns_per_access": tpa / COUNT_HZ * 1e9,
                           "hidden_MBps": bytes_per * COUNT_HZ / tpa / 1e6, "reps": len(ws)}
    f_ok = ("lw" in timing and "ld" in timing and 12 <= timing["lw"]["ticks_per_access_median"] <= 35
            and 12 <= timing["ld"]["ticks_per_access_median"] <= 35
            and 0.7 <= timing["lw"]["hidden_MBps"] <= 2.0 and 1.2 <= timing["ld"]["hidden_MBps"] <= 3.8)
    out["f"] = res(f_ok, timing, "20 [12,35] ticks; lw 1.2 [0.7,2.0] MB/s; ld 2.2 [1.2,3.8] MB/s")
    # (g) no hang
    out["g"] = res(complete, {"complete": complete}, "90%")
    # decision rule
    if d_state in (None, "mixed") or e_true is None:
        decision = "INDETERMINATE"
    elif d_state == "survived" and not e_true:
        decision = "PROCEED_TO_A-P2"
    else:
        decision = "CLOSE_PART_A"
    out["decision_rule"] = {"d": d_state, "e_nibble_changes_after_normal_store": e_true, "result": decision,
                            "rule": "proceed to A-P2 iff (d) false (data survives an EBUS write) and (e) false"}
    out["invalid_windows"] = [{"seq": w["seq"], "case": w["case"], "sub": w["sub"], "rep": w["rep"]} for w in invalid]
    return out


def verify(lines: list[str], receipt: dict, case_list: dict, partial: bool = False) -> dict:
    recs = []
    for line in lines:
        pos = line.find(TOKEN)
        if pos < 0:
            continue
        raw = line[pos:].rstrip("\r\n")
        kind, _, rest = raw[len(TOKEN):].partition(",")
        recs.append((kind, rest, raw + "\n"))
    if not recs or recs[0][0] != "START":
        raise VerifyError("log does not begin with T64EBUS,START")
    errors = [r for r in recs if r[0] == "ERROR"]
    if errors:
        raise VerifyError("ERROR line(s): " + "; ".join(r[1] for r in errors))
    metas = [r for r in recs if r[0] == "META"]
    if len(metas) != 1:
        raise VerifyError("expected exactly one META line")
    meta = fields(metas[0][1])
    if meta.get("schema") != SCHEMA:
        raise VerifyError(f"unsupported META schema {meta.get('schema')!r}")
    if meta.get("build_id") != receipt["build_id"]:
        raise VerifyError(f"META build_id {meta.get('build_id')!r} != receipt {receipt['build_id']!r}")
    exp = case_list["windows"]
    if int(meta["count_hz"]) != COUNT_HZ or int(meta["windows"]) != len(exp) or int(meta["reps"]) != case_list["reps"]:
        raise VerifyError("META count_hz/windows/reps mismatch")
    if int(meta["memory_size"]) != 8 * 1024 * 1024 or meta["expanded"] != "1":
        raise VerifyError("console is not an 8 MiB expanded system")
    if int(meta["mi_mode_boot"], 16) & EBUS_BIT:
        raise VerifyError("EBUS bit already set at boot")
    if int(meta["buf_phys"], 16) != case_list["buf_phys"]:
        raise VerifyError("test buffer address mismatch")
    safe = [fields(r[1]) for r in recs if r[0] == "SAFE"]
    if len(safe) != 1:
        raise VerifyError("expected exactly one SAFE line")
    s = safe[0]
    if not (int(s["sp_status"], 16) & 1) or int(s["sp_status"], 16) & 0xC:
        raise VerifyError("SAFE: RSP not halted and idle")
    if int(s["pi_status"], 16) & 3:
        raise VerifyError("SAFE: PI busy")
    if int(s["ai_control"], 16) & 1:
        raise VerifyError("SAFE: AI DMA enabled")
    if int(s["vi_after"], 16) != 0:
        raise VerifyError("SAFE: VI not blanked")

    body = [r for r in recs if r[0] in CRC_KINDS]
    pres: dict[int, dict] = {}
    wins: list[dict] = []
    crc = 0
    pending = None
    for kind, rest, text in body:
        crc = zlib.crc32(text.encode(), crc)
        if kind == "PRE":
            if pending is not None:
                break  # next PRE while one is outstanding: hang reported below
            f = fields(rest)
            pending = int(f["seq"])
            pres[pending] = f
        elif kind == "WIN":
            f = fields(rest)
            seq = int(f["seq"])
            if pending != seq or seq != len(wins):
                raise VerifyError(f"WIN seq {seq} out of order (expected {len(wins)}, pending PRE {pending})")
            e = exp[seq]
            op = OP_NAMES[int(f["op"])]
            want_addr = KSEG1_BASE + case_list["buf_phys"] + e["off"]
            if (f["case"], f["sub"], int(f["rep"]), op, int(f["w"]), int(f["wval"], 16), int(f["addr"], 16)) != \
                    (e["case"], e["sub"], e["rep"], e["op"], e["width"], e["wval"], want_addr):
                raise VerifyError(f"WIN seq {seq} does not match the case list ({f['case']}/{f['sub']}/{f['rep']})")
            mi_set, mi_clr = int(f["mi_set"], 16), int(f["mi_clr"], 16)
            if mi_clr & EBUS_BIT:
                raise VerifyError(f"WIN seq {seq}: EBUS bit still set after the clear write")
            r = int(f["r"], 16)
            width = int(f["w"])
            mask = (1 << (8 * width)) - 1 if width else 0
            wins.append({
                "seq": seq, "case": f["case"], "sub": f["sub"], "rep": int(f["rep"]), "op": op, "width": width,
                "wval": int(f["wval"], 16), "pre": int(f["pre"], 16), "post": int(f["post"], 16),
                "mi_set": mi_set, "mi_clr": mi_clr, "valid": bool(mi_set & EBUS_BIT), "r": r,
                "r32": r & (mask if width and width <= 4 else 0xFFFFFFFF), "ticks": int(f["ticks"]),
                "acc": int(f["acc"], 16), "iters_accesses": 8 * case_list["timing_iters"] if e["case"] == "c5" else 0,
            })
            pending = None
        elif kind == "FINAL":
            break
    complete_windows = len(wins) == len(exp) and pending is None
    ends = [r for r in recs if r[0] == "END"]
    hang = None
    if not complete_windows or not ends:
        nxt = len(wins)
        if pending is not None:
            e = exp[pending]
            hang = {"after_pre_seq": pending, "case": e["case"], "sub": e["sub"], "rep": e["rep"], "op": e["op"],
                    "note": "PRE printed, WIN never arrived: the hang is inside or right after this EBUS window"}
        elif nxt < len(exp):
            e = exp[nxt]
            hang = {"log_ends_before_seq": nxt, "case": e["case"], "sub": e["sub"], "rep": e["rep"],
                    "note": "no PRE for this window: stopped (or hung) between windows"}
        else:
            hang = {"note": "all windows logged but no END line"}
        if not partial:
            raise VerifyError("HANG: " + json.dumps(hang, sort_keys=True))
        return {"schema": "t64_ebus_ap1_summary_v1", "status": "hang", "build_id": receipt["build_id"], "hang": hang,
                "windows_logged": len(wins), "windows_expected": len(exp), "meta": meta,
                "predictions": score(wins, False), "evidence_class": "MEASURED-PHYS when captured on the console; otherwise synthetic"}

    final = [fields(r[1]) for r in recs if r[0] == "FINAL"]
    if len(final) != 1 or int(final[0]["mi_mode"], 16) & EBUS_BIT or int(final[0]["vi_control"], 16) != 0:
        raise VerifyError("FINAL missing, EBUS still on, or VI not blank")
    end = fields(ends[0][1])
    if len(ends) != 1 or end.get("status") != "passed":
        raise VerifyError(f"END status {end.get('status')!r}")
    if int(end["windows"]) != len(exp):
        raise VerifyError("END window count mismatch")
    if int(end["crc32"], 16) != crc:
        raise VerifyError(f"END crc32 {end['crc32']} != computed {crc:08x}")
    ei = recs.index(ends[0])
    if not (ei + 1 < len(recs) and recs[ei + 1][0] == "DONE"):
        raise VerifyError("DONE line must follow END")
    for r in recs[ei + 2:]:
        if r[0] != "AUX_IDLE":
            raise VerifyError(f"{r[0]} line after DONE")
    if fields(recs[ei + 1][1]).get("status") != "passed":
        raise VerifyError("DONE status is not passed")
    return {"schema": "t64_ebus_ap1_summary_v1", "status": "passed", "build_id": receipt["build_id"], "meta": meta,
            "safe": s, "windows": len(wins), "invalid_window_count": sum(1 for w in wins if not w["valid"]),
            "predictions": score(wins, True),
            "evidence_class": "MEASURED-PHYS when captured on the console; otherwise synthetic"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--case-list", type=Path, help="default: case_list.json next to the receipt")
    ap.add_argument("--partial", action="store_true", help="report a hang as a partial summary instead of failing")
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()
    receipt = json.loads(args.receipt.read_text())
    cl = args.case_list or args.receipt.with_name("case_list.json")
    if receipt.get("case_list_sha256") and hashlib.sha256(cl.read_bytes()).hexdigest() != receipt["case_list_sha256"]:
        print("FAIL: case_list.json does not match the build receipt", file=sys.stderr)
        return 1
    try:
        result = verify(args.log.read_text(encoding="utf-8", errors="replace").splitlines(), receipt,
                        json.loads(cl.read_text()), partial=args.partial)
    except (VerifyError, KeyError, ValueError) as exc:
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
