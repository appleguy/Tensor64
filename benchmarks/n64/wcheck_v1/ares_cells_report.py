#!/usr/bin/env python3
"""Fail-closed report of the per-pack weight check Ares (EMULATOR) cells against the registered table.

Usage: ares_cells_report.py CELLS_ROOT [--json OUT.json]
CELLS_ROOT/<cell>/ares/{x5v6_g5l2.ram,receipt.json} and CELLS_ROOT/<cell>/g5l2/expected.json (the production oracle).
EMU builds buffer T64BENCH lines into the save RAM, so counters and token lines are read from the *.ram file.
Registered table: docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md (functional predictions).
Exit 0 only if every cell matches its registered row and every recovering cell has the production tokens (ids + logits CRC32).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CELLS = ["clean", "code", "scale", "norm", "embed", "late", "persist"]
# cell -> (sig_mismatch, cpu_mismatch, rereads, recovered, fail, inject, tokens_equal, status)
REGISTERED = {
    "clean": (0, 0, 0, 0, 0, 0, True, "passed"),
    "code": (1, 0, 1, 1, 0, 1, True, "passed"),
    "scale": (0, 1, 1, 1, 0, 1, True, "passed"),
    "norm": (0, 1, 1, 1, 0, 1, True, "passed"),
    "embed": (0, 1, 1, 1, 0, 1, True, "passed"),
    "late": (1, 0, 1, 1, 0, 1, True, "passed"),
    "persist": (1, 0, 1, 0, 1, 2, False, "failed"),
}
KV = re.compile(r"([A-Za-z0-9_]+)=([^,\s]+)")


def ram_lines(path: Path) -> list[str]:
    raw = path.read_bytes()
    return [m.decode("ascii", "replace") for m in re.findall(rb"[\x20-\x7e]{8,}", raw)]


def fields(line: str) -> dict[str, str]:
    return dict(KV.findall(line))


def parse_cell(lines: list[str]) -> dict:
    out = {"counters": None, "tokens": [], "status": None, "first_error": None, "sig_evidence": 0}
    for ln in lines:
        if ln.startswith("T64BENCH,X5_WCHECK,"):
            out["counters"] = {k: int(v) if v.isdigit() else v for k, v in fields(ln).items()}
        elif ln.startswith("T64BENCH,X5_WCHECK_SIG,"):
            out["sig_evidence"] += 1
        elif ln.startswith("T64BENCH,E2E_TOK,"):
            f = fields(ln)
            out["tokens"].append((int(f["i"]), int(f["id"]), f["crc"]))
        elif ln.startswith("STATUS,heldout_x5_v6,"):
            out["status"] = ln.rsplit(",", 1)[1]
        elif ln.startswith("ERROR,X5_STEP,") and out["first_error"] is None:
            out["first_error"] = fields(ln).get("step")
    return out


def check_cell(cell: str, got: dict, expected_tokens: list[tuple[int, int, str]]) -> list[str]:
    """Returns the list of violated expectations (empty = the cell matches its registered row)."""
    sig, cpu, rer, rec, fail, inj, tok_eq, status = REGISTERED[cell]
    bad = []
    c = got["counters"]
    if c is None:
        return ["no X5_WCHECK counters line"]
    for name, want in (("sig_mismatch", sig), ("cpu_mismatch", cpu), ("rereads", rer), ("recovered", rec), ("fail", fail), ("inject", inj)):
        if c.get(name) != want:
            bad.append(f"{name}={c.get(name)} want {want}")
    if got["status"] != status:
        bad.append(f"status={got['status']} want {status}")
    if tok_eq and got["tokens"] != expected_tokens:
        bad.append("tokens differ from the production oracle")
    if cell == "persist" and got["first_error"] != "wcheck_unrecoverable_cmd":
        bad.append(f"first error {got['first_error']} want wcheck_unrecoverable_cmd")
    if cell in ("code", "late", "persist") and got["sig_evidence"] < 1:
        bad.append("no signature mismatch evidence line")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--json")
    a = ap.parse_args()
    root = Path(a.root)
    report, rc = {}, 0
    for cell in CELLS:
        d = root / cell
        rams = sorted((d / "ares").glob("*.ram"))
        if not rams or not (d / "ares/receipt.json").exists():
            report[cell] = {"violations": ["missing ram or receipt"]}
            rc = 1
            continue
        receipt = json.loads((d / "ares/receipt.json").read_text())
        exp = json.loads((d / "g5l2/expected.json").read_text())["cases"]["p5_steady"]
        expected_tokens = [(i, e["token_id"], e["logits_crc32"]) for i, e in enumerate(exp)]
        got = parse_cell(ram_lines(rams[0]))
        bad = check_cell(cell, got, expected_tokens)
        if receipt.get("result") != "DONE":
            bad.append(f"ares result {receipt.get('result')}")
        tok_hash = hashlib.sha256(json.dumps(got["tokens"]).encode()).hexdigest()[:16]
        report[cell] = {"rom_sha256": receipt["rom_sha256"], "ares_result": receipt["result"], "status": got["status"],
                        "counters": got["counters"], "token_hash16": tok_hash, "tokens": len(got["tokens"]),
                        "first_error": got["first_error"], "violations": bad}
        rc |= bool(bad)
        c = got["counters"] or {}
        print(f"{cell:8s} {'OK ' if not bad else 'BAD'} sig={c.get('sig_mismatch')} cpu={c.get('cpu_mismatch')} rereads={c.get('rereads')} "
              f"recovered={c.get('recovered')} fail={c.get('fail')} inject={c.get('inject')} status={got['status']} tokens={len(got['tokens'])} "
              f"hash={tok_hash} rom={receipt['rom_sha256'][:12]} {'; '.join(bad)}")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1) + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
