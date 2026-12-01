#!/usr/bin/env python3
"""Mechanical acceptance check for Co-design C simulator / kernel receipts.

Purpose: make integration of another lane's patches cheap and non-negotiable. A receipt
either satisfies the contract below or it does not; nobody has to argue about prose.

Contract `t64.slm.sim-receipt.v1` (JSON, one file per pass):

  receipt            "t64.slm.sim-receipt.v1"
  lane               who produced it, e.g. "Co-design C"
  created_utc        "YYYY-MM-DDTHH:MMZ" (real UTC; no template markup)
  evidence_class     SIM-ANALYTIC | SIM-CALIBRATED | HOST-MEASURED | PHYSICAL
  simulator          {name, sha256, model}          # sha256 of the exact code that ran
  claims[]           {metric, value, unit, basis}   # basis: "modeled" | "measured"
  arithmetic[]       {expr, claimed}                # every derived number, recomputed here
  calibration        {source_receipt, params}       # REQUIRED for SIM-CALIBRATED
  resources          {host, gpu_lease_id, sc64_session_id, rom_sha256}   # as applicable
  tests[]            {name, cmd, status}            # status "pass" | "fail"
  notes              free text

Enforced rules (the ones that have actually gone wrong in this program):
  1. `basis: measured` may only appear under HOST-MEASURED or PHYSICAL. A simulator number
     is `modeled`, however calibrated it is — calibration changes the error bar, not the basis.
  2. PHYSICAL requires an SC64 session id, a ROM sha256 and a lease id. The console has one
     owner; an unadmitted physical claim is rejected outright.
  3. SIM-CALIBRATED requires a calibration source receipt that exists on disk and a non-empty
     param list, so "calibrated" cannot be asserted without the file that calibrated it.
  4. Every arithmetic[] entry is recomputed with a restricted evaluator; a mismatch fails the
     receipt. This is the guard against hand-computed numbers drifting from the code.
  5. Every test must be `pass`; a receipt with a failing or missing test is not accepted.
  6. Simulator sha256 must be present and hex — an unversioned simulator cannot be re-run.

Usage:
  python3 sim_receipt_check.py RECEIPT.json [RECEIPT.json ...] [--json OUT]
Exit 0 only if every receipt passes.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys

CLASSES = {"SIM-ANALYTIC", "SIM-CALIBRATED", "HOST-MEASURED", "PHYSICAL"}
MEASURED_CLASSES = {"HOST-MEASURED", "PHYSICAL"}
REQUIRED = ["receipt", "lane", "created_utc", "evidence_class", "simulator",
            "claims", "arithmetic", "tests"]
HEX64 = re.compile(r"^[0-9a-f]{64}$")
UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z$")

_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)


def _eval_arith(expr: str):
    """Restricted arithmetic: numbers, + - * / // % **, parentheses. No names, no calls."""
    node = ast.parse(expr, mode="eval")

    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, _OPS):
            a, b = walk(n.left), walk(n.right)
            op = n.op
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                return a * b
            if isinstance(op, ast.Div):
                return a / b
            if isinstance(op, ast.FloorDiv):
                return a // b
            if isinstance(op, ast.Mod):
                return a % b
            if isinstance(op, ast.Pow):
                if abs(b) > 64:
                    raise ValueError("exponent too large")
                return a ** b
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = walk(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        raise ValueError(f"disallowed expression element: {ast.dump(n)[:60]}")

    return walk(node)


def check(path: str):
    errs, warns = [], []
    try:
        with open(path) as fh:
            r = json.load(fh)
    except (OSError, ValueError) as e:
        return {"path": path, "ok": False, "errors": [f"unreadable: {e}"], "warnings": []}

    for k in REQUIRED:
        if k not in r:
            errs.append(f"missing key: {k}")
    if errs:
        return {"path": path, "ok": False, "errors": errs, "warnings": warns}

    if r["receipt"] != "t64.slm.sim-receipt.v1":
        errs.append(f"wrong receipt type: {r['receipt']!r}")
    cls = r["evidence_class"]
    if cls not in CLASSES:
        errs.append(f"bad evidence_class: {cls!r} (expected one of {sorted(CLASSES)})")
    if not UTC.match(str(r["created_utc"])):
        errs.append(f"created_utc not real UTC YYYY-MM-DDTHH:MMZ: {r['created_utc']!r}")

    sim = r["simulator"] or {}
    sha = str(sim.get("sha256", ""))
    if not HEX64.match(sha):
        errs.append("simulator.sha256 missing or not 64-hex")
    elif set(sha) == {"0"}:
        errs.append("simulator.sha256 is a placeholder (64 zeros); hash the code that ran")
    if not sim.get("name"):
        errs.append("simulator.name missing")

    for i, c in enumerate(r["claims"] or []):
        for k in ("metric", "value", "unit", "basis"):
            if k not in c:
                errs.append(f"claims[{i}] missing {k}")
                continue
        if c.get("basis") not in ("modeled", "measured"):
            errs.append(f"claims[{i}].basis must be modeled|measured, got {c.get('basis')!r}")
        if c.get("basis") == "measured" and cls not in MEASURED_CLASSES:
            errs.append(f"claims[{i}] is 'measured' under {cls}: simulator numbers are "
                        "'modeled' regardless of calibration")

    for i, a in enumerate(r["arithmetic"] or []):
        try:
            got = _eval_arith(str(a["expr"]))
        except Exception as e:  # noqa: BLE001 - any eval failure is a receipt failure
            errs.append(f"arithmetic[{i}] {a.get('expr')!r} rejected: {e}")
            continue
        claimed = a.get("claimed")
        if claimed is None:
            errs.append(f"arithmetic[{i}] has no claimed value")
        elif abs(float(got) - float(claimed)) > max(1e-9, abs(float(claimed)) * 1e-9):
            errs.append(f"arithmetic[{i}] {a['expr']} = {got!r}, receipt claims {claimed!r}")

    if cls == "SIM-CALIBRATED":
        cal = r.get("calibration") or {}
        src = cal.get("source_receipt")
        if not src:
            errs.append("SIM-CALIBRATED without calibration.source_receipt")
        elif not os.path.exists(src):
            errs.append(f"calibration.source_receipt not found: {src}")
        if not (cal.get("params") or []):
            errs.append("SIM-CALIBRATED without calibration.params")

    if cls == "PHYSICAL":
        res = r.get("resources") or {}
        for k in ("sc64_session_id", "rom_sha256", "gpu_lease_id"):
            if not res.get(k):
                errs.append(f"PHYSICAL without resources.{k} (console has one owner)")
        if res.get("rom_sha256") and not HEX64.match(str(res["rom_sha256"])):
            errs.append("resources.rom_sha256 not 64-hex")

    tests = r["tests"] or []
    if not tests:
        errs.append("no tests listed")
    for i, t in enumerate(tests):
        if t.get("status") != "pass":
            errs.append(f"tests[{i}] ({t.get('name')!r}) status={t.get('status')!r}, not pass")
        if not t.get("cmd"):
            warns.append(f"tests[{i}] has no cmd; the result is not reproducible from the receipt")

    if cls.startswith("SIM") and not (r.get("resources") or {}).get("host"):
        warns.append("resources.host empty; state which host produced the numbers")

    return {"path": path, "ok": not errs, "errors": errs, "warnings": warns,
            "evidence_class": cls, "claims": len(r["claims"] or []),
            "arithmetic": len(r["arithmetic"] or [])}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("receipts", nargs="+")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    out = [check(p) for p in a.receipts]
    for r in out:
        print(("PASS  " if r["ok"] else "FAIL  ") + r["path"])
        for e in r["errors"]:
            print("   ! " + e)
        for w in r["warnings"]:
            print("   ~ " + w)
    ok = all(r["ok"] for r in out)
    print(f"\n{sum(1 for r in out if r['ok'])}/{len(out)} receipts accepted")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"checker": "t64.slm.sim-receipt.v1", "results": out, "ok": ok},
                      fh, indent=1)
        print("wrote", a.json)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
