#!/usr/bin/env python3
"""Classifier + strict verifier for hang_recovery_v1 captures.

A capture directory holds ``usb.log`` (raw guest log, segment marker lines
start with ``# segment``) and ``summary.json`` written by
scripts/test_hang_recovery_physical.py. Usage:
    verify_capture.py <capture_dir>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

KINDS = ("spin_irq", "rsp_spin", "rsp_dma_spin", "pi_dma_loop", "spin_irq_off")
OUTCOMES = ("recovered", "recovered_late", "not_recovered", "missing_enter")
TIME_FIELDS = ("t_upload_done", "t_enter", "t_send", "t_echo", "t_next_line",
               "t_identify")
KIND_FIELDS = ("kind", "outcome", "echo_ok", "echo_source", "identify_ok",
               "times", "lines", "next_line")
LINE_RE = re.compile(r"T64HANG,([A-Z_]+),kind=([a-z_]+)")


def parse_events(lines):
    """lines: iterable of text; returns [(event, kind, text)] for T64HANG lines."""
    out = []
    for text in lines:
        m = LINE_RE.search(text)
        if m:
            out.append((m.group(1), m.group(2), text.strip()))
    return out


def classify(events, echo_ok):
    """events: parsed events seen AFTER the host sent REBOOT (post-send log).

    recovered      echo ok, REBOOTED seen, no EXPIRED
    recovered_late echo ok (or REBOOTED seen), REBOOTED seen, but EXPIRED
                   preceded it (hang bound ran out / interrupts re-enabled)
    not_recovered  no echo; any REBOOTED came from the guest's own bounded
                   self-reboot or never came
    """
    names = [e[0] for e in events]
    rebooted = "REBOOTED" in names
    expired = "EXPIRED" in names
    if echo_ok and rebooted:
        return "recovered_late" if expired else "recovered"
    if rebooted and not expired:
        return "recovered"  # reboot observed, ack missing (flagged in summary)
    return "not_recovered"


def verify_order(kind, events):
    """Per-kind line-order check over the full ordered event list."""
    errs = []
    names = [e[0] for e in events if e[1] == kind]
    if "ARMED" not in names:
        return [f"{kind}: no ARMED line"]
    if "ENTER" not in names:
        return [f"{kind}: no ENTER line"]
    if names.index("ARMED") > names.index("ENTER"):
        errs.append(f"{kind}: ENTER before ARMED")
    for ev in ("EXPIRED", "REBOOTED"):
        if ev in names and names.index(ev) < names.index("ENTER"):
            errs.append(f"{kind}: {ev} before ENTER")
    return errs


def verify_summary(summary, log_text=""):
    errs = []
    if summary.get("schema") != "t64_hang_recovery_v1":
        errs.append("bad or missing schema")
    kinds = summary.get("kinds")
    if not isinstance(kinds, list) or not kinds:
        return errs + ["no kinds"]
    for rec in kinds:
        for f in KIND_FIELDS:
            if f not in rec:
                errs.append(f"{rec.get('kind', '?')}: missing field {f}")
        kind = rec.get("kind")
        if kind not in KINDS:
            errs.append(f"unknown kind {kind}")
            continue
        outcome = rec.get("outcome")
        if outcome not in OUTCOMES:
            errs.append(f"{kind}: bad outcome {outcome}")
        times = rec.get("times", {})
        required = list(TIME_FIELDS)
        if outcome == "missing_enter":
            required = ["t_upload_done"]
        for f in required:
            if f not in times:
                errs.append(f"{kind}: missing time field {f}")
            elif times[f] is None and not (
                    f in ("t_echo", "t_next_line", "t_identify") and
                    outcome in ("not_recovered", "missing_enter")):
                errs.append(f"{kind}: time field {f} is null")
        events = parse_events(l["text"] for l in rec.get("lines", []))
        if outcome != "missing_enter":
            errs.extend(verify_order(kind, events))
        names = [e[0] for e in events]
        if outcome in ("recovered", "recovered_late") and "REBOOTED" not in names:
            errs.append(f"{kind}: {outcome} without REBOOTED line")
        if outcome == "recovered" and "EXPIRED" in names:
            errs.append(f"{kind}: recovered but EXPIRED present")
        if outcome == "recovered_late" and "EXPIRED" not in names:
            errs.append(f"{kind}: recovered_late without EXPIRED line")
        if log_text:
            for l in rec.get("lines", []):
                if l["text"].strip() and l["text"].strip() not in log_text:
                    errs.append(f"{kind}: line not in usb.log: {l['text'][:60]}")
                    break
    return errs


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    d = Path(argv[1])
    summary = json.loads((d / "summary.json").read_text())
    log = (d / "usb.log").read_text(errors="replace") if (d / "usb.log").exists() else ""
    errs = verify_summary(summary, log)
    for e in errs:
        print(f"FAIL: {e}")
    print("OK" if not errs else f"{len(errs)} error(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
