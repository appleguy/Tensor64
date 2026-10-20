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

KINDS = ("spin_irq", "rsp_spin", "rsp_dma_spin", "pi_dma_loop", "spin_irq_off",
         "pi_dma_wait", "pi_dma_poll", "pi_dma_gap", "pi_dma_idcheck")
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


LATE_ECHO_S = 1.0


def classify(events, echo_ok, echo_latency_s=None):
    """events: parsed events seen AFTER the host sent REBOOT (post-send log).

    REBOOTED is printed only on the boot after a reboot that the guest did not
    request itself (marker still ARMED); the bounded self-reboot path sets the
    marker to EXPIRED first, so that boot prints IDLE,after=expired instead.
    recovered      REBOOTED seen, no EXPIRED, echo (if timed) within LATE_ECHO_S
    recovered_late REBOOTED seen, but EXPIRED preceded it or the echo was late
                   (interrupts disabled until the window ended)
    not_recovered  no REBOOTED (self-reboot via the bound, or nothing)
    """
    names = [e[0] for e in events]
    if "REBOOTED" not in names:
        return "not_recovered"
    late = "EXPIRED" in names or (
        echo_ok and echo_latency_s is not None and echo_latency_s > LATE_ECHO_S)
    return "recovered_late" if late else "recovered"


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
        if outcome in ("recovered", "recovered_late", "not_recovered"):
            # The recorded outcome must be what the classifier gives from the logged lines + echo timing
            # (late = EXPIRED line or echo > LATE_ECHO_S; EXPIRED can be lost while the reader is detached).
            again = classify(events, rec.get("echo_ok"), rec.get("echo_latency_s"))
            if again != outcome:
                errs.append(f"{kind}: outcome {outcome} but lines/echo classify as {again}")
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
