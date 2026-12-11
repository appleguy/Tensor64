#!/usr/bin/env python3
"""Diff the CDB3 per-stage probe lines between the host oracle and a guest log.

The probe build emits ASCII lines over the debug channel (guest) and to stderr
(host oracle):

    P,<prompt>,<pos>,<seq>,<stage>,<crc6>    stage end
    K,<prompt>,<pos>,<seq>,<crc6>            KV banks at S_KVSTORE
    M,<prompt>,<pos>,<seq>,<tag>,<crc6>      Engram sub-step
    PDONE,<prompt>,<seq>                     armed step complete

This tool groups both sides by prompt, compares line for line, and reports the
first mismatch of each prompt with the stage or mark name.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STAGE_NAMES = ["embed", "norm", "quant", "gemv", "epilogue", "rope", "kvstore", "aquant", "akey",
               "asoft", "aval", "afin", "act", "head", "argmax"]
MARK_NAMES = {1: "eng_pre", 2: "eng_q", 3: "eng_gemv", 4: "eng_norm", 5: "eng_add"}


def probe_lines(path: Path) -> list[str]:
    out = []
    for ln in path.read_text(errors="replace").splitlines():
        ln = ln.strip()
        if ln.startswith(("P,", "K,", "M,", "PDONE,")):
            out.append(ln)
    return out


def group(lines: list[str]) -> dict[int, list[str]]:
    g: dict[int, list[str]] = {}
    for ln in lines:
        try:
            p = int(ln.split(",")[1])
        except (IndexError, ValueError):
            continue
        g.setdefault(p, []).append(ln)
    return g


def describe(ln: str | None) -> str:
    if ln is None:
        return "<missing>"
    f = ln.split(",")
    if f[0] == "P" and len(f) == 5:
        i = int(f[3])
        return f"stage={STAGE_NAMES[i] if i < len(STAGE_NAMES) else i} pos={f[2]} crc={f[4]}"
    if f[0] == "M" and len(f) == 5:
        return f"mark={MARK_NAMES.get(int(f[3]), f[3])} pos={f[2]} crc={f[4]}"
    return ln


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host-dir", type=Path, required=True,
                    help="build dir containing c2k-host-oracle-20261210-p<N>.probe.log")
    ap.add_argument("--guest-log", type=Path, required=True, help="guest USB or Ares execution log")
    ap.add_argument("--summary", type=Path, required=True)
    a = ap.parse_args()

    host = {}
    for p in range(16):
        path = a.host_dir / f"c2k-host-oracle-20261210-p{p}.probe.log"
        if not path.exists():
            break
        host[p] = probe_lines(path)
    if not host:
        raise SystemExit("no host probe logs found")
    guest = group(probe_lines(a.guest_log))

    result = dict(host_dir=str(a.host_dir), guest_log=str(a.guest_log), prompts={},
                  passed=True)
    for p, hlines in sorted(host.items()):
        glines = guest.get(p, [])
        first = None
        for i in range(max(len(hlines), len(glines))):
            h = hlines[i] if i < len(hlines) else None
            g = glines[i] if i < len(glines) else None
            if h != g:
                first = dict(index=i, host=describe(h), guest=describe(g),
                             host_raw=h, guest_raw=g)
                break
        entry = dict(host_lines=len(hlines), guest_lines=len(glines), first_mismatch=first,
                     match=first is None and len(hlines) == len(glines))
        if not entry["match"]:
            result["passed"] = False
        result["prompts"][str(p)] = entry
    a.summary.write_text(json.dumps(result, indent=2) + "\n")
    for p, e in result["prompts"].items():
        state = "MATCH" if e["match"] else "MISMATCH"
        print(f"prompt {p}: {state} host={e['host_lines']} guest={e['guest_lines']}")
        if e["first_mismatch"]:
            m = e["first_mismatch"]
            print(f"  first mismatch at line {m['index']}: host {m['host']} | guest {m['guest']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
