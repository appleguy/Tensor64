#!/usr/bin/env python3
"""Read-only foreground sampler for the M2 (SCO-273).

Records which application is frontmost, how often it changes, and the person's keyboard/mouse idle
time while an attended, non-sending observation runs. It is the objective half of the control-isolation
proof: if the dedicated browser's bundle id never becomes frontmost and the front application never
changes during the observation, the observation did not take the person's foreground. It reads only
LaunchServices (`lsappinfo list`) and the HID idle counter; it reads no window text, no clipboard and
no file, and it sends no input.

  foreground_watch.py --seconds 120 --dedicated-bundle-id com.google.Chrome.beta --out watch.json
Exit status: 0 when the dedicated bundle id never became frontmost and the front application did not
change; 1 otherwise; 2 on a probe error.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seat_isolation_check as probe  # noqa: E402

REMOTE_SCRIPT = r'''
import re, subprocess, time
def run(*a):
    try:
        p = subprocess.run(list(a), capture_output=True, text=True, timeout=20)
        return p.returncode, p.stdout
    except Exception as exc:
        return 99, str(exc)
def front_app():
    rc, text = run("lsappinfo", "list")
    if rc != 0:
        return None
    entries, current = [], None
    for line in text.splitlines():
        m = re.match(r'\s*\d+\) "(.*)" ASN:\S+:\s*(\(in front\))?', line)
        if m:
            current = {"name": m.group(1), "in_front": bool(m.group(2)), "bundle_id": None}
            entries.append(current)
            continue
        b = re.match(r'\s+bundleID="(.*)"', line)
        if b and current is not None:
            current["bundle_id"] = b.group(1)
    front = next((e for e in entries if e["in_front"]), None)
    return {"name": front["name"], "bundle_id": front["bundle_id"]} if front else None
def idle():
    rc, out = run("sh", "-c", "ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {print int($NF/1000000000); exit}'")
    return int(out.strip()) if out.strip().isdigit() else None
start = time.time()
samples, transitions, last, seen, idle_min = 0, [], "unset", set(), None
while time.time() - start < CFG["seconds"]:
    front = front_app()
    key = None if front is None else (front["bundle_id"], front["name"])
    samples += 1
    if front is not None:
        seen.add(front["bundle_id"])
    if key != last:
        transitions.append({"t": round(time.time() - start, 2), "front": front})
        last = key
    if samples % 5 == 1:
        value = idle()
        if value is not None:
            idle_min = value if idle_min is None else min(idle_min, value)
    time.sleep(CFG["interval"])
print(json.dumps({"samples": samples, "seconds": round(time.time() - start, 1), "transitions": transitions,
                  "front_bundle_ids_seen": sorted(x for x in seen if x), "smallest_human_idle_seconds": idle_min}))
'''


def verdict(summary, dedicated_bundle_id):
    seen = summary.get("front_bundle_ids_seen") or []
    transitions = summary.get("transitions") or []
    return {
        "samples": summary.get("samples"),
        "dedicated_bundle_id_never_frontmost": summary.get("samples", 0) > 0 and dedicated_bundle_id not in seen,
        "front_application_did_not_change": summary.get("samples", 0) > 0 and len(transitions) <= 1,
        "front_changes": max(len(transitions) - 1, 0),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--dedicated-bundle-id", required=True)
    ap.add_argument("--out")
    ap.add_argument("--host", default=probe.HOST)
    ap.add_argument("--ssh", default="ssh")
    args = ap.parse_args(argv)
    cfg = {"seconds": args.seconds, "interval": args.interval}
    try:
        summary = json.loads(probe.run_remote(args.host, cfg, REMOTE_SCRIPT, ssh=args.ssh, timeout=args.seconds + 120))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": str(exc)[:500]}))
        return 2
    report = {"summary": summary, "verdict": verdict(summary, args.dedicated_bundle_id)}
    text = json.dumps(report, indent=2)
    if args.out:
        open(args.out, "w").write(text)
    print(text)
    v = report["verdict"]
    return 0 if v["dedicated_bundle_id_never_frontmost"] and v["front_application_did_not_change"] else 1


if __name__ == "__main__":
    sys.exit(main())
