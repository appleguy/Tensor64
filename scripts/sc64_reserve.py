#!/usr/bin/env python3
"""Reserve the shared SC64 console for the next window (see SC64_DEVICE_SHARING_PROTOCOL.md).

  python3 scripts/sc64_reserve.py reserve --who sol7 --minutes 45   # waiting batches yield until expiry/release
  python3 scripts/sc64_reserve.py release --who sol7
  python3 scripts/sc64_reserve.py status
"""
from __future__ import annotations

import argparse
import json
import sys

from sc64_lock import LOCK_PATH, live_reservations, release_reservation, reserve_console


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reserve")
    r.add_argument("--who", required=True)
    r.add_argument("--minutes", type=float, required=True)
    rel = sub.add_parser("release")
    rel.add_argument("--who", required=True)
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "reserve":
        res = reserve_console(a.who, a.minutes)
        print(f"reserved for {res['who']} until {res['expires_local']}")
    elif a.cmd == "release":
        print("released" if release_reservation(a.who) else f"no reservation for {a.who}")
    else:
        try:
            holder = LOCK_PATH.read_text(encoding="utf-8").strip()
        except OSError:
            holder = ""
        print(json.dumps({"lock_holder": json.loads(holder) if holder.startswith("{") else (holder or None),
                          "reservations": live_reservations()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
