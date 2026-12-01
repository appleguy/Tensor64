#!/usr/bin/env python3
"""SCO-299 step 1: read-only authenticated Runpod re-verification (owner restricted key).

Reads account/billing/pods/volumes/subscription only. Never creates, deletes or
mutates anything; never prints the key or raw provider bodies. Writes one
redacted receipt to the campaign dir with a UTC timestamp.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
KEY_FILE = Path("/Volumes/NVM/AI Agent Runtime/state/runpod/api_key")
OUT_DIR = Path("/Volumes/NVM/Paperclip/workspaces/tensor64/sco299/campaign-20261101")


def call(key: str, path: str):
    req = urllib.request.Request(API + path, method="GET",
                                 headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw_truncated": raw[:200].decode("utf8", "replace")}
    except Exception as e:
        return 0, {"error": str(e)}


def redact(obj):
    """Keep structure, blank any key-like or token-like string values."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(v, str) and any(s in k.lower() for s in ("key", "token", "secret")) and len(v) > 8:
                out[k] = "<redacted>"
            else:
                out[k] = redact(v)
        return out
    if isinstance(obj, list):
        return [redact(x) for x in obj]
    return obj


def main() -> int:
    if not KEY_FILE.exists():
        print("KEY_ABSENT")
        return 2
    key = KEY_FILE.read_text().strip()
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    receipt = {
        "label": "UNCLEAN",
        "purpose": "SCO-299 step 1: re-verify existing connected account and fresh charge baseline (read-only)",
        "observed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "key_file_mtime_utc": dt.datetime.fromtimestamp(KEY_FILE.stat().st_mtime, dt.timezone.utc).isoformat(),
        "reads": {},
    }
    paths = {
        "account": "/account",
        "billing": "/billing",
        "pods": "/pods",
        "volumes": "/volume",
        "subscription": "/subscription",
    }
    for name, p in paths.items():
        status, body = call(key, p)
        receipt["reads"][name] = {"http_status": status, "body": redact(body) if isinstance(body, (dict, list)) else body}
    out = OUT_DIR / f"reverify-{now}-UNCLEAN.json"
    out.write_text(json.dumps(receipt, indent=1))
    out.chmod(0o600)
    # Compact console summary (no raw bodies)
    summary = {}
    for name, r in receipt["reads"].items():
        b = r["body"]
        if name == "billing" and isinstance(b, dict):
            summary[name] = {k: b.get(k) for k in ("balance", "billingMode", "autoPay", "currency") if k in b}
        elif name == "account" and isinstance(b, dict):
            summary[name] = {k: b.get(k) for k in ("id", "email", "balance") if k in b}
            if "email" in summary[name]:
                e = summary[name]["email"]
                summary[name]["email"] = (e[:1] + "***" + e[-3:]) if isinstance(e, str) and "@" in e else "<redacted>"
        elif name in ("pods", "volumes") and isinstance(b, dict):
            items = b.get("pods") if name == "pods" else b.get("volumes")
            summary[name] = {"count": len(items) if isinstance(items, list) else "n/a",
                             "ids": [i.get("id") for i in items] if isinstance(items, list) else None}
        elif name == "subscription" and isinstance(b, dict):
            summary[name] = {"present": True, "keys": sorted(b.keys())[:12]}
        else:
            summary[name] = {"http_status": r["http_status"]}
    print(json.dumps(summary, indent=1))
    print(f"RECEIPT={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
