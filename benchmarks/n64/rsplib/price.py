#!/usr/bin/env python3
"""Price page splits against per-token call traces (SIM; run from anywhere).

Enumerates every way of grouping the units of catalog.json into pages and
reports page loads per token for one trace under two ownership patterns:

  persistent  the window survives from call to call (rspq overlays, or one
              sequencer list spanning the calls): load only on a page change
  per-launch  one sequencer launch per kernel call (trace "calls" per
              matvec): every call loads its page

Load time is codesign/tick_e2e/imem_paging.py ImemPageModel "pager".  It
prices the page DMA only: not the CPU launch, the resident/DMEM upload, the
rspq overlay switch bookkeeping, or any overlap with other work.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from codesign.tick_e2e.imem_paging import ImemPageModel  # noqa: E402

TICKS_PER_US = 46.875
WINDOWS = {"seq": 4096 - 320, "rspq": 4096 - 648}


def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        for i, group in enumerate(p):
            yield p[:i] + [[first, *group]] + p[i + 1:]
        yield [[first], *p]


def page_bytes(cat, units):
    drivers, blocks = set(), set()
    for u in units:
        drivers.add(cat["units"][u]["driver"])
        blocks.update(cat["units"][u]["blocks"])
    n = cat["stub_bytes"] * len(units) + sum(cat["drivers"][d] for d in drivers) + sum(cat["blocks"][b] for b in blocks)
    return (n + 7) & ~7


def price(cat, pages, calls, model):
    size = [page_bytes(cat, p) for p in pages]
    where = {u: i for i, p in enumerate(pages) for u in p}
    seq = [where[c["unit"]] for c in calls]
    # tokens repeat, so the page in the window before call 0 is the last one used
    switched = [pg for i, pg in enumerate(seq) if pg != seq[i - 1]]
    us = lambda pgs: sum(model.predict_ticks(size[i]) for i in pgs) / TICKS_PER_US
    each = [pg for pg, c in zip(seq, calls) for _ in range(c["calls"])]
    return {"pages": ["+".join(u.rsplit("_", 1)[-1] for u in p) for p in pages], "bytes": size,
            "fits": [name for name, w in WINDOWS.items() if max(size) <= w],
            "persistent_loads": len(switched), "persistent_us": us(switched),
            "per_launch_us": us(each)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=HERE / "catalog.json")
    ap.add_argument("--trace", type=Path, nargs="*", default=sorted((HERE / "traces").glob("*.json")))
    args = ap.parse_args()
    cat = json.loads(args.catalog.read_text())
    for plan in cat["seq_plans"].values():
        for page in plan["pages"]:
            if page_bytes(cat, page["units"]) != page["bytes"]:
                raise SystemExit(f"catalog size model disagrees with the linked page {page['units']}")
    model = ImemPageModel().fit("pager")
    for path in args.trace:
        trace = json.loads(path.read_text())
        print(f"\n{trace['model']}: {len(trace['per_token'])} matvecs, {sum(c['calls'] for c in trace['per_token'])} kernel calls per token; SIM page-load us/token")
        print(f"  {'pages':28s} {'bytes':18s} {'fits':9s} {'loads':>5s} {'persistent':>10s} {'per-launch':>10s}")
        rows = [price(cat, p, trace["per_token"], model) for p in partitions(list(cat["units"]))]
        for r in sorted(rows, key=lambda r: (r["persistent_us"], r["per_launch_us"])):
            print(f"  {' | '.join(r['pages']):28s} {'/'.join(map(str, r['bytes'])):18s} {','.join(r['fits']) or '-':9s} "
                  f"{r['persistent_loads']:5d} {r['persistent_us']:10.1f} {r['per_launch_us']:10.1f}")


if __name__ == "__main__":
    main()
