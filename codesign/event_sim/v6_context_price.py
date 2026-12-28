"""Ordered V6QX context sweep. All Count intervals belong to one measured wall.

Keep physical samples separate from any interpolation. The c34 control runs
the original fixed-trip reader in the same image. The two diagnostics carry
extra stamps and are excluded from all lean differences and medians.
"""
from statistics import mean, median

from .v6_layer_price import attribute, observation, span
from .v6_qkv_price import PER_MS


LIVE = (4, 16, 32, 34, 48, 64, 65, 96, 127, 128)
FORWARD = [("t", n) for n in LIVE]
FORWARD.insert(4, ("c", 34))
LEAN = (FORWARD + FORWARD[::-1]) * 2
DIAG = [("t", 34), ("t", 65)]
KEYS = ("total", "qkv", "after_qkv", "rotary_append_poll", "reader",
        "o_prep", "o_stream", "nonreader", "maintenance", "with_pre")


def _verify(r):
    plan = dict(layer=3, lives="/".join(map(str, LIVE)), passes=4, diag_first=len(LEAN),
                low=0x15d3e0, high=0x0b9420, qkv_lens=24, qkv_bytes=611328, o_lens=13, o_bytes=312576)
    if (not r.get("timing_usable") or r["mode"] != "image_c"
            or r["terminal"] != "V6QX,END,mode=image_c,cases=46,errors=0,restored=1"
            or r["plan"] != plan or r["boot"] != dict(build="v6qx28", memory=8388608, schema=1, cases=46)
            or r["measured_ids"] != list(range(44)) or r["diagnostic_ids"] != [44, 45]
            or len(r["cases"]) != 46 or r["preflight"] != dict(raw_words=384, raw_bad=0, guard_bad=0, ok=1)):
        raise ValueError("expected complete V6QX layer 3 physical capture")
    lease = r["lease"]
    if (lease["land"] != span(lease["start"], lease["land_end"])
            or lease["scratch"] != span(lease["land_end"], lease["scratch_end"])
            or lease["total"] != lease["land"] + lease["scratch"]
            or (lease["land_lines"], lease["scratch_lines"], lease["frame"]) != (14872, 1536, 81920)
            or not (0 < lease["vi"] and lease["vi"] + lease["frame"] <= lease["heap"] <= plan["high"]-64)):
        raise ValueError("wrong two-plane ownership or lease cost")


def _diag(case):
    d = attribute(case)
    q, o = d["qkv"], d["parts"]
    if sum(q["parts"].values()) != case["qkv"] or sum(o.values()) != case["after_qkv"]:
        raise ValueError("nonadditive diagnostic")
    pieces = q["pi"] + d["o_pi"]
    # LEN→join can include arbitrary useful work. No wire end is inferred.
    d["joins"] = dict(busy_count=sum(p["busy"] for p in pieces),
                      busy_wait=sum(p["idle"]-p["join"] for p in pieces if p["busy"]),
                      idle_check=sum(p["idle"]-p["join"] for p in pieces if not p["busy"]),
                      tag_visits=sum(p["cache_lines"] for p in pieces))
    phase = case["phase"]
    fences = [(span(case["qkv_end"], phase[k]), label)
              for k, label in (("attention", "post-append"), ("prep", "post-reader"), ("o", "post-prep"))]
    for piece in d["o_pi"]:
        piece["join_phase"] = next((label for t, label in fences if piece["clear"] < t), "output")
    return d


def _geometry(d):
    return [(p["band"], p["src"], p["dst"], p["offset"], p["size"], p["ready"], p["cache_lines"])
            for p in d["qkv"]["pi"] + d["o_pi"]]


def context(r):
    """Score the physical result already decoded by v6_qkv_context_log."""
    from .v6_layer_window import middle

    _verify(r)
    lease = r["lease"]
    rows = []
    for i, (impl, live) in enumerate(LEAN + DIAG):
        c = r["cases"][i]
        if (c["reader"], c["live"]) != (impl, live):
            raise ValueError(f"wrong V6QX order at {i}")
        s = observation(c, i, "r", diag_first=len(LEAN))
        rows.append(dict(s, live=live, reader_impl=impl, pass_index=i//11 if i < len(LEAN) else None,
                         rotary_append_poll=s["rotary"]+s["append_poll"], nonreader=s["total"]-s["reader"]))
    lean = rows[:len(LEAN)]
    terms = [k for k in lean[0] if k not in ("id", "seed", "arm", "reader_impl", "live", "pass_index")]
    metrics = dict(lease_total=lease["total"], layer=3, bytes=923904, lens=37,
                   pre_lines=560, weight_lines=0, o_lines=96, lean=len(lean))
    series, curves = {}, {"t": {}, "c": {}}
    aligned = {"t": {}, "c": {}}
    for impl, live in FORWARD:
        name = impl + str(live)
        visits = series[name] = [s for s in lean if (s["reader_impl"], s["live"]) == (impl, live)]
        cell = curves[impl][str(live)] = {k: median(s[k] for s in visits) for k in terms}
        aligned[impl][str(live)] = middle(visits, "r")
        for k in KEYS:
            metrics[name+"_"+k] = cell[k]
        for k in ("reader", "total"):
            values = [s[k] for s in visits]
            cell[k+"_mean"] = mean(values)
            cell[k+"_min"] = min(values)
            cell[k+"_max"] = max(values)
    pairs = {}
    for a, b in (("c34", "t34"), ("t65", "t64"), ("t128", "t4")):
        key = a+"_minus_"+b
        pairs[key] = [dict(ids=[x["id"], y["id"]], seed=x["seed"], pass_index=x["pass_index"],
                           **{k: x[k]-y[k] for k in terms})
                      for x, y in zip(series[a], series[b], strict=True)]
        for k in KEYS:
            metrics[key+"_"+k] = median(x[k] for x in pairs[key])
        metrics[key+"_total_ms"] = metrics[key+"_total"]/PER_MS
    diag = {f"t{c['live']}": _diag(c) for c in r["cases"][len(LEAN):]}
    if _geometry(diag["t34"]) != _geometry(diag["t65"]):
        raise ValueError("different PI paths at 34 and 65")
    for name, d in diag.items():
        metrics.update({name+"_diag_"+k: v for k, v in d["joins"].items()})
        metrics[name+"_diag_o_busy"] = d["busy"]
        metrics[name+"_diag_qkv_busy"] = d["qkv"]["busy_joins"]
    return dict(metrics=metrics, samples=lean, curves=curves, middle=aligned, pairs=pairs, lease=lease,
                diagnostic=diag, diagnostic_samples=rows[len(LEAN):],
                scope=("Reduced L3. Four mirrored passes, median per term, paired signs left minus right. "
                       "All samples use maintenance arm r. Reader_impl c is fixed 34, t uses true length. "
                       "Middle preserves total by rounding cumulative boundaries of the central two walls. "
                       "One physical wall from joined Q0/V0 through O11. Append includes the checkpoint. "
                       "Setup, PRE and once-only lease are distinct. No interpolation or seam smoothing. "
                       "Diagnostics use separate runs with QKV relative to start and O relative to qkv_end. "
                       "Busy join to idle includes polling, not an independent wire duration."))


def compare(scored, tiles, layer):
    """Backtest the earlier V6QL point and ratio calendars on observed reader lengths."""
    from .v6_kv_append_price import TILE_ROM, TILE_TARGET, interpolate
    from .v6_layer_window import middle
    from .v6_stream_price import PINS

    data = (scored, tiles, layer)
    for record, target in zip(data, ("v6-qkv-context", "v6-attention-tiles", "v6-qkv-layer")):
        if record["target"] != target or record["evidence"] != "MEASURED-PHYS" or record["hz"] != 46875000:
            raise ValueError("need the three scored physical panels")
        if record["rom_zhash"] != (TILE_ROM if target == TILE_TARGET else PINS[target]):
            raise ValueError("wrong panel pin")
    old = middle(layer["samples"], "r")
    isolated34 = interpolate(tiles, "t", 34)
    rows = {}
    for live in LIVE:
        n = str(live)
        isolated = interpolate(tiles, "t", live)
        point = old["reader"] if live == 34 else isolated
        ratio = round(isolated*old["reader"]/isolated34) if live <= 64 else isolated
        t = scored["middle"]["t"][n]
        rows[n] = dict(isolated=isolated, point=point, ratio=ratio, dynamic=t["reader"],
                       minus_point=t["reader"]-point, minus_ratio=t["reader"]-ratio,
                       nonreader=t["total"]-t["reader"])
    return dict(v6ql=old, c34=scored["middle"]["c"]["34"], rows=rows)


if __name__ == "__main__":
    from argparse import ArgumentParser
    import json
    from pathlib import Path

    cli = ArgumentParser(description=compare.__doc__)
    for key in ("context", "tiles", "layer"):
        cli.add_argument(key, type=Path)
    print(json.dumps(compare(*(json.loads(p.read_text()) for p in vars(cli.parse_args()).values())), indent=2))


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.267
