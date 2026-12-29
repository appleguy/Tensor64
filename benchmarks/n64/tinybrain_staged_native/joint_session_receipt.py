"""TBML. One guarded LIST from before tb_init through final handback."""
import re

try:
    from tinybrain_joint_mixed_issue_log import _bind, ring
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    mixed = run_path(str(Path(__file__).with_name("mixed_issue_receipt.py")))
    _bind, ring = mixed["_bind"], mixed["ring"]


EDGE = "i posted head joined singletons bytes select wait refresh"
TOTAL = ("open close posted head joined singletons bytes wraps refresh setup "
         "publish wait singleton_select singleton_wait finish settle")


def _row(line, kind, fields):
    keys = fields.split()
    match = re.fullmatch("TBML,"+kind+"".join(f",{k}=([0-9]+)" for k in keys), line)
    if not match:
        raise ValueError(f"TBML malformed {kind}")
    return dict(zip(keys, map(int, match.groups()), strict=True))


def _session(result, rows):
    phases = result["phases"]
    if len(rows) != len(phases)+2:
        raise ValueError("TBML requires a boundary on both sides of every phase")
    edges = [_row(s, "SESSION_EDGE", EDGE) for s in rows[:-1]]
    total = _row(rows[-1], "SESSION", TOTAL)
    if any(edges[0].values()):
        raise ValueError("TBML nonempty initial boundary")
    publish = wait = 0
    for i, (p, before, after) in enumerate(zip(phases, edges[:-1], edges[1:], strict=True)):
        d = {k:after[k]-before[k] for k in after}
        if after["i"] != i+1 or min(d.values()) < 0:
            raise ValueError("TBML regressed or misplaced boundary")
        rolling = p.get("ring", {})
        count = p["sd_calls"]
        singles = count-rolling.get("posted", 0)
        size = p["sd_bytes"]-rolling.get("bytes", 0)
        if ((d["posted"], d["head"], d["joined"]) != (count,)*3 or
                (d["singletons"], d["bytes"]) != (singles, size)):
            raise ValueError("TBML SD demand or incomplete prefix")
        paid = rolling.get("publish", 0)
        exposed = rolling.get("wait", 0)
        if (paid+d["select"] != p["rail"]["select"] or
                exposed+d["wait"] != p["rail"]["sd"] or
                bool(d["wait"]) != bool(singles) or (singles and not d["select"])):
            raise ValueError("TBML inconsistent singleton or rolling clocks")
        publish += paid
        wait += exposed
        p["singleton"] = dict(calls=singles, bytes=size, select=d["select"],
                              wait=d["wait"], refresh=d["refresh"])
    last = edges[-1]
    if (total["open"] != 1 or total["close"] != 1 or
            any(total[k] != last[k] for k in ("posted","head","joined","singletons","bytes","refresh")) or
            total["posted"] != result["state"]["stages"] or total["wraps"] != last["posted"]//64 or
            total["publish"] != publish or total["wait"] != wait or
            total["singleton_select"] != last["select"] or total["singleton_wait"] != last["wait"]):
        raise ValueError("TBML session totals disagree with boundaries")
    # Open precedes sample(0). Finish follows the last sample and includes
    # the one settle. All incremental wait and select clocks are nested.
    ids = result["ids"]
    if (not 0 < total["setup"] <= ids["setup"] or
            not result["hz"]//200 <= total["settle"] <= total["finish"] <= ids["finish"] or
            total["refresh"] * 4 * result["hz"] > ids["total"]):
        raise ValueError("TBML lifecycle clocks")
    result["session_edges"] = edges
    result["session"] = total
    return result


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5] == ","]
    if any(not r.startswith("TBML,") for r in rows):
        raise ValueError("TBML foreign tag")
    start = next((i for i,r in enumerate(rows) if r.startswith("TBML,SESSION_EDGE,")), -1)
    stop = next((i for i,r in enumerate(rows) if r.startswith("TBML,DCACHE,")), -1)
    end = len(rows)-3
    if not 0 < start < stop < end or not rows[start-1].startswith("TBML,RPI,"):
        raise ValueError("TBML requires SESSION between RPI and DCACHE")
    result = ring(rows[:start]+rows[end:], physical, "TBML", "54424d4c",
                  rolling=True, early_pi=False, continuous=True)
    _bind(result, iter(rows[stop:end]), True)
    return _session(result, rows[start:stop])


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
