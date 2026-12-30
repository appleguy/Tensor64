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


def _row(line, kind, fields, tag):
    keys = fields.split()
    match = re.fullmatch(f"{tag},"+kind+"".join(f",{k}=([0-9]+)" for k in keys), line)
    if not match:
        raise ValueError(f"{tag} malformed {kind}")
    return dict(zip(keys, map(int, match.groups()), strict=True))


def _session(result, rows, tag):
    phases = result["phases"]
    if len(rows) != len(phases)+2:
        raise ValueError(f"{tag} requires a boundary on both sides of every phase")
    edges = [_row(s, "SESSION_EDGE", EDGE, tag) for s in rows[:-1]]
    total = _row(rows[-1], "SESSION", TOTAL, tag)
    if any(edges[0].values()):
        raise ValueError(f"{tag} nonempty initial boundary")
    publish = wait = 0
    for i, (p, before, after) in enumerate(zip(phases, edges[:-1], edges[1:], strict=True)):
        d = {k:after[k]-before[k] for k in after}
        if after["i"] != i+1 or min(d.values()) < 0:
            raise ValueError(f"{tag} regressed or misplaced boundary")
        rolling = p.get("ring", {})
        count = p["sd_calls"]
        singles = count-rolling.get("posted", 0)
        size = p["sd_bytes"]-rolling.get("bytes", 0)
        if ((d["posted"], d["head"], d["joined"]) != (count,)*3 or
                (d["singletons"], d["bytes"]) != (singles, size)):
            raise ValueError(f"{tag} SD demand or incomplete prefix")
        paid = rolling.get("publish", 0)
        exposed = rolling.get("wait", 0)
        if (paid+d["select"] != p["rail"]["select"] or
                exposed+d["wait"] != p["rail"]["sd"] or
                bool(d["wait"]) != bool(singles) or (singles and not d["select"])):
            raise ValueError(f"{tag} inconsistent singleton or rolling clocks")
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
        raise ValueError(f"{tag} session totals disagree with boundaries")
    # Open precedes sample(0). Finish follows the last sample and includes
    # the one settle. All incremental wait and select clocks are nested.
    ids = result["ids"]
    if (not 0 < total["setup"] <= ids["setup"] or
            not result["hz"]//200 <= total["settle"] <= total["finish"] <= ids["finish"] or
            total["refresh"] * 4 * result["hz"] > ids["total"]):
        raise ValueError(f"{tag} lifecycle clocks")
    result["session_edges"] = edges
    result["session"] = total
    return result


def _validate_session(lines, physical, tag, landings, *, early_pi=False,
                      attention_handoffs=(), prompt=23, tiles=(), placement_pin=None,
                      suffix_early=None, q6_down=False, dense_early=True, rolling=True,
                      transition=False, head_only=False, decision_cap=None, native_retained=False,
                      serial_head=False):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [r.strip() for r in lines if r.startswith("TB") and r[4:5] == ","]
    if any(not r.startswith(f"{tag},") for r in rows):
        raise ValueError(f"{tag} foreign tag")
    start = next((i for i,r in enumerate(rows) if r.startswith(f"{tag},SESSION_EDGE,")), -1)
    stop = next((i for i,r in enumerate(rows) if r.startswith(f"{tag},DCACHE,")), -1)
    end = len(rows)-3
    if not 0 < start < stop < end or not rows[start-1].startswith(f"{tag},RPI,"):
        raise ValueError(f"{tag} requires SESSION between RPI and DCACHE")
    result = ring(rows[:start]+rows[end:], physical, tag, tag.encode().hex(),
                  rolling=rolling, early_pi=early_pi, continuous=True, landings=landings,
                  attention_handoffs=attention_handoffs, prompt=prompt, tiles=tiles,
                  placement_pin=placement_pin, suffix_early=suffix_early, dense_early=dense_early,
                  transition=transition, head_only=head_only, decision_cap=decision_cap,
                  serial_head=serial_head)
    _bind(result, iter(rows[stop:end]), landings == 2 and not transition, landings=landings,
          prompt=prompt, q6_down=q6_down, tiles=tiles, transition=transition, head_only=head_only,
          native_retained=native_retained)
    return _session(result, rows[start:stop], tag)


def validate(lines, *, physical=True):
    return _validate_session(lines, physical, "TBML", 2)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
