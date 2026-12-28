"""Read a complete TinyBrain b18 answer transcript without enforcing a reply.

Ticks and sector-read counters nest inside one wall. The guest meters the
first choice as prefill and each later choice as decode. Greedy outputs and
pieces are observations, never inputs to this verifier.
"""
from collections import deque
import json
import re
import sys

PREFIX = "TBA,"
END_PREFIX = "TBA,END,"
FAST_PREFIX = "TBAF,"
FAST_END_PREFIX = "TBAF,END,"
Q4_PREFIX = "TBAQ,"
Q4_END_PREFIX = "TBAQ,END,"
OVERLAP_PREFIX = "TBAO,"
OVERLAP_END_PREFIX = "TBAO,END,"
SERIAL_PREFIX = "TBAZ,"
SERIAL_END_PREFIX = "TBAZ,END,"
PROMPT = (31899, 4, 25, 3276, 692, 272, 22436, 17436, 859, 276, 2529, 764,
          272, 16345, 304, 18330, 2929, 31957, 25, 7, 25, 5, 25)
BOOT = dict(build="tbans28", memory=8388608, context=128, prompt=len(PROMPT), model_bytes=239386336)
FAST_BOOT = dict(BOOT, build="tbaf28")
VOCAB = 32000
STOPS = (1, 7)
LIMIT = BOOT["context"] - len(PROMPT)
PHASES = ("mount", "init", "prefill", "decode", "piece", "cleanup")
METER = ("ticks", "calls", "sectors", "sd", "errors")
END_FIELDS = "mode reason generated positions infer total release reopen restored ok"
# Broad64 native.tsv b18. These are for comparison after validation only.
REFERENCE = (31928, 21661, 25, 7)
PIECES = ("41", "2068697665", "0a", "")


def _number(s, signed=False):
    # No whitespace, '+' signs, Unicode numerals or out-of-range totals.
    if len(s) > 20 or not re.fullmatch(r"-?[0-9]+" if signed else r"[0-9]+", s):
        raise ValueError("TBA invalid decimal counter")
    n = int(s)
    if not (-(1 << 31) <= n < (1 << 31) if signed else 0 <= n < (1 << 64)):
        raise ValueError("TBA counter out of range")
    return n


def _read(rows, tag, fields, prefix=PREFIX):
    fields = fields.split()
    raw = rows.popleft() if rows else ""
    parts = raw.split(",")
    if parts[:2] != [prefix[:-1], tag] or len(parts) != len(fields) + 2:
        raise ValueError(f"{prefix[:-1]} missing or malformed {tag}")
    item = {}
    for key, field in zip(fields, parts[2:]):
        k, sep, value = field.partition("=")
        if k != key or not sep or not value:
            raise ValueError(f"TBA wrong {tag} field {key}")
        if k in ("arm", "build", "name", "ids", "hex", "mode", "reason", "kind") or (tag == "PROMPT" and k == "id"):
            item[k] = value
        elif prefix in (OVERLAP_PREFIX, SERIAL_PREFIX) and (tag == "CONFIG" or
                (tag, k) in (("MAP", "scratch"), ("IDLE", "boot"), ("IDLE", "terminal"))):
            if not re.fullmatch(r"0x[0-9a-f]{8}", value):
                raise ValueError(f"TBAO invalid hex field {k}")
            item[k] = int(value, 16)
        else:
            item[k] = _number(value, signed=k in ("release", "reopen"))
    return item


def _meter(rows, tag, extra, prefix):
    row = _read(rows, tag, extra + " " + " ".join(METER), prefix)
    if (row["errors"] or row["sd"] > row["ticks"] or row["sectors"] < row["calls"]
            or (not row["calls"] and (row["sd"] or row["sectors"]))):
        raise ValueError(f"TBA inconsistent {tag} read meter")
    row["outside_read_ticks"] = row["ticks"] - row["sd"]
    return row


def _piece(rows, i, stop, prefix):
    p = _meter(rows, "PIECE", "i bytes", prefix)
    if p["i"] != i or p["bytes"] > 127 or (stop and (p["bytes"] or any(p[k] for k in METER))):
        raise ValueError("TBA invalid piece identity or size")
    raw = bytearray()
    while len(raw) < p["bytes"]:
        data = _read(rows, "DATA", "i off hex", prefix)
        want = min(48, p["bytes"] - len(raw))
        if (data["i"] != i or data["off"] != len(raw) or len(data["hex"]) != 2 * want
                or not re.fullmatch(r"[0-9a-f]+", data["hex"])):
            raise ValueError("TBA invalid DATA offset, length or bytes")
        raw.extend(bytes.fromhex(data["hex"]))
    if len(raw) != p["bytes"]:
        raise ValueError("TBA piece byte count mismatch")
    return dict(p, hex=raw.hex())


def _sum(parts):
    parts = tuple(parts)
    return {k: sum(row[k] for row in parts) for k in METER}


def _reference(ids, pieces):
    same = 0
    for lhs, rhs in zip(REFERENCE, ids):
        if lhs != rhs:
            break
        same += 1
    return dict(name="Broad64 native b18", ids=list(REFERENCE), pieces=list(PIECES),
                ids_equal=tuple(ids) == REFERENCE, equal_prefix=same,
                pieces_equal=tuple(pieces) == PIECES, bytes_equal="".join(pieces) == "".join(PIECES))


def _account(phases, tokens, end):
    """Compute disjoint partitions only. SD and reports are not extra phases."""
    groups = {"prefill": tokens[:1], "decode": tokens[1:], "piece": [t["piece"] for t in tokens]}
    for name, items in groups.items():
        if _sum(items) != {k: phases[name][k] for k in METER}:
            raise ValueError(f"TBA {name} token and stage meters disagree")
    inside = _sum(phases[k] for k in groups)
    outside = _sum(phases[k] for k in ("mount", "init", "cleanup"))
    infer_gap = end["infer"] - inside["ticks"]
    outer_gap = end["total"] - end["infer"] - outside["ticks"]
    if infer_gap < 0 or outer_gap < 0:
        raise ValueError("TBA nested wall is shorter than its parts")
    first = tokens[0] if tokens else None
    # render/format in CLOCK measures hex encoding after wall, whereas
    # the PIECE records cover vocabulary fetch and rendering inside infer.
    return dict(prompt_to_first_id_ticks=first["ticks"] if first else None,
                first_piece_ticks=first["piece"]["ticks"] if first else None,
                later_predictions=len(groups["decode"]), decode_ticks=phases["decode"]["ticks"],
                piece_ticks=phases["piece"]["ticks"], inference_meter=inside, other_meter=outside,
                reads={k: inside[k] + outside[k] for k in METER if k != "ticks"},
                read_bytes=(inside["sectors"] + outside["sectors"]) * 512,
                inference_gap_ticks=infer_gap, outer_gap_ticks=outer_gap,
                inference_total_ticks=end["infer"], wall_ticks=end["total"])


def _transport(rows, mode, phases, tokens):
    """Check the two arms against the same reads already billed by phase."""
    reads = {}
    for arm in ("native", "fast"):
        row = _read(rows, "READS", "arm calls sectors sd errors", FAST_PREFIX)
        if (row.pop("arm") != arm or row["errors"] or row["sectors"] < row["calls"]
                or bool(row["calls"]) != bool(row["sd"])
                or (not row["calls"] and row["sectors"])):
            raise ValueError(f"TBAF missing or inconsistent {arm} read meter")
        reads[arm] = row
    state = _read(rows, "FAST", "available restored error denied", FAST_PREFIX)
    if (state["available"] > 1 or state["restored"] != 1 or state["error"] or state["denied"]):
        raise ValueError("TBAF profile, transfer or handback failure")
    native, fast = reads["native"], reads["fast"]
    totals = _sum(phases.values())
    for key in METER[1:]:
        if native[key] + fast[key] != totals[key]:
            raise ValueError(f"TBAF read arms and phases disagree on {key}")
    if mode == "unsupported" and (state["available"] or totals["calls"]):
        raise ValueError("TBAF transport activity without a cart")

    # Filesystem traffic stays native. At least one sector is returned by
    # each successful call. Each eligible FAST call needs at least one
    # additional sector, with an upper bound of one 128 KiB staging slot.
    parts = [phases["init"], *tokens, *(t["piece"] for t in tokens)]
    eligible_calls = sum(min(p["calls"], p["sectors"] - p["calls"]) for p in parts)
    native_only = _sum([phases["mount"], phases["cleanup"],
                        *(p for p in parts if p["sectors"] == p["calls"])])
    if (not state["available"] and fast["calls"]
            or any(native[k] < native_only[k] for k in METER[1:])
            or fast["calls"] > eligible_calls
            or not 2 * fast["calls"] <= fast["sectors"] <= 256 * fast["calls"]):
        raise ValueError("TBAF impossible direct-read partition")
    used = bool(fast["calls"])
    return dict(reads=reads, fast=state, fast_used=used, fast_timing_usable=mode == "sd" and used)


def _overlap(rows, mode, phases, prefix):
    layout = _read(rows, "MAP", "scratch page guard max enabled", prefix)
    config = _read(rows, "CONFIG", "rom dd isv", prefix)
    traffic = _read(rows, "IO", "model sectors sdk sdk_sectors sd sd_sectors pi pi_bytes", prefix)
    edges = {}
    for kind in ("local", "matrix", "expert"):
        edge = _read(rows, "EDGE", "kind offers sd pi", prefix)
        if edge.pop("kind") != kind:
            raise ValueError("TBAO invalid edge order")
        edges[kind] = edge
    waits = _read(rows, "WAIT", "sd_polls pi_polls work tail drain", prefix)
    idle = _read(rows, "IDLE", "checked boot terminal guards idle error denied", prefix)
    transport = dict(layout=layout, config=config, traffic=traffic,
                     edges=edges, waits=waits, idle=idle)
    if mode == "sd":
        validate_overlap(transport, phases, serial=prefix == SERIAL_PREFIX)
    return dict(overlap=transport)


def validate_overlap(transport, phases, *, serial=False):
    """Require a closed r3 transport ledger before admitting physical timing."""
    layout, config, traffic, edges, waits, idle = (
        transport[key] for key in ("layout", "config", "traffic", "edges", "waits", "idle")
    )
    model = _sum([phases[k] for k in ("init", "prefill", "decode", "piece")])
    if layout != dict(scratch=0x02000000, page=131072, guard=512, max=254, enabled=1):
        raise ValueError("TBAO unexpected scratch map")
    if (config != dict(rom=0, dd=0, isv=0) or idle["checked"] != 1 or idle["guards"] != 1
            or idle["idle"] != 1 or idle["boot"] != idle["terminal"] or idle["error"] or idle["denied"]):
        raise ValueError("TBAO invalid configuration or failed teardown")
    if (traffic["model"] != model["calls"] or traffic["sectors"] != model["sectors"]
            or traffic["sdk"]+traffic["sd"] != traffic["model"]
            or traffic["sdk_sectors"]+traffic["sd_sectors"] != traffic["sectors"]
            or traffic["pi"] != traffic["sd"] or traffic["pi_bytes"] != 512*traffic["sd_sectors"]
            or any(not traffic[c] <= traffic[s] for c, s in
                   (("sdk", "sdk_sectors"), ("sd", "sd_sectors")))
            or traffic["sd_sectors"] > layout["max"]*traffic["sd"]
            or any(sum(e[k] for e in edges.values()) != traffic[k] for k in ("sd", "pi"))):
        raise ValueError("TBAO inconsistent logical or staged traffic")
    if serial and any(waits[key] for key in ("sd_polls", "pi_polls", "work", "tail")):
        raise ValueError("TBAZ unexpected asynchronous progress")
    if waits["drain"] > phases["cleanup"]["ticks"] or (
            waits["work"]+waits["tail"] > phases["prefill"]["ticks"]+phases["decode"]["ticks"]):
        raise ValueError("TBAO wait clocks exceed enclosing phases")


def _verify(lines, profile, *, prefix_override=None, build_override=None):
    """Consume exactly the TBA rows in order, including the dynamic END.

    A clean cap is a timed, truncated SD run. Host uses ns and file sectors.
    The unsupported-cart emulator path has no model or answer observations.
    Only a stopped SD run can set completed_sd_answer. The caller establishes
    physical provenance from the live capture and its ROM/readback checks.
    """
    rows = deque(lines)
    if not rows:
        raise ValueError("TBA missing answer")
    prefix = prefix_override or (FAST_PREFIX if profile else PREFIX)
    terminal = rows.pop()
    end = _read(deque([terminal]), "END", END_FIELDS, prefix)
    mode, reason, generated = end["mode"], end["reason"], end["generated"]
    modes = ("sd", "unsupported") if profile else ("sd", "host", "unsupported")
    if (mode not in modes or end["ok"] != 1 or end["restored"] != 1
            or end["release"] or end["reopen"] or end["positions"] != len(PROMPT) + generated
            or generated > LIMIT):
        raise ValueError("TBA invalid END or failed cleanup")
    if mode == "unsupported":
        if reason != "mount" or generated or end["infer"]:
            raise ValueError("TBA unexpected generation without a cart")
    elif not generated or reason not in ("stop", "cap") or (reason == "cap" and generated != LIMIT):
        raise ValueError("TBA incomplete answer or premature cap")

    boot = _read(rows, "BOOT", "build memory context prompt model_bytes hz", prefix)
    expected = dict(FAST_BOOT if profile else BOOT, hz=46_875_000)
    if build_override:
        expected["build"] = build_override
    if mode == "host":
        expected.update(memory=0, hz=1_000_000_000)
    if boot != expected:
        raise ValueError("TBA unexpected fixture or clock")
    prompt = _read(rows, "PROMPT", "id ids", prefix)
    if prompt["id"] != "b18" or prompt["ids"] != "/".join(map(str, PROMPT)):
        raise ValueError("TBA prompt changed")
    prompt["ids"] = list(PROMPT)
    phases = {}
    for name in PHASES:
        phase = _meter(rows, "PHASE", "name", prefix)
        if phase["name"] != name:
            raise ValueError("TBA wrong phase order")
        phases[name] = phase
    if mode == "unsupported":
        if any(phases["init"][k] for k in METER):
            raise ValueError("TBA model init without a cart")
    elif not phases["init"]["calls"] or not phases["init"]["sd"]:
        raise ValueError("TBA missing model initialization reads")

    tokens = []
    for i in range(generated):
        token = _meter(rows, "TOKEN", "i id", prefix)
        if (token["i"] != i or token["id"] >= VOCAB or not token["calls"] or not token["sd"]):
            raise ValueError("TBA invalid token or absent reader activity")
        stop = token["id"] in STOPS
        if stop != (reason == "stop" and i == generated - 1):
            raise ValueError("TBA contradicts native stop rule")
        token["piece"] = _piece(rows, i, stop, prefix)
        tokens.append(token)
    clock = _read(rows, "CLOCK", "samples min sum format", prefix)
    transport = _transport(rows, mode, phases, tokens) if profile else {}
    if prefix in (OVERLAP_PREFIX, SERIAL_PREFIX):
        transport = _overlap(rows, mode, phases, prefix)
    if rows or clock["samples"] != 64 or clock["sum"] < clock["samples"] * clock["min"]:
        raise ValueError("TBA extra rows or invalid meter calibration")
    ids = [tok["id"] for tok in tokens]
    pieces = [tok["piece"]["hex"] for tok in tokens]
    accounting = _account(phases, tokens, end)
    return dict(mode=mode, boot=boot, prompt=prompt, phases=phases, tokens=tokens, ids=ids,
                piece_bytes=[t["piece"]["bytes"] for t in tokens], answer_hex="".join(pieces),
                clock=clock, end=end, terminal=terminal, units="ns" if mode == "host" else "Count",
                timing_usable=mode == "sd", completed_sd_answer=mode == "sd" and reason == "stop",
                accounting=accounting, reference=_reference(ids, pieces) if generated else None,
                **transport)


def verify(lines):
    """Read the original TBA guest or host transcript."""
    return _verify(lines, False)


def verify_q4(lines):
    """Read the separate whole-band ordinary-SD answer fixture."""
    return _verify(lines, False, prefix_override=Q4_PREFIX, build_override="tbaq28")


def verify_overlap(lines):
    """Decode the guarded ordinary-SD r3 overlap guest."""
    return _verify(lines, False, prefix_override=OVERLAP_PREFIX, build_override="tbao28")


def verify_serial(lines):
    """Decode the matched ordinary-SD staged demand-only control."""
    return _verify(lines, False, prefix_override=SERIAL_PREFIX, build_override="tbaz28")


def verify_fast(lines):
    """Read the TBAF guest with both direct FAST and native read meters."""
    return _verify(lines, True)


if __name__ == "__main__":
    decoders = {PREFIX: verify, FAST_PREFIX: verify_fast,
                Q4_PREFIX: verify_q4, OVERLAP_PREFIX: verify_overlap, SERIAL_PREFIX: verify_serial}
    rows = [line for line in sys.stdin.read().splitlines() if line.startswith(tuple(decoders))]
    prefix = rows[0].partition(",")[0] + "," if rows else PREFIX
    print(json.dumps(decoders[prefix](rows), indent=2))
