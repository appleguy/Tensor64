"""Decode and check the integrated reader's host-only tbi-reader-v1 contract."""
import json
from collections import Counter
from pathlib import Path

RUNS = ("cold-prompt", "warm-prompt", "expert-down4", "expert-down6")
SCHEMA = "tbi-reader-v1"


def decode(stdout):
    trace = {"schema": SCHEMA, "basis": {
        "order": "host observation sequence",
        "transport": "synthetic SC and PI adapters",
        "cpu_count": None,
        "addresses": "cart bus address and fixture-local RDRAM spaces",
        "file_sector": "callback LBA minus fixture file base",
    }, "runs": {}}
    receipt = []
    for line in stdout.splitlines(keepends=True):
        if line.startswith("TBI_PROBE_RUN,"):
            run = line.strip().split(",")[1]
            events = []
            trace["runs"][run] = {"events": events}
        elif line.startswith("TBI_PROBE,"):
            _, seq, name, request, band, *values = line.strip().split(",")
            event = {"seq": int(seq), "event": name, "request_id": int(request) or None,
                     "band_id": int(band) or None}
            if name == "callback_begin":
                sector, length, space, offset, direct = values
                event.update(file_sector=int(sector), sectors=int(length),
                             dst=_address(space, offset), direct=bool(int(direct)))
            elif name == "source":
                kind, cart = values
                event.update(kind=kind, cart_addr=int(cart) or None)
            elif name == "sd_confirmed":
                event["status"] = int(values[0])
            elif name == "pi_issue":
                cart, space, offset, length = values
                event.update(cart_addr=int(cart), dst=_address(space, offset), bytes=int(length))
            elif name == "band_begin":
                matrix, matrix_type, row, rows, offset, length, space, addr = values
                event.update(matrix_file_byte=int(matrix), matrix_type=int(matrix_type),
                             first_row=int(row), rows=int(rows), file_byte=int(offset),
                             span_bytes=int(length), dst=_address(space, addr))
            elif name == "carry":
                sector, to, to_offset, source, source_offset, size = values
                event.update(file_sector=int(sector), dst=_address(to, to_offset),
                             src=_address(source, source_offset), bytes=int(size),
                             copied=(to, to_offset) != (source, source_offset))
            elif name == "checkpoint":
                terminal, paired = values
                event.update(terminal=bool(int(terminal)), paired_q4=bool(int(paired)),
                             cpu_count=None)
            events.append(event)
        else:
            receipt.append(line)
    for record in trace["runs"].values():
        record["checkpoints"] = sum(e["event"] == "checkpoint" for e in record["events"])
    return "".join(receipt), trace


def _address(space, offset):
    return {"space": space, "offset_bytes": int(offset)}


def _require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def callback_rows(events):
    """Return the central planner's ordered callback comparison interface."""
    return [[e["file_sector"], e["sectors"], e["direct"]] for e in events
            if e["event"] == "callback_begin"]


def check_callbacks(events, expected):
    actual = callback_rows(events)
    for i, (got, want) in enumerate(zip(actual, expected)):
        _require(got == want, f"callback {i}: got {got}, expected {want}")
    _require(len(actual) == len(expected), f"callback count {len(actual)} != {len(expected)}")


def check_order(events):
    """Validate causal joins, PI leases and RDRAM readers using recorded edges."""
    indexed = {}
    band = previous = None
    consumer = None
    callback = pi_owner = sd_owner = None
    reader_state = None
    for seq, e in enumerate(events):
        name, req, bid = e["event"], e["request_id"], e["band_id"]
        _require(e["seq"] == seq, "event sequence")
        if req is not None:
            steps = indexed.setdefault(req, {})
            _require(name not in steps, f"duplicate request event {name} for {req}")
            steps[name] = e
        if name == "band_begin":
            _require(band is None and consumer is None, "overlapping foreground bands")
            band = e
            reader_state = "waiting"
        elif name == "consumer_begin":
            _require(band and bid == band["band_id"] and reader_state == "waiting" and callback is None,
                     "reader began before callback returned")
            consumer = band
            reader_state = "reading"
        elif name == "last_reader":
            _require(consumer and bid == consumer["band_id"], "last reader without begin")
            consumer = None
            reader_state = "retired"
        elif name == "band_end":
            _require(band and bid == band["band_id"] and reader_state == "retired", "band retired live")
            previous, band = band, None
        elif name == "carry":
            _require(previous and band and reader_state == "waiting" and
                     previous["matrix_file_byte"] == band["matrix_file_byte"] and
                     previous["file_byte"] + previous["span_bytes"] - 512 == e["file_sector"] * 512 ==
                     band["file_byte"] and e["bytes"] == 512 and e["dst"] == band["dst"] and
                     e["src"] == _address(previous["dst"]["space"],
                                          previous["dst"]["offset_bytes"] + previous["span_bytes"] - 512),
                     "retained sector must follow its prior last reader and match the boundary")
        elif name == "callback_begin":
            _require(callback is None, "nested callback")
            callback = req
        elif name == "sd_issue":
            _require(sd_owner is None and pi_owner is None and "source" in steps,
                     "SD issued without source or with a live engine lease")
            sd_owner = req
        elif name == "sd_confirmed":
            _require(pi_owner is None and sd_owner == req and not e["status"] & 0xc0000000,
                     "SD confirmation without successful idle status")
            sd_owner = None
        elif name == "pi_issue":
            source = steps.get("source", {})
            _require(pi_owner is None and source.get("cart_addr") == e["cart_addr"] and
                     (source.get("kind") == "resident_hit" or "sd_confirmed" in steps),
                     "PI issue before source confirmation or wrong cart lease")
            _require(consumer is None or consumer["dst"]["space"] != e["dst"]["space"],
                     "PI overwrote a live consumer landing")
            pi_owner = req
        elif name == "pi_complete":
            _require(pi_owner == req, "PI completion without issue")
        elif name == "fast_restore":
            _require(pi_owner == req and "pi_complete" in steps, "restore precedes PI completion")
            pi_owner = None
        elif name == "callback_ready":
            _require(callback == req and "source" in steps and
                     (steps["source"]["kind"] == "native" or "fast_restore" in steps),
                     "callback released before PI completion and FAST restore")
            callback = None
    _require(callback is None and band is None and consumer is None and
             pi_owner is None and sd_owner is None, "unfinished lease")
    for req, steps in indexed.items():
        _require({"callback_begin", "callback_ready", "source"} <= steps.keys(),
                 f"unconsumed request {req}")
        cb, source = steps["callback_begin"], steps["source"]
        if source["kind"] == "native":
            want = {"callback_begin", "source", "callback_ready"}
            _require(source["cart_addr"] is None, f"native source address invented for {req}")
        else:
            want = {"callback_begin", "source", "pi_issue", "pi_complete", "fast_restore", "callback_ready"}
            if source["kind"] in ("scratch", "resident_fill"):
                want |= {"sd_issue", "sd_confirmed"}
            else:
                _require(source["kind"] == "resident_hit", f"unknown source for {req}")
            pi = steps.get("pi_issue", {})
            _require(pi.get("dst") == cb["dst"] and pi.get("bytes") == cb["sectors"] * 512,
                     f"PI destination or size differs from callback {req}")
        _require(steps.keys() == want, f"unexpected events for request {req}")
    return indexed


def verify(trace, contract):
    expected = json.loads(Path(contract).read_text())
    runs = trace["runs"]
    _require(trace["schema"] == SCHEMA and tuple(runs) == RUNS, "unexpected trace coverage")
    checked = {}
    for run, record in runs.items():
        events = record["events"]
        check_callbacks(events, expected["prompt" if run.endswith("prompt") else run])
        checked[run] = check_order(events)
    cold, warm = (checked[key] for key in RUNS[:2])
    fills = {(r["callback_begin"]["file_sector"], r["callback_begin"]["sectors"]):
             r["source"]["cart_addr"] for r in cold.values() if r["source"]["kind"] == "resident_fill"}
    hits = {(r["callback_begin"]["file_sector"], r["callback_begin"]["sectors"]):
            r["source"]["cart_addr"] for r in warm.values() if r["source"]["kind"] == "resident_hit"}
    _require(bool(fills) and fills == hits, "warm hits do not reuse cold manifest addresses")

    # Keep every event and byte, but publish the first staged result before profile restore.
    events = runs["warm-prompt"]["events"]
    mutation = [dict(e) for e in events]
    first = next(e for e in events if e["event"] == "fast_restore")
    release = warm[first["request_id"]]["callback_ready"]["seq"]
    mutation.insert(first["seq"], mutation.pop(release))
    for seq, e in enumerate(mutation):
        e["seq"] = seq
    _require(Counter(e["event"] for e in mutation) == Counter(e["event"] for e in events) and
             callback_rows(mutation) == callback_rows(events), "mutation changed aggregate work")
    try:
        check_order(mutation)
    except ValueError as error:
        _require("callback released before PI completion and FAST restore" == str(error),
                 f"mutation failed for the wrong reason: {error}")
    else:
        raise ValueError("early release accepted despite unchanged callbacks and event totals")
    # Exchange two ordered demand rows while preserving the full demand multiset.
    mutation = [dict(e) for e in events]
    first, second = [e for e in mutation if e["event"] == "callback_begin"][:2]
    for field in ("file_sector", "sectors", "direct"):
        first[field], second[field] = second[field], first[field]
    _require(Counter(map(tuple, callback_rows(mutation))) == Counter(map(tuple, callback_rows(events))),
             "callback mutation changed the demand multiset")
    try:
        check_callbacks(mutation, expected["prompt"])
    except ValueError as error:
        _require(str(error).startswith("callback 0:"), f"unexpected mutation rejection: {error}")
    else:
        raise ValueError("callback reorder accepted despite unchanged demand multiset")
    print("TBI_READER_ORDER_OK early_release=reject callback_reorder=reject")
    # Exercise Tick's allocator on every host replay even without --trace.
    # These observations have no calibrated CPU clock.
    import sys
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    from codesign.event_sim.buffer_reader import bind
    planning = bind(trace, checked)
    print("TBI_READER_PLANNING_OK "
          f"runs={len(planning['runs'])} cart={len(planning['cart_addresses'])} "
          f"landings={len(planning['landings'])} "
          f"menus={sum(m['strategies'] for m in planning['sizing'].values())} "
          f"earlier_sd_candidates={sum(len(v['possible_before_pi']) for v in planning['runs'].values())} "
          "priced=0")
    return planning


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    verify(json.loads(args.trace.read_text()), Path(__file__).with_name("reader_callbacks.json"))
