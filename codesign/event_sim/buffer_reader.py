"""Turn ordered native observations into a scheduling problem.

The linked guest can report causality, even without a working SD card. It
cannot report a calibrated duration in that case. Keep structural coverage,
observations and separately supplied prices distinct.
"""
from collections import Counter, defaultdict

from .buffer_planning import Budget, check_coverage, disjoint
from .buffer_search import Lease
from .buffer_planning import validate_leases
from .v8_native_buffers import Call
from .v8_native_search import BAND, PAGE_B, SECTOR, Reader, profiles, schedules
from .v8_sd_answer import model_layout


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _boundary(before, now):
    """Use declaration order in the reader, independent of observed issue time."""
    if before is None:
        return None
    a, b = before["matrix_file_byte"], now["matrix_file_byte"]
    if a == b:
        _require(before["first_row"]+before["rows"] == now["first_row"], "changed row order")
        return "within"
    for _, layer in model_layout()[2]:
        if (a,b) in [(layer[x], layer[y]) for x,y in (("q","k"),("k","v"),("v","o"),
                                                        ("gate","up"),("up","down"))]:
            return "between"
    return None


def _observed(events, requests, slots, cells, pinned):
    """Connect deferred events by request, never by the CPU's current band."""
    bands = defaultdict(dict)
    points = Counter()
    previous = None
    counts = Counter()
    last = {}
    leases = []
    jobs = []
    opportunities = []
    for e in events:
        label, b = e["event"], e["band_id"]
        if label == "checkpoint":
            _require("consumer_begin" in bands[b] and "band_end" not in bands[b]
                     and ("last_reader" in bands[b]) == e["terminal"],
                     "checkpoint on the wrong side of the last reader")
            points[b] += not e["terminal"]
            counts["paired_points"] += e["paired_q4"] and not e["terminal"]
        elif label in ("consumer_begin", "last_reader", "carry", "band_begin", "band_end"):
            _require(label not in bands[b], "duplicate band event")
            bands[b][label] = e
    pending = set()
    for r in requests.values():
        if r["source"]["kind"] == "native":
            counts["native"] += 1
            continue
        cb = r["callback_begin"]
        req = cb["request_id"]
        addr = r["source"]["cart_addr"]
        start = r["source"]["seq"]
        end = r["fast_restore"]["seq"]+1
        role = r["source"]["kind"]
        counts[role] += 1
        counts["pi_bytes"] += cb["sectors"]*SECTOR
        if role != "resident_hit":
            counts["sd_bytes"] += cb["sectors"]*SECTOR
        if role == "scratch":
            leases.append((slots.index(addr), Lease("cart", start, end)))
        else:
            _require(pinned[cb["file_sector"],cb["sectors"]] == addr,
                     "resident source differs from its cold address")
        if cb["band_id"] is None:
            counts["outside_bands"] += 1
            continue
        pending.add(req)
    for e in events:
        if e["event"] != "callback_begin" or e["request_id"] not in pending:
            continue
        b, req = e["band_id"], e["request_id"]
        r, steps = requests[req], bands[b]
        band = steps["band_begin"]
        carry = steps.get("carry")
        retained = SECTOR if carry else 0
        dst = e["dst"]
        _require(band["file_byte"]+retained == e["file_sector"]*SECTOR
                 and band["span_bytes"] == e["sectors"]*SECTOR+retained
                 and band["span_bytes"] <= BAND+SECTOR
                 and band["dst"]["space"] == dst["space"]
                 and band["dst"]["offset_bytes"]+retained == dst["offset_bytes"],
                 "callback differs from consumer range")
        _require(r["callback_ready"]["seq"] < steps["consumer_begin"]["seq"]
                 < steps["last_reader"]["seq"], "unpublished consumer")
        # Hold the old landing through the *next* retained-sector copy.
        if carry:
            _require(previous and carry["src"]["space"] == previous["dst"]["space"]
                     and carry["seq"] < e["seq"], "retained copy not before demand")
            last[previous["band_id"]] = carry["seq"]+1
        last[b] = steps["last_reader"]["seq"]+1
        kind = _boundary(previous, band)
        if previous is not None:
            prev = jobs[-1]
            prior = requests[prev["request"]]
            offered = r["source"]["seq"] < prior["callback_ready"]["seq"]
            if offered:
                _require(kind, "preissue across an unrecognized dependency")
                counts["early_source"] += 1
            if kind and "sd_issue" in r and "pi_issue" in prior:
                counts["known_successor"] += 1
                if r["sd_issue"]["seq"] < prior["pi_issue"]["seq"]:
                    counts["before_prior_pi"] += 1
                else:
                    counts["later_than_prior_pi"] += 1
                    # A new plan may retain the succeeding descriptor at
                    # reader entry. Only suggest preissue at a proven free
                    # controller, with another cart source. This is never
                    # permission to overwrite a live RDRAM destination.
                    first = prior["callback_begin"]
                    if (kind == "within" and first["file_sector"]+first["sectors"] == e["file_sector"]
                            and prior["source"]["cart_addr"] != r["source"]["cart_addr"]
                            and ("sd_confirmed" in prior or prior["source"]["kind"] == "resident_hit")):
                        opportunities.append(dict(predecessor=prev["request"],request=req,
                                                  before=prior["pi_issue"]["seq"],
                                                  observed=r["sd_issue"]["seq"]))
        _require(not carry or kind == "within", "carry outside a matrix")
        counts["advanced_pi"] += r["pi_issue"]["seq"] < e["seq"]
        counts["carries"] += bool(carry)
        jobs.append(dict(request=req, band=b, sector=e["file_sector"], sectors=e["sectors"],
                         rows=band["rows"], interior=points[b], edge=kind, retained=retained,
                         role=r["source"]["kind"], dst=dst["space"]))
        previous = band
    _require(len(jobs) == len(pending) == len(bands) and jobs, "unbound consumer")
    for row in jobs:
        start = requests[row["request"]]["pi_issue"]["seq"]
        leases.append((cells.index(row["dst"]), Lease("ram",start,last[row["band"]])))
    budget = Budget(tuple(slots), tuple(i*(BAND+SECTOR) for i in range(len(cells))),
                    PAGE_B, BAND+SECTOR, "observed host spaces")
    peaks = validate_leases(leases, budget)
    counts["preissue_candidates"] = len(opportunities)
    return dict(events=len(events), counters=dict(counts), peaks=peaks, jobs=jobs,
                possible_before_pi=opportunities)


def fixture_points(run, record, paired):
    """Rebuild legal checkpoints independently from the small .367 host fixture."""
    _, table, layers = model_layout()
    layer = layers[0][1]
    is_prompt = run.endswith("prompt")
    matrices = ([("q",768,432,12), ("k",256,432,12), ("v",256,816,8),
                 ("o",768,432,12), ("head",32000,630,14)] if is_prompt else
                [("gate",512,432,12), ("up",512,432,12),
                 ("down",768,288,12) if run.endswith("4") else ("down",768,420,14)])
    by_band = defaultdict(list)
    events = record["events"]
    active = set()
    total = 0
    for seq, e in enumerate(events):
        if e["event"] == "checkpoint":
            total += 1
            by_band[e["band_id"]].append((e["terminal"], e["paired_q4"]))
        if e["event"] in ("sd_confirmed","pi_issue","pi_complete") and e["band_id"]:
            # Deferred progress requires a real reader checkpoint. A serving
            # callback may drain its own ticket synchronously.
            if e["request_id"] not in active:
                _require(events[seq-1]["event"] in ("checkpoint", "sd_confirmed"),
                         "advance without a consumer checkpoint")
        if e["event"] == "callback_begin":
            active = {e["request_id"]}
        elif e["event"] == "callback_ready":
            active.clear()
    _require(record["checkpoints"] == total, "trace checkpoint count")
    bands = [e for e in events if e["event"]=="band_begin"]
    points = {}
    for name, height, stride, typ in matrices:
        at = table if name=="head" else layer[name]
        limit = 128 if name=="head" else BAND//stride
        for base in range(0,height,limit):
            bid = len(points)+1
            _require(len(bands) >= bid, "missing reader band")
            e = bands[bid-1]
            rows = min(height-base,limit)
            _require((e["band_id"],e["matrix_file_byte"],e["matrix_type"],e["first_row"],e["rows"])
                     == (bid,at,typ,base,rows), f"changed matrix or row extent {run} {bid} {name}")
            start = (at+stride*base)//SECTOR*SECTOR
            end = (at+stride*(base+rows)+SECTOR-1)//SECTOR*SECTOR
            _require(e["file_byte"]==start and e["span_bytes"]==end-start and
                     e["dst"]==dict(space=f"band{(bid-1)%2}",offset_bytes=0),
                     "invalid fixture range or landing")
            visits = 3 if is_prompt and name!="head" else 1
            checks, positions = [], []
            if base+rows<height or name in ("q","k","v","gate","up"):
                if paired and visits==3 and typ==12:
                    for r in range(8,rows,8):
                        checks.append((False,True))
                        positions.append(2*r)
                    for r in range(16,rows,16):
                        checks.append((False,False))
                        positions.append(2*rows+r)
                else:
                    for r in range(16//visits,rows,16//visits):
                        checks.append((False,False))
                        positions.append(visits*r)
                checks.append((True,False))
            _require(checks==by_band[bid], "changed checkpoint or pair traversal")
            points[bid] = positions+[visits*rows]
    _require(len(points)==len(bands) and set(by_band)<=points.keys(), "unexpected reader band")
    return points


def bind(trace, checked):
    """Build the issue graph on every integrated host run. No clocks inferred."""
    _require(trace["schema"] == "tbi-reader-v1", "unknown reader schema")
    bindings = {}
    slots = set()
    cells = set()
    for r in (r for group in checked.values() for r in group.values()):
        e, cb = r["source"], r["callback_begin"]
        if cb["band_id"] is not None:
            cells.add(cb["dst"]["space"])
        if e["kind"] == "scratch":
            slots.add(e["cart_addr"])
        if e["kind"] == "resident_fill":
            key = cb["file_sector"], cb["sectors"]
            _require(key not in bindings, "second cold fill")
            bindings[key] = e["cart_addr"]
    slots = sorted(slots)
    cells = sorted(cells)
    disjoint([(v,v+PAGE_B) for v in slots]+[(a,a+n*SECTOR) for (_,n),a in bindings.items()])
    _require(all(a % PAGE_B == 0 for a in slots), "misaligned scratch page")
    _require(all(a % SECTOR == 0 and a//PAGE_B == (a+n*SECTOR-1)//PAGE_B
                 for (_,n),a in bindings.items()), "unaccounted PI seam")
    records = {key:_observed(trace["runs"][key]["events"], requests, slots, cells, bindings)
               for key, requests in checked.items()}
    paired = any(e.get("paired_q4") for e in trace["runs"]["cold-prompt"]["events"])
    for key, record in records.items():
        points = fixture_points(key, trace["runs"][key], paired)
        for job in record["jobs"]:
            job["progress"] = points[job["band"]]
    # At least two cells in sizing mode even on a collapsed one-cell reader.
    # A hypothetical pool never inherits a hardware allocation.
    page, band = PAGE_B, BAND+SECTOR
    cart_n, ram_n = max(2,len(slots)), max(2,len(cells))
    budget = Budget(tuple(i*page for i in range(cart_n)), tuple(i*band for i in range(ram_n)),
                    page, band, "sizing from host observations only")
    manifest = [dict(file_sector=f, sectors=n, offset=a) for (f,n),a in bindings.items()]
    out = dict(basis="host order only", cart_addresses=slots, landings=cells,
               manifest=manifest, runs=records)
    # Construct both issue and joint allocation menus from observed work.
    # Missing prices leave the entire comparison explicitly unranked.
    source = materialize(out)
    candidates = {}
    for scope, program in profiles(source, budget, manifest=manifest):
        menu = tuple(schedules(program))
        dims = list(budget.dimensions(program.longest))
        check_coverage({p.ram for p in menu}, {m for _,m in dims})
        check_coverage({(p.issue, p.entry) for p in menu},
                       {("demand", False), ("earliest", False), ("earliest", True)})
        candidates[scope] = dict(pairs=dims, longest=program.longest,
                                 strategies=len(menu), periods=sorted({p.period for p in menu}))
    out["sizing"] = candidates
    return out


def materialize(doc, charges=None, work=None):
    """Compile observed calls, destination widths and progress points into Tick.

    Supply a per-width charge table and per-run per-request CPU ticks together
    for pricing. Placeholder zeroes build a menu only and are never ranked.
    """
    _require((charges is None) == (work is None), "incomplete prices")
    parts, steps, retained = {}, {}, {}
    samples = 1 if charges is None else len(next(iter(charges.values())))
    idx = 0
    for name, record in doc["runs"].items():
        calls = []
        for job in record["jobs"]:
            count = job["sectors"]
            ticks = 0 if work is None else work[name][str(job["request"])]
            costs = []
            for rep in charges[count] if charges is not None else ():
                p = rep["charges"]["fast"]
                submit = p["tag_setup"]+p["sector_set"]+p["sd_issue"]
                costs.append((submit,p["sd_wait"],rep["wall"]["fast"]-submit-p["sd_wait"],p["pi_wait"]))
            _require(type(ticks) is int and ticks >= 0 and (work is None or len(costs) == samples),
                     "inconsistent per-request charge")
            calls.append(Call(idx,job["sector"],count,job["rows"],2*ticks,job["edge"],
                              tuple(costs) or ((0,0,0,0),)))
            steps[idx] = (tuple(job["progress"]) if "progress" in job and job["interior"]
                          else job["interior"]+1 if job["interior"] else 0)
            retained[idx] = job["retained"]
            idx += 1
        parts[name] = calls
    return Reader(parts, charges or {}, retained, steps, (0,)*samples, 0, 0, {})

def main():
    """Validate the ordinary integrated host replay and publish its issue menu."""
    import argparse
    from contextlib import redirect_stdout
    import json
    from pathlib import Path
    import sys
    from benchmarks.n64.tinybrain_answer_integrated import reader_trace
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    contract = Path(reader_trace.__file__).with_name("reader_callbacks.json")
    with redirect_stdout(sys.stderr):
        result = reader_trace.verify(json.loads(args.trace.read_text()),contract)
    print(json.dumps(result,allow_nan=False))
