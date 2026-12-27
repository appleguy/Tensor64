"""Decode sparse tile samples bracketed by the paired uninstrumented controls."""
from collections import deque

import q8_pipe_log as pipe
from sc64_trace import MASK, fields, uint

ARMS = "f0/c0/c1/f1/f1/c1/c0/f0"
TILES = (1, 2, 3, 7, 22, 34)
PLAN = f"Q8SCOPE,PLAN,order={ARMS},bands=3/8,next=4/9,tiles=1/2/3/7/22/34"
MARKS = "lo in_hi launch_hi reduce_hi wait_hi out_hi hi"


def _read(rows, tag, keys, **expect):
    row = rows.popleft() if rows else []
    if row[:2] != ["Q8SCOPE", tag]:
        raise ValueError(f"expected Q8SCOPE {tag}")
    values = fields(row[2:])
    if values.keys() != set(keys.split()) | expect.keys():
        raise ValueError(f"wrong {tag} fields")
    values = {k: v if k in ("mode", "arm", "run") else uint(v, 32)
              for k, v in values.items()}
    if any(values[k] != v for k, v in expect.items()):
        raise ValueError(f"unexpected {tag} value")
    return values


def _in_order(*values):
    # A measurement can straddle the 32-bit Count wrap. The half-wrap
    # restriction is local to a subrun, never to the USB reporting gap.
    elapsed = sum((b-a) & MASK for a, b in zip(values, values[1:]))
    if not 0 < elapsed < 1 << 31:
        raise ValueError("empty or reversed scope interval")
    return elapsed


def _run(rows, image, number, arm, band, run):
    key = {"pass": number, "band": band, "run": run}
    profile = _read(rows, "PROFILE", "mode boot data restored fast_on fast_end fast_off ok", **key)
    pipe.check_profile(profile, image, number)
    result = _read(rows, "BAND", "lo hi stack", arm=arm, winner=(15, 31)[band % 2],
                   launches=48, reads=48, early=47, **key)
    result["total"] = _in_order(result["lo"], result["hi"])
    pi = _read(rows, "PI", "launch_lo len_lo launch_hi join_lo join_hi status", **key)
    if pi["status"] & 4:
        raise ValueError("PI fault")
    active = arm[1] == "1"
    compute = (result["lo"], result["hi"])
    join = (pi["join_lo"], pi["join_hi"])
    _in_order(pi["launch_lo"], pi["len_lo"], pi["launch_hi"],
              *(compute + join if active else join + compute))
    result.update(profile=profile, pi=pi)
    samples = []
    if run == "scope":
        del key["run"]
        for tile in TILES:
            sample = _read(rows, "TILE", "pi_in pi_out " + MARKS, tile=tile, **key)
            if (sample["pi_in"] | sample["pi_out"]) & (4 if active else 7):
                raise ValueError("fault or unexpected busy PI during control")
            _in_order(*(sample[k] for k in MARKS.split()))
            samples.append(sample)
        _in_order(result["lo"], *(v for s in samples for v in (s["lo"], s["hi"])), result["hi"])
        key["run"] = run
    _read(rows, "CHECK", "", bytes=0, logit_bits=0, ok=1, **key)
    return result, samples


def verify(lines):
    rows = deque(line.split(",") for line in lines)
    image, prep, board = pipe._header(rows, tuned=True, dense=True, n=None, packet=True)
    if ((board["slot_a"], board["slot_b"]) != (0x2f800, 0x4a000)
            or not rows or rows.popleft() != PLAN.split(",")):
        raise ValueError("wrong scope PI slots or sample plan")
    setup = _read(rows, "SETUP", "kernel_lo kernel_hi act_lo act_hi", preload=1536)
    _in_order(setup["kernel_lo"], setup["kernel_hi"], setup["act_lo"], setup["act_hi"])
    cases = []
    for number, arm in enumerate(ARMS.split("/")):
        for band in (3, 8):
            case = {"pass": number, "band": band, "arm": arm}
            for run in (("ref", "scope") if number < 4 else ("scope", "ref")):
                result, samples = _run(rows, image, number, arm, band, run)
                case["lean" if run == "ref" else "scope"] = result
                if samples:
                    case["samples"] = samples
            cases.append(case)
    _read(rows, "END", "", runs=32, errors=0, **{"pass": 1})
    if list(rows) != [pipe.END.split(",")]:
        raise ValueError("missing or duplicate scope terminal")
    return dict(mode=image["mode"], timing_usable=image["mode"] == "image_c",
                image=image, prep=prep, board=board, setup=setup, cases=cases, rows=len(lines))
