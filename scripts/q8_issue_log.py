"""Decode the two signed-Q8 RSP schedules in paired order, in CP0 Count ticks."""
import re

ARMS = ("a0", "b1", "b2", "a3", "a4", "b5", "b6", "a7")
REPEATS = 128
WIDTHS = {768: 80, 512: 75}  # Original fixture's scalar winners.
PLAN = ("Q8,ISSUE_PLAN,arms=" + "/".join(ARMS) +
        ",repeats=128,cols=768/512,mode=overlap,imem=0")
END = "Q8,END,pass=1,errors=0"
SPLITS = ("quant", "setup", "sp_in", "launch", "reduce", "wait", "sp_out", "winner_ticks")


def _fields(records, prefix, expected):
    line = next(records, "")
    if not line.startswith(prefix):
        raise ValueError("expected " + prefix)
    fields = line[len(prefix):].split(",")
    if len(fields) != len(expected):
        raise ValueError("wrong number of fields at " + prefix)
    result = {}
    for key, field in zip(expected, fields):
        name, sep, raw = field.partition("=")
        if (name != key or not sep or not re.fullmatch(r"[0-9]{1,10}", raw)
                or int(raw) > 0xffffffff):
            raise ValueError("invalid " + key + " at " + prefix)
        result[key] = int(raw)
    return result


def verify(lines, *, packet=False):
    records = iter(lines)
    expected_plan = PLAN + (",packet=biased" if packet else "")
    if next(records, None) != expected_plan:
        raise ValueError("wrong Q8 issue order, widths or repeat count")
    cases = []
    for arm in ARMS:
        raw = _fields(records, f"Q8,ISSUE_RAW,case={arm},",
                      ("calls", "load", "input", "run", "read", "errors"))
        if raw["errors"] or raw["calls"] != REPEATS or not raw["run"]:
            raise ValueError("bad Q8 dot-product result in " + arm)
        bands = []
        for cols, winner in WIDTHS.items():
            band = _fields(records, f"Q8,ISSUE_BAND,case={arm},",
                           ("cols", "tiles", "early", "total", *SPLITS, "winner", "errors"))
            tiles = (128 // 8) * (cols // (32 * 8))
            if (band["cols"], band["tiles"], band["early"]) != (cols, tiles, tiles - 1):
                raise ValueError("bad Q8 tile or overlap count in " + arm)
            if band["errors"] or band["winner"] != winner:
                raise ValueError("Q8 logits or winner mismatch in " + arm)
            if (band["total"] != sum(band[k] for k in SPLITS)
                    or any(not band[k] for k in ("sp_in", "launch", "reduce", "sp_out"))):
                raise ValueError("inconsistent Q8 elapsed intervals in " + arm)
            bands.append(band)
        cases.append({"case": arm, "raw": raw, "bands": bands})
    if next(records, None) != END or next(records, None) is not None:
        raise ValueError("expected a single final Q8 issue terminal")
    return {"mode": "packet" if packet else "issue", "cases": cases, "timing_usable": True,
            "unit": "Count", "repeats": REPEATS, "logits": len(ARMS) * 2 * 128}
