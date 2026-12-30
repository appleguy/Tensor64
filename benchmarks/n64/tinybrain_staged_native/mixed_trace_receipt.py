"""Stream after tinybrain_staged_mixed_log. OP is an exclusive wall partition."""
try:
    from tinybrain_staged_mixed_log import validate as _validate
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    _validate = run_path(str(Path(__file__).with_name("mixed_receipt.py")))["validate"]

OPS = ("rest", "embed", "norms", "attention", "router", "gate", "activation",
       "down", "combine", "head", "prepare")
FIELDS = "i op wall reader copy rail sd pi reads chunks sectors".split()
END = "TBMT,END,prompt=23,steps=1,bad=0,drain=1,release=1"


def validate(lines, *, physical=True, prompt=23, projection=None, series=None, grouped=False, sd_hits=0,
             tiles=(), decision_cap=None):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBMT,")]
    if not physical and rows == ["TBMT,NO_CART,issued=0"]:
        return dict(physical=False, terminal=rows[0], issued=0)
    count = 3 if series is None else 2+series
    if (not physical or len(rows) != 5+15*count or rows[-1] != END or
            not rows[0].startswith("TBMT,MEDIA,build=tbmt28,")):
        raise ValueError("TBMT incomplete trace or build")
    ordinary = []
    windows = []
    for row in rows:
        if row.startswith("TBMT,OP,"):
            pairs = [v.partition("=") for v in row.split(",")[2:]]
            if [a for a, _, _ in pairs] != FIELDS:
                raise ValueError("TBMT operator schema")
            w = {k:int(x) for k, _, x in pairs}
            if (min(w.values()) < 0 or max(w.values()) >= 2**64 or
                    (w.pop("i"), w.pop("op")) != divmod(len(windows), len(OPS)) or
                    w["sd"]+w["pi"] > w["rail"] or w["rail"]+w["copy"] > w["reader"] or
                    w["reader"] > w["wall"] or not w["reads"] <= w["chunks"] <= w["sectors"] or
                    bool(w["reads"]) != bool(w["reader"])):
                raise ValueError("TBMT operator order or nesting")
            windows.append(w)
        else:
            ordinary.append(row.replace("TBMT,", "TBMD,", 1).replace("build=tbmt28", "build=tbmd28"))
    result = _validate(ordinary, prompt=prompt, tiles=tiles, direct=True, projection=projection,
                       series=series, grouped=grouped, sd_hits=sd_hits, decision_cap=decision_cap)
    if len(windows) != count*len(OPS):
        raise ValueError("TBMT missing operator")
    for i,p in enumerate(result["phases"]):
        ops = dict(zip(OPS, windows[i*len(OPS):(i+1)*len(OPS)], strict=True))
        expected = dict(wall=p["ticks"], chunks=p["calls"], sectors=p["sectors"],
                        sd=p["rail"]["sd"], pi=p["rail"]["pi"], rail=sum(p["rail"].values()))
        if any(sum(w[k] for w in ops.values()) != v for k,v in expected.items()):
            raise ValueError("TBMT phase closure")
        gate = ops["gate"]
        packets = p["mix"]["packets"]
        if (gate["chunks"] != packets or gate["reads"] != packets or
                gate["sectors"] != 56*packets or gate["copy"] or
                (i and any(not ops[k]["wall"] for k in OPS[1:]))):
            raise ValueError("TBMT missing work or unaccounted packet")
        p["operators"] = ops
    result["media"]["build"] = "tbmt28"
    result["terminal"] = END
    return result

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
