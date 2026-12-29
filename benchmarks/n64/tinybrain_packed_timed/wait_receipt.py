"""TBWS: cold call, untraced, traced twice, untraced. No timed PI."""
try:
    from tinybrain_packed_timed_log import read_cases
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    read_cases = run_path(str(Path(__file__).with_name("check_receipt.py")))["read_cases"]

END = "TBWS,END,cases=18,runs=5,bad=0,drain=1"


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBWS,")]
    boot = f"TBWS,BOOT,build=tbws28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 56 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBWS boot, rows or terminal")
    cases = read_cases(rows[1:19], "TBWS")
    keys = "id k n busy sum max lower lmax first next dma dbusy dsum ready folds fold final".split()
    for j, row in enumerate(rows[19:-1]):
        values = row.split(",")
        if values[:2] != ["TBWS", "WAIT"] or [s.partition("=")[0] for s in values[2:]] != keys:
            raise ValueError("TBWS fields")
        r = {k: int(s.partition("=")[2], 0) for k, s in zip(keys, values[2:])}
        i, trial = divmod(j, 2)
        c = cases[i]
        slabs = 2 if c["rows"] == 64 and c["fmt"] < 3 else 3
        n = 3 if c["strip"] else c["rows"]//8*slabs
        dma = 6 if c["strip"] else 2*n+slabs
        if (r["id"], r["k"], r["n"], r["folds"], r["dma"]) != (i, trial+2, n, n, dma):
            raise ValueError("TBWS geometry or launch count")
        if (not 0 <= r["busy"] <= n or not 0 <= r["dbusy"] <= dma
                or not 0 <= r["lmax"] <= r["lower"] <= r["sum"]
                or not 0 < min(r["first"], r["next"]) <= r["max"] <= r["sum"]
                or r["max"] != max(r["first"], r["next"]) or r["lmax"] > r["max"]
                or not 0 < r["final"] <= r["fold"] or min(r["ready"], r["dsum"]) <= 0
                or r["sum"]+r["dsum"]+r["ready"]+r["fold"] > c[f"t{trial+2}"]):
            raise ValueError("TBWS bounds or overlapping brackets")
        c.setdefault("waits", []).append(r)
    return dict(physical=physical, cases=cases, hz=46875000, terminal=END)
