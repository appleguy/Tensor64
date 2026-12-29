"""Joint and serialized packed PI / RSP reader receipts."""
try:
    from tinybrain_packed_timed_log import read_cases
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    read_cases = run_path(str(Path(__file__).with_name("check_receipt.py")))["read_cases"]

END = "TBPO,END,cases=18,runs=4,bad=0,drain=1"


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [s.strip() for s in lines if s.startswith("TBPO,")]
    boot = f"TBPO,BOOT,build=tbpo28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(lines) != 92 or lines[0] != boot or lines[-1] != END:
        raise ValueError("TBPO boot, terminal or row count")
    cases = read_cases(lines[1:19], "TBPO")
    keys = "id k src dst posted last idle joined lo hi end polls initial final".split()
    pairs = []
    for j, line in enumerate(lines[19:-1]):
        fields = line.split(",")
        if fields[:2] != ["TBPO", "PAIR"] or [s.split("=")[0] for s in fields[2:]] != keys:
            raise ValueError("TBPO malformed pair")
        r = {key: int(s.split("=", 1)[1], 0) for key, s in zip(keys, fields[2:])}
        i, k = divmod(j, 4)
        src = (0x12000200+(i%2)*0x20000 if physical else 0x10001000+(i%2)*0x1a000)
        if (r["id"], r["k"], r["src"], r["dst"]) != (i, k, src, 0x6f800):
            raise ValueError("TBPO source or landing")
        if (r["initial"] not in (1, 3, 9, 11) or r["final"] not in (0, 8)
                or not 2 <= r["polls"] <= r["end"]
                or not 0 < r["posted"] <= r["last"] < r["idle"] <= r["joined"] <= r["end"] < 2**31
                or not 0 < r["lo"] < r["hi"] <= r["end"]
                or r["hi"]-r["lo"] != cases[i][f"t{k+1}"]):
            raise ValueError("TBPO evidence")
        overlap = k in (1, 2)
        if (overlap and not r["posted"] <= r["lo"] < r["hi"] <= r["idle"]
                or not overlap and r["joined"] > r["lo"]):
            raise ValueError("TBPO arm order")
        r.update(overlap=overlap, work=r["hi"]-r["lo"], lower=r["last"]-r["posted"],
                 upper=r["idle"], post_work_busy=overlap and r["last"] >= r["hi"])
        pairs.append(r)
    return dict(physical=physical, cases=cases, pairs=pairs, terminal=END)
