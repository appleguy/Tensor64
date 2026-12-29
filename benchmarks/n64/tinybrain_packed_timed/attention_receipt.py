"""Standalone TBAT validator. The two numerical references are different."""
END = "TBAT,END,cases=2,runs=4,bad=0,drain=1"
WORDS = {24: (0x3C386780, 0x3C589A02, 0x3C385C40),
         128: (0xBE97A5EB, 0xBE9922D5, 0x3B8400C0)}


def validate(lines, *, physical=True):
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TBAT,")]
    boot = f"TBAT,BOOT,build=tbat28,aux={int(physical)},boot=0x03071240,final=0x03071240,drain=1"
    if len(rows) != 10 or rows[0] != boot or rows[-1] != END:
        raise ValueError("TBAT boot, rows or handback")
    runs = []
    keys = "n k rsp append attend sm calls drain before after peak diff word".split()
    for i, line in enumerate(rows[1:-1]):
        cols = line.split(",")
        if cols[:2] != ["TBAT", "RUN"] or [s.partition("=")[0] for s in cols[2:]] != keys:
            raise ValueError("TBAT row shape")
        r = {k: int(s.partition("=")[2], 0) for k, s in zip(keys, cols[2:])}
        n = (24, 128)[i//4]
        rsp = int(i%4 in (1, 2))
        if ((r["n"], r["k"], r["rsp"], r["calls"], r["before"], r["after"])
                != (n, i%4, rsp, 12, 1, 5 if rsp else 1)):
            raise ValueError("TBAT order, cold image or softmax count")
        if ((r["peak"], r["diff"], r["word"])
                != (WORDS[n][2] if rsp else 0, 768*rsp, WORDS[n][rsp])):
            raise ValueError("TBAT arithmetic witness")
        total = r["append"] + r["attend"] + r["drain"]
        if not (0 < r["sm"] < r["attend"] and min(r["append"], r["drain"]) > 0
                and total < 2**31):
            raise ValueError("TBAT timing")
        runs.append(dict(**r, total=total))
    return dict(physical=physical, terminal=END, hz=46875000, runs=runs)
