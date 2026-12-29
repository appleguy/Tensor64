"""Staged native b18 receipt. No expected generated ID is forced."""
END = "TBNV,END,prompt=23,steps=1,bad=0,drain=1,release=1"


def validate(lines, *, physical=True, direct=False, whole=False):
    tag = "TBNW" if whole else "TBND" if direct else "TBNV"
    limit = 205 if whole else 128
    end = END.replace("TBNV", tag)
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith(tag+",")]
    if not physical and rows == [tag+",NO_CART,issued=0"]:
        return dict(physical=False, terminal=rows[0], issued=0)
    if not physical or len(rows) != (13 if direct else 10) or rows[-1] != end:
        raise ValueError("TBNV failed or missing rows")
    it = iter(rows)

    def record(kind, keys):
        row = next(it).split(",")
        if row[:2] != [tag, kind] or [s.partition("=")[0] for s in row[2:]] != keys.split():
            raise ValueError("TBNV malformed "+kind)
        result = {}
        for item in row[2:]:
            k, _, v = item.partition("=")
            if k == "build":
                if v != tag.lower()+"28":
                    raise ValueError("TBNV build")
                result[k] = v
            else:
                result[k] = int(v, 0)
                if not 0 <= result[k] < 2**64:
                    raise ValueError("TBNV unsigned field")
        return result

    m = record("MEDIA", "build lba n size flags c1 init after aux")
    if ((m["lba"],m["n"],m["size"],m["aux"],m["after"]) !=
            (15668224,467552,239386336,1,m["c1"]) or m["flags"] & 7 != 7):
        raise ValueError("TBNV allocation, SD status, config or AUX")
    phases = []
    for i in range(3):
        p = record("PHASE", "i ticks calls sectors copies bytes")
        d = record("DIRECT", "i calls bytes") if direct else dict(i=i, calls=0, bytes=0)
        if direct:
            if (d["i"] != i or not 0 < d["calls"]*512 <= d["bytes"] <= d["calls"]*limit*512
                    or d["bytes"] % 512):
                raise ValueError("TBND direct landing")
            p.update(direct_calls=d["calls"], direct_bytes=d["bytes"])
        r = record("RAIL", "i select sd cache arm pi join restore")
        if p["i"] != i or r.pop("i") != i or min(r.values()) <= 0 or sum(r.values()) > p["ticks"]:
            raise ValueError("TBNV phase or Count")
        if (not 0 < p["calls"] == p["copies"]+d["calls"] or
                not p["calls"] <= p["sectors"] <= limit*p["calls"] or
                not 0 < p["copies"] <= p["bytes"] <= 512*p["sectors"]-d["bytes"]):
            raise ValueError("TBNV transfer volume")
        phases.append(dict(**p, rail=r))
    ids = record("IDS", "prefill input next setup finish total")
    if (ids["prefill"] != ids["input"] or max(ids["input"],ids["next"]) >= 32000 or
            ids["total"] != ids["setup"]+sum(p["ticks"] for p in phases)+ids["finish"]):
        raise ValueError("TBNV token dependency or wall")
    state = record("STATE", "calls stages arms restores mode boot quiesced error")
    calls = sum(p["calls"] for p in phases)
    if (any(state[k] != calls for k in ("calls","stages","arms","restores")) or
            (state["mode"] >> 16, state["boot"], state["quiesced"], state["error"]) !=
            (0x5b06,0x03071240,1,0)):
        raise ValueError("TBNV handback")
    return dict(physical=True, terminal=end, hz=46875000, media=m, phases=phases, ids=ids, state=state)
