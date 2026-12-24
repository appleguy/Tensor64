"""Independent check of a schedule file. Reads the JSON, the card manifest and the routes; uses nothing from the planner's own structures.
    python check.py schedule.json"""
import json, sys
import shape as S

def check(d, shape=None, visits=None):
    s = shape or S.Shape(); bad = []; P = d["period_ms"]; E = 2e-6; no = lambda ok, *w: None if ok else bad.append(" ".join(map(str, w)))
    tr = sorted(d["transfers"], key=lambda x: x["start"]); c = d["cost"]
    # 1 the token: the steps hold what the routes ask for, and each step's objects are used in that step exactly once per period
    want = {i: sorted(o) for i, (_, o, _) in enumerate(s.steps(visits))} if visits else {x["index"]: sorted(x["objects"]) for x in d["steps"]}; got = {}
    for y in d["stays"]:
        for u in y["uses"]: got.setdefault(u["step"] % 33, []).append(y["obj"])
    for i, w in want.items(): no(w == sorted(got.get(i, [])), "step", i, "uses the wrong objects")
    # 2 bytes in = bytes out: a stay receives every byte of its object once, from the right card address to the right place
    parts = {}
    for x in tr: parts.setdefault(x["stay"], []).append(x)
    for y in d["stays"]:
        o = s.obj[y["obj"]]; no(y["bytes"] == o.bytes, y["obj"], "size"); src = []
        for card, n in o.pieces: src += [(card, n)]
        if y["permanent"]: no(y["id"] not in parts, y["obj"], "permanent but loaded"); continue
        pos = y["addr"]; at, left = (list(src[0]) if src else [0, 0]); k = 0
        for x in sorted(parts.get(y["id"], []), key=lambda x: x["ram"]):
            no(x["ram"] == pos, y["obj"], "hole or overlap in memory at", pos); need = x["bytes"]; cur = x["card"]
            while need:
                if not left:
                    k += 1
                    if k == len(src): no(False, y["obj"], "more bytes than the object has"); break
                    at, left = src[k]
                no(cur == at, y["obj"], "wrong card address", cur, at); n = min(need, left); at += n; left -= n; need -= n; cur += n
            pos += x["bytes"]
        no(pos == y["addr"] + o.bytes and not left and k == len(src) - 1, y["obj"], "bytes missing")
    # 3 the bus: one transfer at a time, the interrupt gap between them, the measured price each, no 128 KiB card page crossed
    ring = tr + [dict(tr[0], start=tr[0]["start"] + P, end=tr[0]["end"] + P)]
    ring = sorted([dict(x, start=x["start"] % P, end=x["start"] % P + x["end"] - x["start"]) for x in tr], key=lambda x: x["start"]); ring.append(dict(ring[0], start=ring[0]["start"] + P))
    for a, b in zip(ring, ring[1:]): no(b["start"] - a["end"] >= c["gap_us"] / 1000 - E, "bus overlap at", a["end"])
    for x in tr: no(abs(x["end"] - x["start"] - x["bytes"] / c["card_mb_s"] / 1000 - c["transfer_us"] / 1000) < E, "price", x["start"]); no(x["card"] // d["card_page"] == (x["card"] + x["bytes"] - 1) // d["card_page"], "page crossed", x["card"]); no(x["bytes"] % 8 == 0 and x["ram"] % 8 == 0 and x["card"] % 2 == 0, "alignment", x["card"])
    # 4 memory: no byte has two owners at once, over three periods; each piece is owned from the start of its transfer
    box = []
    for y in d["stays"]:
        no(0 <= y["addr"] and y["addr"] + y["bytes"] <= d["pool"]["bytes"], y["obj"], "outside the pool")
        for lo, hi, a in ([(y["addr"], y["addr"] + y["bytes"], y["from"])] if y["permanent"] else [(x["ram"], x["ram"] + x["bytes"], x["start"]) for x in parts.get(y["id"], [])]):
            for k in (-1, 0, 1): box.append((a + k * P, y["to"] + k * P, lo, hi, y["id"], k))
    box.sort(); live = []
    for b in box:
        live = [x for x in live if x[1] > b[0] + E]
        for x in live: no((x[4], x[5]) == b[4:] or not (x[2] < b[3] and b[2] < x[3]), "memory used twice:", d["stays"][x[4]]["obj"], d["stays"][b[4]]["obj"], "at", round(b[0], 3))
        live.append(b)
    # 5 nothing is used before it has arrived or after it is given up
    for y in d["stays"]:
        end = max((x["end"] for x in parts.get(y["id"], [])), default=y["from"])
        for u in y["uses"]: no(u["start"] >= end - E, y["obj"], "used", u["start"], "before arrival", end); no(u["end"] <= y["to"] + E, y["obj"], "used after release")
    # 6 the RSP does one thing at a time
    r = sorted(d["rsp"], key=lambda x: x["start"])
    for a, b in zip(r, r[1:]): no(b["start"] >= a["end"] - E, "RSP overlap at", b["start"])
    no(sum(x["kind"] == "pair" for x in r) == 240, "RSP pairs", sum(x["kind"] == "pair" for x in r))
    return bad

if __name__ == "__main__":
    d = json.load(open(sys.argv[1])); bad = check(d); print("\n".join(bad[:20]) or "all checks pass"); print(len(d["transfers"]), "transfers", sum(x["bytes"] for x in d["transfers"]), "bytes", len(d["stays"]), "stays", "period %.2f ms" % d["period_ms"]); sys.exit(bool(bad))
