"""Price one H6W guest, with matched seed, order and terminal W12 visibility.

Only 'paid' terms partition wall. PI, RSP and CPU views are nested observations,
never extra debits. A poll upper bound cannot identify an idle bus cycle.
"""
from statistics import mean


PIN = "e44e770c3485307a7dff841f3494352fcb80ede387797c81715d4bd7415f04b1"
ARMS = "nz/wz/hz/hr/wr/nr/nr/wr/hr/hz/wz/nz"
END = "H6W,END,mode=image_c,cases=12,errors=0,restored=1"
MASK = (1 << 32) - 1
PER_MS = 46_875
MATCH = ("nw", "wh", "nh")
PAID = ("open11", "prep", "dispatch10", "fold9", "wait10", "inv10", "drain11",
        "open12", "dispatch11", "fold10", "wait11", "inv11", "fold11",
        "drain12", "close", "host_gaps")
VIEWS = ("wall", "bytes", "high_bytes", "low_bytes", "refined", "pieces_with_busy",
         "pi_len", "pi_to_busy", "poll_uncertainty", "pi_span", "outside_pi",
         "low_span", "fold", "fold10_11", "fold_less_low", "post_fold_wait",
         "exposed_drain", "service9_off_clock", "service10", "service11",
         "fold_under_pi", "end12_from_fold10", "through12", "after12",
         "high_span", "low10_span", "low11_span", "fold10_after12", "post12_less_low")


def require(condition, why):
    if not condition:
        raise ValueError("H6W " + why)


def _pi(case, at):
    """An observed busy stamp is the last CPU busy observation, not a bus trace."""
    fmt, seed = case["format"], case["seed"]
    low = fmt == "h" and seed == "r"
    size, split = (49664, 38816) if fmt == "h" else (66048, 22432)
    cart = 0xaa660 + "nwh".index(fmt)*0x80000 + size
    dest = 7297264 if fmt == "h" else 7028976
    expected = [(11, 128, cart, dest, split),
                (11, 128, cart+split, dest+split, size-split),
                (12, 128, cart+size, dest+size, size)]
    if low:
        expected += [(10, 17, 2185952, 7423856, 128), (11, 61, 2207968, 7445872, 128)]
    out = []
    require(case["pieces"] == len(case["pi"]) == len(expected), "wrong PI count")
    for j, (p, cut) in enumerate(zip(case["pi"], expected)):
        require((p["id"], p["piece"]) == (case["id"], j) and
                tuple(p[k] for k in ("band", "row", "cart", "dest", "bytes")) == cut,
                "wrong physical cut or low row")
        begin, issued, idle = (at(p[k]) for k in ("len0", "len1", "idle"))
        busy = bool(p["first"] & 3)
        seen = at(p["busy_lo"]) if busy else issued
        last = out[-1]["idle"] if out else 0
        require(last < begin < issued <= seen < idle < case["wall"] and
                not p["first"] & 4 and not p["last"] & 7 and
                (seen > issued if busy else not p["busy_lo"] and p["first"] == p["last"]),
                "bad PI interval or observation")
        out.append(dict(piece=j, band=p["band"], row=p["row"], bytes=p["bytes"],
                        len0=begin, len1=issued, busy_lo=seen if busy else None, idle=idle,
                        pi_len=issued-begin, pi_to_busy=seen-issued, poll_uncertainty=idle-seen,
                        turn=begin-last, pi_span=idle-begin))
    return out


def observation(c):
    wall = c["wall"]
    def at(t):
        return (t-c["wall0"]) & MASK
    require(0 < wall == at(c["wall1"]) < 1 << 31 and len(c["bands"]) == 3, "bad case wall")
    low = c["format"] == "h" and c["seed"] == "r"
    winner, score = (1152, 0x46ce2ef0) if c["seed"] == "z" else (1469, 0x468b9a72)
    require(c["check"] == dict(id=c["id"], refined=2*low, raw_bad=0, dot_bad=0,
                                band_bad=0, guard_bad=0, winner=winner, score=score, ok=1),
            "wrong winner, score or audit")
    pi = _pi(c, at)
    bands = []
    for n, b in enumerate(c["bands"], 9):
        require((b["id"], b["band"], b["refined"]) == (c["id"], n, int(low and n>9)),
                "band or refinement mismatch")
        s, f, j, v, x, y = (at(b[k]) for k in ("submit", "flush", "joined", "inv", "fold0", "fold1"))
        if n == 9:
            s, f, j, v = (t-2**32 for t in (s, f, j, v))
            require(-(1 << 31) < s < f < j < v < 0, "W9 not held")
        require(s < f < j < v < x < y < wall, "unordered command or consumer")
        bands.append(dict(band=n, submit=s, flush=f, joined=j, inv=v, fold0=x, fold1=y,
                          submit_to_inv=v-s, fold=y-x, refined=b["refined"]))
    a, b, d = bands
    p, q, w = pi[:3]
    require(p["len1"] < b["submit"] < b["flush"] < a["fold0"] < a["fold1"] < b["joined"]
            and a["fold0"] < p["idle"] and max(q["idle"], b["inv"]) < w["len0"]
            and w["len1"] < d["submit"] < d["flush"] < b["fold0"] < b["fold1"] < d["joined"]
            and b["fold0"] < w["idle"], "broken overlap or W12 dependency")
    for extra, owner in zip(pi[3:], (b,d)):
        require(owner["fold0"] < extra["len0"] < extra["idle"] < owner["fold1"],
                "correction outside fold")
    # Only a positive tail past the prior invalidate (or the last fold) is
    # exposed in the *dedicated* PI drain. Earlier polls are nested in other work.
    paid = dict(open11=p["len1"], prep=b["submit"]-p["len1"],
                dispatch10=b["flush"]-b["submit"], fold9=a["fold"], wait10=b["joined"]-a["fold1"],
                inv10=b["inv"]-b["joined"], drain11=max(0, q["idle"]-b["inv"]),
                open12=w["len1"]-max(q["idle"], b["inv"]),
                dispatch11=d["flush"]-d["submit"], fold10=b["fold"], wait11=d["joined"]-b["fold1"],
                inv11=d["inv"]-d["joined"], fold11=d["fold"], drain12=max(0, w["idle"]-d["fold1"]),
                close=wall-max(w["idle"], d["fold1"]),
                host_gaps=a["fold0"]-b["flush"]+d["submit"]-w["len1"]+
                          b["fold0"]-d["flush"]+d["fold0"]-d["inv"])
    require(min(paid.values()) >= 0 and sum(paid.values()) == wall, "wall partition does not close")
    views = {k:sum(u[k] for u in pi) for k in ("bytes","pi_len","pi_to_busy","poll_uncertainty","pi_span")}
    low_span = sum(u["pi_span"] for u in pi[3:])
    overlap = sum(max(0, min(u["idle"], f["fold1"])-max(u["len0"], f["fold0"]))
                  for u in pi for f in bands)
    views.update(wall=wall, high_bytes=sum(u["bytes"] for u in pi[:3]), low_bytes=128*2*low,
                 refined=2*low, pieces_with_busy=sum(u["busy_lo"] is not None for u in pi),
                 outside_pi=wall-views["pi_span"], low_span=low_span,
                 fold=sum(f["fold"] for f in bands), fold10_11=b["fold"]+d["fold"],
                 fold_less_low=b["fold"]+d["fold"]-low_span, fold_under_pi=overlap,
                 service9_off_clock=a["submit_to_inv"], service10=b["submit_to_inv"],
                 service11=d["submit_to_inv"], post_fold_wait=paid["wait10"]+paid["wait11"],
                 exposed_drain=paid["drain11"]+paid["drain12"],
                 end12_from_fold10=w["idle"]-b["fold0"], through12=w["idle"], after12=wall-w["idle"],
                 high_span=views["pi_span"]-low_span, low10_span=pi[3]["pi_span"] if low else 0,
                 low11_span=pi[4]["pi_span"] if low else 0, post12_less_low=wall-w["idle"]-low_span,
                 fold10_after12=max(0,b["fold1"]-w["idle"]))
    require(views["pi_len"]+views["pi_to_busy"]+views["poll_uncertainty"] ==
            views["pi_span"] <= wall and low_span <= overlap <= views["fold"],
            "overlapping views inconsistent")
    return dict(id=c["id"], format=c["format"], seed=c["seed"], winner=winner, score=score,
                pi=pi, bands=bands, **paid, **views)


def _means(rows):
    return {k:mean(x[k] for x in rows) for k in PAID+VIEWS}


def _difference(x, y):
    return dict(ids=[x["id"], y["id"]], **{k:x[k]-y[k] for k in PAID+VIEWS})


def window(r, pin):
    require(pin == PIN and r["mode"] == "image_c" and r["terminal"] == END and r["timing_usable"] and
            r["boot"] == dict(build="h6win28", memory=8388608, schema=1, cases=12) and
            r["plan"]["arms"] == ARMS and len(r["cases"]) == len(r["profiles"]) == 12,
            "complete matching physical r2 receipt required")
    samples = []
    for i, (c, p, arm) in enumerate(zip(r["cases"], r["profiles"], ARMS.split("/"))):
        require((c["id"], c["format"]+c["seed"]) == (i, arm) and
                (p["id"],p["boot"],p["after"],p["data"],p["restored"]) ==
                (i,0x03071240,0x03071240,0x000f0028,1) and
                [p[k] >> 16 for k in ("on","end","off")] == [0x5b06,0x5b06,0x5b00],
                "wrong order or profile")
        samples.append(observation(c))

    metrics, means, pairs = {}, {}, {}
    for seed in "zr":
        blocks = [{s["format"]:s for s in samples[i:i+3]}
                  for i in range(0,12,3) if samples[i]["seed"] == seed]
        for fmt in "nwh":
            name = fmt+seed
            arm = means[name] = _means([block[fmt] for block in blocks])
            metrics.update({name+"_"+k:arm[k] for k in VIEWS})
            metrics[name+"_ms"] = arm["wall"]/PER_MS
        for left, right in MATCH:
            label = seed+"_"+left+"_minus_"+right
            arr = pairs[label] = [_difference(block[left], block[right]) for block in blocks]
            d = means[label] = _means(arr)
            metrics.update({label+"_"+k:d[k] for k in ("wall","bytes","pi_span","fold10_11")})
            metrics[label+"_ms"] = d["wall"]/PER_MS
            metrics[label+"_wins"] = sum(p["wall"] > 0 for p in arr)
    # Only h has directly adjacent z/r seeds. Same-mirror w and n differences
    # show baseline seed sensitivity, not a counterfactual correction price.
    seed_effects = {}
    for fmt in "nwh":
        blocks = [{s["seed"]:s for s in samples[i:i+6] if s["format"] == fmt} for i in (0,6)]
        label = fmt+"_r_minus_z"
        arr = seed_effects[label] = [_difference(block["r"], block["z"]) for block in blocks]
        d = means[label] = _means(arr)
        metrics.update({label+"_"+k:d[k] for k in ("wall","through12","after12","low_span","post12_less_low")})
    return dict(metrics=metrics, samples=samples, pairs=pairs, means=means, seed_effects=seed_effects, paid_fields=PAID,
                scope="Held W9 and resident W10 to folded W11 and W12 PI ACK. Synthetic inputs. "
                      "All 12 cases retained. Positive left minus right favors right. "
                      "Only paid_fields are additive. Other views overlap. Units Count unless labeled.")
