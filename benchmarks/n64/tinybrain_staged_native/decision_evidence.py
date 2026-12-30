"""Independent enumeration and outcome comparisons for deployed decision tables.

Only the pre-route rows are allowed to select a binary. A wider search and a
measured pair challenge that choice separately, never feeding it future routes.
"""
from fractions import Fraction


def key(row):
    return tuple(map(tuple, row["windows"])), tuple(row["issues"])


def elapsed_cost(row):
    extra = row.get("exposed_issue_ticks", 0)
    if type(extra) is not int or extra < 0:
        raise ValueError("invalid exposed issue cost")
    contact = row.get("exposed_contact_ticks", 0)
    if type(contact) is not int or row["wall"]+extra+contact < 0:
        raise ValueError("invalid exposed contact delta")
    return row["wall"] + extra + contact


def value(row, prices):
    return sum(weight * (elapsed_cost(row) if field == "wall" else row["metrics"].get(field, 0))
               for field, weight in prices.items())


def eligible(audit):
    policy = audit.get("timing")
    rows = audit["rows"]
    if policy is None:
        return range(len(rows))
    origin, margin = policy["incumbent"], policy["margin_ticks"]
    if (type(origin) is not int or not 0 <= origin < len(rows)
            or type(margin) is not int or margin < 0):
        raise ValueError("invalid timing incumbent or margin")
    return [i for i, row in enumerate(rows) if i == origin
            or elapsed_cost(rows[origin]) - elapsed_cost(row) > margin]


def objective(row, audit):
    sensitivity = value(row, audit["prices"])
    return (elapsed_cost(row), sensitivity) if "timing" in audit else (sensitivity,)


def winner(audit):
    """Check integer costs and first-row tie breaking without the solver."""
    rows, index, prices = audit["rows"], audit["index"], audit["prices"]
    if not rows or audit["truncated"] or not 0 <= index < len(rows):
        raise ValueError("incomplete decision search")
    costs = [value(row, prices) for row in rows]
    if [cost - costs[0] for cost in costs] != [row["delta"] for row in rows]:
        raise ValueError("recorded costs differ from the decision objective")
    allowed = eligible(audit)
    contacts = audit.get("contact_prices", {})
    if contacts.get("priced") or any("exposed_contact_ticks" in row for row in rows):
        if (contacts.get("priced") is not True or not contacts.get("basis")
                or "timing" not in audit or any("exposed_contact_ticks" not in row for row in rows)
                or rows[audit["timing"]["incumbent"]]["exposed_contact_ticks"] != 0):
            raise ValueError("incomplete exposed contact comparison")
    if index not in allowed:
        raise ValueError("selected change did not clear the timing margin")
    if audit["status"] == "OPTIMAL":
        if index != min(allowed, key=lambda i: objective(rows[i], audit)):
            raise ValueError("selected row differs from independent enumeration")
    elif audit["status"] == "FEASIBLE":
        if "timing" not in audit and costs[index] > costs[0]:
            raise ValueError("feasible incumbent regressed")
    elif audit["status"] != "UNKNOWN" or index != audit.get("timing", {}).get("incumbent", 0):
        raise ValueError("invalid fallback selection")
    return rows[index]


def verify_selection(layout, row, waves):
    """Check the exported destination and actual per-wave issue order."""
    if layout != row["windows"]:
        raise ValueError("exported layout differs from selected row")
    priced = "exposed_issue_ticks" in row
    launches = row.get("early_launches")
    if priced and (launches is None or len(launches) != len(waves)):
        raise ValueError("missing priced issue schedule")
    for j, (w, early) in enumerate(zip(waves, row["issues"], strict=True)):
        events = {(i, op): n for n, (i, op, _, _) in enumerate(w["actions"])}
        n = len(w["packets"])
        actual = tuple(i for i in range(1, n)
                       if events[i, "PI_ISSUE"] < events[i - 1, "USE"])
        expected = tuple(launches[j]) if priced else tuple(range(1, n)) if early else ()
        if actual != expected or (actual and not early):
            raise ValueError("exported dense issue order differs from selected row")


def check_dense(description, export, waves):
    """Rebuild dense demand directly from packet geometry and backing spans."""
    if description["image"] != export["image"]:
        raise ValueError("wrong packed image")
    cursor, end = export["memory"]["attention_cart"]
    stream = iter(waves)
    for layer, roles in enumerate(description["attention"]):
        for role in description.get("attention_order", ("q", "k", "v", "o")):
            matrix = roles[role]
            size = matrix["padded_bytes"]
            sectors, remainder = divmod(size, description["sector_bytes"])
            if remainder:
                raise ValueError("unaligned matrix stride")
            packets = [dict(lba=matrix["first_lba"] + i * sectors,
                            source=cursor + i * size, bytes=size, valid=matrix["valid_bytes"],
                            row=i * matrix["rows"], rows=matrix["rows"])
                       for i in range(matrix["bands"])]
            w = next(stream, None)
            if not w or (w["layer"], w["role"], w["packets"]) != (layer, role, packets):
                raise ValueError(f"dense demand differs at layer {layer} {role}")
            cursor += size * len(packets)
    if cursor != end or len(description["attention"]) != description["layers"]:
        raise ValueError("attention demand does not fill its declared span")
    cursor, end = export["memory"]["head_cart"]
    head = next(stream, None)
    if not head or head["role"] != "head" or next(stream, None) is not None:
        raise ValueError("missing or extra dense wave")
    for packet, band in zip(head["packets"], description["head"], strict=True):
        if packet != dict(lba=band["lba"], source=cursor, bytes=band["padded_bytes"],
                          valid=band["valid_bytes"], row=band["row"], rows=band["rows"]):
            raise ValueError("head demand differs from model")
        cursor += band["padded_bytes"]
    if cursor != end:
        raise ValueError("head demand does not fill its declared span")


def check_observed(inputs, base, export):
    """Independently expand observed ranks and native records, after selection."""
    doc = inputs.description
    routed = inputs.ranked()
    if (base["model"]["packed"] != doc["image"]
            or base["model"]["position"] != routed[0]["position"]
            or base["model"]["input"] != inputs.native["input"]
            or inputs.memory(export["layout"]) != export["memory"]):
        raise ValueError("decision, model or memory binding differs")
    demand = {}
    for layer, route in routed.items():
        shape = doc["expert_layers"][layer]
        for rank, expert in enumerate(route["ids"]):
            packets = []
            for item in shape["packets"]:
                role = item["role"]
                m = shape["roles"][role]
                stride, rem = divmod(m["padded_bytes"], doc["sector_bytes"])
                if rem or not 0 <= item["index"] < m["bands"]:
                    raise ValueError("invalid expert band")
                lba = m["first_lba"] + (expert * m["bands"] + item["index"]) * stride
                packets.append((role, lba, m["padded_bytes"], m["valid_bytes"], item["row"]))
            demand[layer, rank, expert] = packets
    native, actual = [], {}
    for w in base["waves"]:
        if w["kind"] == "native":
            native.extend((p["role"], p["lba"], p["bytes"], p["valid"], p["source"])
                          for p in w["packets"])
        elif w["kind"] in ("resident", "rolling"):
            key = w["layer"], w["rank"], w["expert"]
            actual.setdefault(key, []).extend(
                (p["role"], p["lba"], p["bytes"], p["valid"], p["row"]) for p in w["packets"])
    if actual != demand:
        raise ValueError("expert packets differ from observed ranks and declared bands")
    if native != [(j["role"], j["lba"], j["pi_bytes"], j["valid_bytes"], j["cart"])
                  for j in inputs.native["jobs"]]:
        raise ValueError("native demand differs from measured reads")


def challenge(narrow, wide):
    """Require the same priced alternatives in the overlap, then test omissions."""
    def demand(doc):
        return [(w["layer"], w["role"], w["packets"]) for w in doc["waves"]]
    a, b = narrow["audit"], wide["audit"]
    chosen = winner(a)
    winner(b)
    if (narrow["memory"] != wide["memory"] or demand(narrow) != demand(wide)
            or a["prices"] != b["prices"] or a.get("contact_prices") != b.get("contact_prices")):
        raise ValueError("different demand, grants or prices")
    candidates = {key(r): r for r in b["rows"]}
    if len(candidates) != len(b["rows"]):
        raise ValueError("duplicate challenger choice")
    for r in a["rows"]:
        other = candidates.get(key(r))
        fields = ("metrics", "wall", "program", "exposed_issue_ticks", "early_launches",
                  "exposed_contact_ticks")
        if other is None or any(r.get(k) != other.get(k) for k in fields):
            raise ValueError("cannot compare different or missing shared alternatives")
    def reference(audit):
        if "timing" in audit:
            timing = audit["timing"]
            return key(audit["rows"][timing["incumbent"]]), timing["margin_ticks"]
    if reference(a) != reference(b):
        raise ValueError("different timing policies")
    best = min((b["rows"][i] for i in eligible(b)), key=lambda row: objective(row, b))
    if "timing" in b:
        saving = elapsed_cost(chosen) - elapsed_cost(best)
        if saving > 0:
            raise ValueError(f"{best['label']} saves {saving} modeled ticks")
        return
    regret = value(chosen, b["prices"]) - value(best, b["prices"])
    if regret:
        raise ValueError(f"{best['label']} beats {chosen['label']} by {regret} modeled units")


def measured(waves, plan, score, description):
    """Compare whole-run Count against the other arm of a matched physical pair."""
    if not score["matched"] or score["run_mismatches"] or any(p["mismatches"] for p in score["phases"]):
        raise ValueError("unmatched physical pair")
    chosen = winner(waves["audit"])
    windows, profile = key(chosen)
    if len(windows) != 2:
        raise ValueError("paired offsets require two landings")
    start, _ = plan["homes"]["jp_landing_arena"]
    options = {key(r)[0][1][0] - start for r in waves["audit"]["rows"] if key(r)[1] == profile}
    observations, reference, phases = {}, None, {}
    steps = [(len(w["packets"]), enabled) for w, enabled in zip(
        waves["waves"], profile, strict=True)]
    def counters(part):
        return (sum(n for n, _ in part), sum(n - 1 for n, early in part if early))
    attention, head = counters(steps[:-1]), counters(steps[-1:])
    for arm in ("baseline", "selected"):
        capture, = score[arm]["captures"].values()
        r = capture["result"]
        if (not r["physical"] or not r["ids"]["stop"] or r["landings"] != 2
                or not r["state"]["quiesced"] or r["state"]["error"]
                or r["packed"]["lba"] != description["image_lba"]):
            raise ValueError("incomplete physical outcome")
        decisions = [p for p in r["phases"] if p.get("input") is not None]
        if not decisions or len(decisions) != r["ids"]["steps"]:
            raise ValueError("incomplete physical trajectory")
        for p in decisions:
            for field, expected in (("atpi", attention), ("joint", head)):
                if (p[field]["pi"], p[field]["overlap"]) != expected:
                    raise ValueError("measured issue profile differs from selection")
        identity = (r["packed"], [(p["input"], p["output"], p["sd_calls"],
                                   p["sd_bytes"], p["calls"], p["pi_bytes"]) for p in decisions])
        if reference is not None and reference != identity:
            raise ValueError("different physical trajectory or transfer demand")
        reference = identity
        observations[r["offset"]] = Fraction(r["ids"]["total"], r["hz"])
        phases[r["offset"]] = (Fraction(r["phases"][1]["ticks"], r["hz"]),
                               Fraction(sum(p["ticks"] for p in decisions), r["hz"] * len(decisions)))
    offset = windows[1][0] - start
    if len(observations) != 2 or not observations.keys() <= options or offset not in observations:
        raise ValueError("physical pair is outside the candidate set")
    fastest = min(observations, key=observations.get)
    difference = observations[offset] - observations[fastest]
    if difference:
        prefill, decode = (float(a-b)*1000 for a,b in zip(phases[offset], phases[fastest]))
        raise ValueError(f"+{offset:#x} vs +{fastest:#x} measured +{float(difference)*1000:.3f} ms "
                         f"through handback, prefill {prefill:+.3f} ms, mean decode {decode:+.3f} ms. "
                         "One pair, repeatability unresolved")


# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
