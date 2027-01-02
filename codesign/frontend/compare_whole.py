"""Imported whole model against a work list the planner uses. Lists every difference.

Usage: compare_whole.py reference.json imported.json [routes.json]
With a routes file, also the blocks of the chosen experts alone (which experts run is run-time data)."""
import json
import sys
from collections import Counter

JOB_FIELDS = ("choice",)


def blocks(work):
    return [(s, b) for s in work["stages"] for b in s["blocks"]]


def compare(reference, imported, options=()):
    ref = {**reference, "stages": [s for s in reference["stages"] if s["op"] not in options]}
    a, b = {x["name"]: (s, x) for s, x in blocks(ref)}, {x["name"]: (s, x) for s, x in blocks(imported)}
    shared = a.keys() & b.keys()
    out = {"blocks": (len(a), len(b)), "same name": len(shared),
           "only reference": Counter(n.rsplit(" ", 1)[0] for n in a.keys() - b.keys()).most_common(4),
           "only import": Counter(n.rsplit(" ", 1)[0] for n in b.keys() - a.keys()).most_common(4),
           "bytes differ": Counter((a[n][1]["bytes"], b[n][1]["bytes"]) for n in shared if a[n][1]["bytes"] != b[n][1]["bytes"]),
           "choice differs": sum(a[n][1].get("choice") != b[n][1].get("choice") for n in shared),
           "stage of block differs": Counter((a[n][0]["op"], b[n][0]["op"]) for n in shared if a[n][0]["op"] != b[n][0]["op"]).most_common(4),
           "job and kernel": Counter((a[n][1].get("job"), b[n][1]["kernel"]) for n in shared).most_common(),
           "stage ops, reference": [s["op"] for s in ref["stages"]] == [s["op"] for s in imported["stages"]]}
    names = {s["op"]: s for s in imported["stages"]}
    order, positions, release, codes = [], [], [], []
    for s in ref["stages"]:
        t = names.get(s["op"])
        if t is None:
            continue
        mine, theirs = [x["name"] for x in t["blocks"]], [x["name"] for x in s["blocks"]]
        if mine != theirs:
            order.append(s["op"])
        if s.get("positions", "all") != t["positions"]:
            positions.append((s["op"], s.get("positions"), t["positions"]))
        if s.get("known_after") != t.get("known_after"):
            release.append((s["op"], s.get("known_after"), t.get("known_after")))
        x, y = {c["input"] for c in s.get("codes", [])}, {c["input"] for c in t.get("codes", [])}
        codes += [(who, name) for who, only in (("reference only", x - y), ("import only", y - x)) for name in only]
    out.update({"stages with another block order": len(order), "first such": order[:3], "positions differ": positions,
                "release differs": release[:4],
                "codes differ": Counter((who, " ".join(w for w in name.split() if not w.isdigit())) for who, name in codes).most_common()})
    return out


def chosen(work, routes):
    """The blocks one token runs when the router picks what the routes file recorded."""
    picks = {(str(i), e) for i, layer in enumerate(routes["layers"]) for e in layer["experts"]}
    kept = [x for s, x in blocks(work) if s["op"] != "output" and ("choice" not in x or tuple(x["choice"]) in picks)]
    return len(kept), sum(x["bytes"] for x in kept)


if __name__ == "__main__":
    reference, imported = (json.load(open(p)) for p in sys.argv[1:3])
    alternatives = ("coarse output", "chosen rows, cart", "chosen rows, card")
    for key, value in compare(reference, imported, alternatives).items():
        print(f"{key}: {dict(value) if isinstance(value, Counter) else value}")
    print("reference stages left out as alternatives:", [s["op"] for s in reference["stages"] if s["op"] in alternatives])
    print("header tensors without a block:", len(imported["other_weights"]))
    if len(sys.argv) > 3:
        print("chosen experts only: %d blocks, %d bytes" % chosen(imported, json.load(open(sys.argv[3]))))


def cost_lines(work):
    """Total of every cost of a priced list, {(kind of step, what): us}; the one-pass word scan only."""
    lines, coded = Counter(), set()

    def add(where, what, cost):
        if isinstance(cost, dict):
            for field, value in cost.items():
                lines[where, f"{what} per {field}"] += value
        elif cost:
            lines[where, what] += cost

    for stage in work["stages"]:
        if "one pass" not in stage.get("when", {}).get("word scan", ["one pass"]):
            continue
        where = " ".join(w for w in stage["op"].split() if not w.isdigit())
        for key in ("pre_cpu", "pre_rsp"):
            add(where, key, stage.get(key))
        for c in stage.get("codes", []):
            if c["input"] not in coded:
                coded.add(c["input"])
                add(where, "input code", c.get("us") or c.get("either", {}).get("code", {}).get("us"))
        for item in (stage, *stage["blocks"]):
            if item is not stage:
                for key in ("cpu", "rsp", "alone_cpu_us"):
                    add(where, f"block {key}", item.get(key))
                if "job" in item:
                    for n, (us, _) in work["jobs"][item["job"]]["rsp_measured"].items():
                        lines[where, f"block launch, {int(n):2} positions"] += us
                    add(where, "block launch set-up", work["jobs"][item["job"]]["alone"]["launch set-up"][0])
            for way, costs in item.get("either", {}).items():
                for key, cost in costs.items():
                    add(where, f"if {way.split(',')[0]}{', ' + way.split(', ')[1] if ', ' in way else ''}: {key}", cost)
    return lines


def compare_costs(reference, imported):
    a, b = cost_lines(reference), cost_lines(imported)
    return [(where, what, a[where, what], b[where, what]) for where, what in sorted(a.keys() | b.keys())
            if abs(a[where, what] - b[where, what]) > 1e-6]
