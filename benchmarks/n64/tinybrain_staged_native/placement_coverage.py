"""Map physical PI totals to distinct packets. Host plans are separate evidence."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json

from codesign.tick_e2e.coverage import transfer_coverage
from description_v8 import matrix_band


def packets(doc, phase, waves):
    """Enumerate identities, not issue order. Receipts do not carry every rank."""
    for layer, roles in enumerate(doc["attention"]):
        for role, matrix in roles.items():
            for i in range(matrix["bands"]):
                b = matrix_band(doc, matrix, layer, role, 0, i, role)
                yield role, layer, b.lba, b.pi_bytes
    for row in doc["head"]:
        yield "head", None, row["lba"], row["padded_bytes"]
    layers = set()
    for wave in waves:
        if wave["phase"] != phase:
            continue
        layer = wave["layer"]
        if layer in layers or not 0 <= layer < doc["layers"]:
            raise ValueError("duplicate or unknown layer")
        layers.add(layer)
        group = doc["expert_layers"][layer]
        used = 0
        for name in ("hit", "fill", "bypass"):
            mask = wave[name]
            if used & mask or not 0 <= mask < (1 << doc["experts"]):
                raise ValueError("overlapping or invalid expert masks")
            used |= mask
            while mask:
                expert = (mask & -mask).bit_length() - 1
                mask &= mask - 1
                for p in group["packets"]:
                    r = p["role"]
                    b = matrix_band(doc, group["roles"][r], layer, r, expert, p["index"], r)
                    yield name, layer, b.lba, b.pi_bytes
        if used != wave["used"]:
            raise ValueError("missing expert")
    if len(layers) != doc["layers"]:
        raise ValueError("incomplete layer set")


def phase_totals(doc, p, waves):
    demand, labels = [], defaultdict(list)
    for role, layer, lba, n in packets(doc, p["i"], waves):
        # Each packed band is read once per admitted phase, even for batched experts.
        key = (p["i"], lba, n)
        demand.append((key, n))
        labels[role].append(key)
    packed = transfer_coverage(demand, labels)
    if packed["total"] != dict(calls=p["direct_calls"], bytes=p["direct_bytes"]):
        raise ValueError("model packets differ from observed direct reads")
    by_role = packed["groups"]
    for role, group in p["operators"].items():
        if group["chunks"] and role not in {"gate", "down", "attention", "head"}:
            # Native reads are available only as aggregate operator counters.
            key = (p["i"], role)
            size = group["sectors"] * doc["sector_bytes"]
            demand.append((key, size))
            by_role[role] = dict(bytes=size, calls=group["chunks"])
    n = sum(n for _, n in demand)
    if n != p["pi_bytes"] or sum(v["chunks"] for v in p["operators"].values()) != p["calls"]:
        raise ValueError("unreconciled PI traffic")
    if sum(row["calls"] for row in by_role.values()) != p["calls"]:
        raise ValueError("PI call count differs")
    if by_role.get("bypass", {"bytes": 0})["bytes"] != p["resident_expert"]["bypass_bytes"]:
        raise ValueError("expert miss traffic differs")
    return dict(pi_bytes=n, calls=p["calls"], by_role=by_role), demand, labels


def token_schedule(doc, phase, waves, token):
    """Identify scheduled bytes without counting the same source as a new placement."""
    catalog = defaultdict(list)
    for role, layer, lba, n in packets(doc, phase, waves):
        if role == "head" or role in doc["attention"][0]:
            catalog[layer if layer is not None else -1, role].append((phase, lba, n))
    seen = []
    for w in token["waves"]:
        k = (w["layer"], w["role"])
        rows = [(phase, b["lba"], b["bytes"]) for b in w["packets"]]
        issued = [i for i, op, _, _ in w["actions"] if op == "PI_ISSUE"]
        if (not rows or rows != catalog.pop(k, None) or issued != list(range(len(rows)))):
            raise ValueError(f"missing, duplicated or misbound issue for {k}")
        seen.extend(rows)
    if catalog:
        raise ValueError("missing attention or head matrix")
    return seen


def check_schedule(doc, result, phase, schedule, native=None):
    """Reconcile one modeled decision. Physical counters do not establish order."""
    i = phase["i"]
    group = {"hit": "resident", "bypass": "rolling"}
    expected = Counter((group.get(r, r), -1 if layer is None else layer, lba, n)
                       for r, layer, lba, n in packets(doc, i, result["waves"]))
    jobs = []
    slots = list(schedule["layout"])
    if native is not None:
        chunks = native["phases"][str(i)]
        jobs = chunks["jobs"]
        model = schedule["model"]
        if model["packed"] != doc["image"] or not model["input"] == phase["input"] == chunks["input"]:
            raise ValueError("wrong scheduled image or input")
        slots.append(model["scratch"])
    ranges = sorted(slots)
    if any(a >= b for a, b in ranges) or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("invalid or overlapping landing ranges")
    prior, pi_idle, released = 0, 0, {}
    observed, bounce = Counter(), []
    for w in schedule["waves"]:
        if w["start"] < prior or not w["packets"]:
            raise ValueError("empty or overlapping wave")
        prior = w["end"]
        for b in w["packets"]:
            native_read = w["kind"] == "native"
            lo, n, t = b["ram"], b["bytes"], b["times"]
            homes = [slots[-1]] if native_read else schedule["layout"]
            if not any(a == lo and lo+n <= z for a, z in homes) or not 0 < b["valid"] <= n:
                raise ValueError("transfer outside its landing")
            names = ["pi_issue", "pi_join", "ram_ready", "use", "ram_release"]
            if native_read or w["kind"] == "rolling":
                names[:0] = ["sd_issue", "sd_ready"]
            if any(len(t.get(key, ())) != 2 for key in names):
                raise ValueError("incomplete transfer event")
            times = [w["start"], *(v for name in names for v in t[name]), w["end"]]
            if times != sorted(times) or t["pi_issue"][0] < max(pi_idle, released.get(lo, 0)):
                raise ValueError("early use, overlapping PI or premature landing reuse")
            pi_idle, released[lo] = t["pi_join"][1], t["ram_release"][1]
            if native_read:
                bounce.append((b["role"], b["source"], b["lba"], n, b["valid"]))
            else:
                observed[w["kind"], w["layer"], b["lba"], n] += 1
    if observed != expected:
        raise ValueError("scheduled packed identities differ from phase demand")
    if bounce != [(j["role"], j["cart"], j["lba"], j["pi_bytes"], j["valid_bytes"]) for j in jobs]:
        raise ValueError("native schedule differs from chunk map")
    size = sum(k[-1]*count for k, count in observed.items()) + sum(j[3] for j in bounce)
    calls = sum(observed.values()) + len(bounce)
    if native is not None and (calls, size) != (phase["calls"], phase["pi_bytes"]):
        raise ValueError("native and packed totals differ from physical counters")
    return dict(waves=len(schedule["waves"]), calls=calls, bytes=size,
                native_calls=len(bounce), outside_bytes=phase["pi_bytes"]-size)


def compare(doc, result, plan, attention, experts, token=None, schedule=None, native=None):
    """Compare separate host Q/K and resident tests against first-decision demand."""
    if plan["image"] != doc["image"] or doc["image_lba"] != result["packed"]["lba"]:
        raise ValueError("image mismatch")
    phases = {}
    for p in result["phases"][1:]:
        row, demand, labels = phase_totals(doc, p, result["waves"])
        phases[p["i"]] = row
        if p["i"] != 2:
            continue
        chosen, expected = [], []
        for role, layer, lba, n in packets(doc, 2, result["waves"]):
            if layer == 0 and role in doc["attention"][0] and role + "_actions" in plan:
                chosen.append((2, lba, n))
        offset = 0
        for role in doc["attention"][0]:
            actions = plan.get(role + "_actions", ())
            expected.extend(("DST", offset+i, ram) if op == "PI_ISSUE" else ("USE", offset+i, None)
                            for i, op, _, ram in actions if op in ("PI_ISSUE", "USE"))
            offset += sum(op == "PI_ISSUE" for _, op, _, _ in actions)
        # After the prefill, the first matrix starts a new run at destination 0.
        ordinal = 0
        actual, reads = [], []
        with attention.open() as src:
            for line in src:
                fields = line.strip().split(",")
                if fields[:2] == ["DST", "0"]:
                    ordinal += 1
                if ordinal != 2:
                    continue
                if fields[0] == "DST":
                    actual.append(("DST", int(fields[1]), int(fields[2])))
                elif fields[0] == "PI":
                    reads.append((2, int(fields[1]), int(fields[3])))
                elif fields[0] == "USE":
                    i = int(fields[4])
                    actual.append(("USE", i, None))
                if len(actual) == len(expected):
                    break
        # USE is keyed by its global read ordinal. DST also records the slot.
        if not chosen or reads != chosen or actual != expected:
            raise ValueError("host attention callbacks differ from the scoped plan")
        resident = []
        with experts.open() as src:
            for line in src:
                if line.startswith("XP,2,"):
                    issue = line.split(",")
                    pi = next(src).split(",")
                    if pi[0] != "PI" or pi[1] != issue[3]:
                        raise ValueError("unmatched host PI")
                    resident.append((2, int(pi[1]), int(pi[3])))
        if Counter(resident) != Counter(labels["hit"]):
            raise ValueError("expert host reads differ from measured hits")
        study = transfer_coverage(demand, {"attention": chosen, "resident": resident})
        # Keep native operator totals in bytes only, without inventing individual reads.
        row["separate_host_studies"] = dict(groups=study["groups"],
                union_bytes=study["covered"]["bytes"], outside_bytes=study["remaining"]["bytes"])
        if token is not None:
            fixed = token_schedule(doc, p["i"], result["waves"], token)
            scheduled = transfer_coverage(demand, {"fixed_link": fixed})
            row["modeled_issue_only"] = dict(waves=len(token["waves"]), **scheduled["covered"],
                                             outside_bytes=scheduled["remaining"]["bytes"])
        if schedule is not None:
            row["modeled_replay"] = check_schedule(doc, result, p, schedule, native)
    return phases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("description", "score", "plan", "attention", "experts"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--token", type=Path, help="optional per-matrix issue witness")
    cli.add_argument("--schedule", type=Path, help="optional packed or whole first-decision replay")
    cli.add_argument("--native-chunks", type=Path, help="native layout used for whole-decision replay")
    args = cli.parse_args()
    doc, score, plan = (json.loads(f.read_text()) for f in (args.description, args.score, args.plan))
    capture, = score["rolling"]["captures"].values()
    token = json.loads(args.token.read_text()) if args.token else None
    if args.native_chunks and not args.schedule:
        cli.error("--native-chunks requires --schedule")
    schedule = json.loads(args.schedule.read_text()) if args.schedule else None
    native = json.loads(args.native_chunks.read_text()) if args.native_chunks else None
    print(json.dumps(compare(doc, capture["result"], plan, args.attention, args.experts,
                             token, schedule, native), indent=2))

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
