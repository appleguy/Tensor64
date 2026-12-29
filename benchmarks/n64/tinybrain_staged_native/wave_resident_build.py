"""Lower checked Tick PlanResult records to the wave transport ABI."""

import argparse
import heapq
import json
from pathlib import Path
import re

SCHEMA = "t64.tick.joint-residency.v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def event_order(deps, witness):
    check(deps.keys() == witness.keys(), "witness/event mismatch")
    after = {event: [] for event in deps}
    pending = {}
    for event, parents in deps.items():
        pending[event] = len(parents)
        for parent in parents:
            check(witness[parent]["end"] <= witness[event]["start"],
                  f"{event}: witness violates {parent}")
            after[parent].append(event)
    ready = [(witness[e]["start"], e) for e, count in pending.items() if not count]
    heapq.heapify(ready)
    order = []
    while ready:
        _, event = heapq.heappop(ready)
        order.append(event)
        for child in after[event]:
            pending[child] -= 1
            if not pending[child]:
                heapq.heappush(ready, (witness[child]["start"], child))
    check(len(order) == len(deps), "cyclic wave dependencies")
    return order


def serial_pi_order(order, deps, transfers):
    """Finish each synchronous PI transfer before any other callback or guard read."""
    joins = {}
    for t in transfers:
        if t["mode"] == "ram_hit":
            continue
        issue, join = t["events"]["pi_issue"], t["events"]["pi_join"]
        check(issue in deps[join] and issue not in joins, "invalid PI pair")
        joins[issue] = join
    deferred = set(joins.values())
    check(len(deferred) == len(joins) and not deferred.intersection(joins), "ambiguous PI pair")
    result = []
    for event in order:
        if event in deferred:
            continue
        result.append(event)
        if event in joins:
            result.append(joins[event])
    # A schedule with a required operation inside a transfer cannot run on
    # this controller. Moving the join earlier must preserve every edge.
    index = {event: i for i, event in enumerate(result)}
    check(index.keys() == deps.keys() and all(index[p] < index[e]
          for e, parents in deps.items() for p in parents), "PI join cannot be serialized")
    return result


def band_c(b):
    fields = ("layer", "expert", "row", "file_offset", "lba", "sd_sectors",
              "pi_bytes", "valid_bytes", "pi_offset")
    numbers = [b[key] for key in fields]
    check(all(type(n) is int and 0 <= n < 2**32 for n in numbers), "invalid band fields")
    check(b["file_offset"] % 512 == 0 and 0 < b["valid_bytes"] <= b["pi_bytes"] and
          b["pi_offset"] + b["pi_bytes"] <= b["sd_sectors"] * 512, "invalid band extent")
    strings = [b[k] for k in ("id", "image", "role")]
    check(all(isinstance(s, str) and s and s.isascii() and s.isprintable() for s in strings),
          "invalid band identity")
    return "{" + ",".join([*(json.dumps(s) for s in strings), *map(str, numbers)]) + "}"


def lower(payload, symbol, *, replay_only=True):
    check(re.fullmatch(r"[a-zA-Z_]\w*", symbol, re.ASCII), "invalid C symbol")
    check(payload["schema"] == SCHEMA and payload["evidence"] == "modeled", "wrong wave schema")
    deps = payload["prerequisites"]
    order = serial_pi_order(event_order(deps, payload["witness"]), deps, payload["transfers"])
    ordinal = {event: i for i, event in enumerate(order)}
    decision = payload["decision"]
    commit = decision + ".commit"
    check(order[-1] == commit, "wave must end at commit")
    leases, transfers = payload["reservations"], payload["transfers"]
    check(leases and transfers, "expected a nonempty wave")
    indexes = {r["id"]: i for i, r in enumerate(leases)}
    check(len(indexes) == len(leases), "duplicate lease")
    carry = {r["lease"]: r for r in payload["next_carry"]}
    check(len(carry) == len(payload["next_carry"]), "duplicate carry")
    check(set(payload["evictions"]) == {r["id"] for r in leases if r["incoming"] and not r["retained"]},
          "inconsistent eviction set")
    check(carry.keys() == {r["id"] for r in leases if r["retained"]}, "inconsistent carry set")
    publication = {}
    ops = {}

    def op(event, kind, i=0):
        check(event in ordinal, f"unknown event {event}")
        check(event not in ops or ops[event] == (kind, i), f"ambiguous event {event}")
        ops[event] = kind, i

    def needs(event, predecessor):
        check(predecessor in deps[event], f"{event}: missing prerequisite {predecessor}")

    op(decision + ".select", "SELECT")
    op(commit, "FENCE")
    for group in payload["groups"]:
        members = [leases[indexes[key]] for key in group["reservations"]]
        check(members and [r["band"]["id"] for r in members] == list(group["band_ids"]) and
              all(r["space"] == group["space"] and r["retained"] for r in members),
              "invalid readiness group")
        for r in members:
            needs(group["ready"], r["ready"])
            check(r["id"] not in publication, "duplicate readiness group membership")
            publication[r["id"]] = group["ready"]
        needs(commit, group["ready"])
        op(group["ready"], "FENCE")

    areas = []
    prior_ids = set()
    for r in leases:
        space, address, size = (r[key] for key in ("space", "address", "size"))
        lo, hi = r["range"]
        check(space in ("cart", "rdram"), "unknown lease space")
        b = r["band"]
        expected_size = b["sd_sectors"] * 512 if space == "cart" else b["pi_bytes"]
        gb, ga = r["guard_before"], r["guard_after"]
        check(all(type(n) is int for n in (size, lo, address, hi)) and
              size == expected_size and 0 <= lo <= address < address + size <= hi < 2**32 and
              (gb == lo and lo % 4 == 0 and address-lo >= 4 if lo < address else gb is None) and
              (ga == address + size and ga % 4 == 0 and hi-ga >= 4
               if address + size < hi else ga is None),
              f'{r["id"]}: invalid range or guards')
        acq, ready, release = (ordinal[r[key]] for key in ("acquire", "ready", "release"))
        check(acq < ready < release, f'{r["id"]}: invalid lifetime')
        for other in leases[:indexes[r["id"]]]:
            if other["space"] == space and lo < other["range"][1] and other["range"][0] < hi:
                first, second = sorted((r, other), key=lambda item: ordinal[item["acquire"]])
                needs(second["acquire"], first["release"])
        pub = publication.get(r["id"], r["ready"])
        prior, prior_ready = r["prior_lease"], r["prior_ready"]
        if r["incoming"]:
            check(prior and prior_ready and prior not in prior_ids and not deps[r["acquire"]],
                  "invalid incoming receipt")
            prior_ids.add(prior)
        else:
            check(prior is None and prior_ready is None, "unexpected incoming receipt")
        if r["retained"]:
            check(r["release"] == commit, "premature retained release")
            c = carry[r["id"]]
            check(c["band"] == b and c["space"] == space and c["address"] == address and
                  list(c["guarded_range"]) == [lo, hi] and c["ready_event"] == pub,
                  "carry does not match guarded reservation")
            needs(commit, pub)
        else:
            needs(r["release"], r["ready"])
            op(r["release"], "FENCE")
        op(r["ready"], "FENCE")
        strings = [json.dumps(r["id"]), json.dumps(pub),
                   json.dumps(prior) if prior else "NULL",
                   json.dumps(prior_ready) if prior_ready else "NULL"]
        fields = [space == "rdram", acq, release, address, size, lo, hi,
                  gb or 0, ga or 0, r["retained"]]
        areas.append(band_c(b) + "," + ",".join(strings + [str(int(n)) for n in fields]))

    work = []
    for i, t in enumerate(transfers):
        b, ev = t["band"], t["events"]
        mode = t["mode"]
        check(mode in ("fill", "cart_hit", "ram_hit"), "unknown transfer mode")
        ram = leases[indexes[t["ram"]]]
        check(ram["band"] == b and ram["space"] == "rdram" and
              ev["ram_ready"] == ram["ready"] and ev["ram_release"] == ram["release"] and
              ev["selection"] == decision + ".select", "incorrect RAM binding")
        cart_index = -1
        if mode != "ram_hit":
            cart_index = indexes[t["cart"]]
            cart = leases[cart_index]
            check(cart["band"] == b and cart["space"] == "cart" and
                  ev["cart_ready"] == cart["ready"] and ev["cart_release"] == cart["release"] and
                  ram["acquire"] == ev["pi_issue"], "incorrect cart binding")
            needs(ev["pi_issue"], cart["ready"])
            needs(ev["pi_issue"], ev["selection"])
            needs(ev["pi_join"], ev["pi_issue"])
            needs(ram["ready"], ev["pi_join"])
            needs(cart["release"], ev["pi_join"])
            op(ev["pi_issue"], "PI", i)
            op(ev["pi_join"], "JOIN", i)
            if mode == "fill":
                check(cart["acquire"] == ev["sd_issue"] and ev["sd_ready"] == cart["ready"],
                      "incorrect fill binding")
                needs(cart["ready"], ev["sd_issue"])
                needs(ev["sd_issue"], ev["selection"])
                op(ev["sd_issue"], "SD", i)
        else:
            check(t["cart"] is None, "RAM hit unexpectedly has a PI source")
        check(t["consumers"], "transfer without consumers")
        for consumer in t["consumers"]:
            needs(consumer, ram["ready"])
            needs(consumer, ev["selection"])
            needs(ram["release"], consumer)
            op(consumer, "CONSUME", i)
        work.append(f'{band_c(b)},{cart_index},{indexes[t["ram"]]}')

    events = [f'{json.dumps(e)},WR_{ops.get(e, ("BASE", 0))[0]},{ops.get(e, ("BASE", 0))[1]}'
              for e in order]
    lines = []
    for ctype, name, rows in (("wr_lease", "leases", areas), ("wr_transfer", "transfers", work),
                              ("wr_event", "events", events)):
        lines.append(f"static const struct {ctype} {symbol}_{name}[] = {{")
        lines.extend("    {" + row + "}," for row in rows)
        lines.append("};")
    lines.append(f"static const struct wr_wave {symbol} = {{ {symbol}_leases, {symbol}_transfers, "
                 f"{symbol}_events, {len(areas)}, {len(work)}, {len(events)}, {int(replay_only)} }};")
    return "\n".join(lines) + "\n"


def lower_observed(plan, grants, carry, observed, symbol):
    """Trusted typed boundary for one solver call made after route observation."""
    from dataclasses import asdict
    from codesign.tick_e2e.joint_residency import verify_plan

    check(plan.policy != "hindsight", "hindsight is replay only")
    check([asdict(band) for band in observed] == [asdict(t.band) for t in plan.transfers],
          "checked plan does not match current observed demand")
    verify_plan(plan, grants, carry=carry)
    return lower(plan.to_dict(), symbol, replay_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--arm", help="arm of the shared two-decision fixture")
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text())
        waves = payload["arms"][args.arm] if args.arm else [payload]
        generated = [lower(wave, f"wave_{i}") for i, wave in enumerate(waves)]
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        parser.exit(1, f"wave lowering: {error}\n")
    print('#include "wave_resident_runtime.inc"')
    print("".join(generated), end="")


if __name__ == "__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
