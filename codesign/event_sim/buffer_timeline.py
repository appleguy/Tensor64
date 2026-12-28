"""Independent checks for a predicted FIFO schedule.

Only the order of observations grants ownership. This pass does not use the
simulator's pending-completion timestamps or its slot allocator.
"""
from collections import Counter, defaultdict

from .buffer_planning import validate_leases
from .buffer_search import Lease, Option, optimize, place


def select(rows, budget, samples):
    """Use Tick's exact fit solver on the best observed policy per geometry.

    Each option reserves its scratch allocation for the whole run. Subsequent
    checks independently replay shorter lifetimes on the selected cells.
    """
    pools = {"cart": budget.cart, "ram": budget.ram}
    options = [Option(name, round(r["partial"] * samples),
                      tuple(Lease(k, 0, 1, r[k]) for k in pools)) for name,r in rows.items()]
    result = optimize([options], {k: len(v) for k,v in pools.items()})
    choice, = result.choices
    selected = rows[choice.name]
    cells = {k:list(v[:selected[k]]) for k,v in pools.items()}
    # The linked addresses have priority over anonymous spare cells.
    assigned = place(result, cells, address_spaces={"cart":"cart", "ram":"ram"},
                     atom_bytes={"cart":budget.page_bytes, "ram":budget.landing_bytes})
    if result.cost != result.lower_bound or any(
            set(assigned[0, i]) != set(cells[k]) for i,k in enumerate(pools)):
        raise ValueError("allocation and placement disagree")
    return dict(geometry=choice.name, total_ticks=result.cost, samples=samples,
                cells=cells, transitions=result.transitions)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def verify(events, chunk, plan, budget, retained, addresses, transfers, sector=512,
           pi_page=128*1024):
    """Sweep events in causal order. Do not sort ties by timestamp.

    A merged read has one SD source but a separate PI transfer per consumer.
    Its page remains live through the last such restore. A resident hit has
    no SD ticket at all. Values in cart are offsets, not PI bus addresses.
    """
    pos, ticks = defaultdict(dict), defaultdict(dict)
    control = source = None
    sources, pages, dest, release = {}, {}, {}, {}
    starts, ends, last = [], [], -1
    demand = []
    for seq, (when, op, idx, *more) in enumerate(events):
        _require(when >= last, "time ran backwards")
        last = when
        if op in ("pi_busy", "sd_busy"):
            _require((control == idx) if op == "pi_busy" else
                     (control is None and source == idx), "probe on unowned engine")
            continue
        _require(op not in pos[idx], "duplicate event")
        pos[idx][op], ticks[idx][op] = seq, when
        if op == "cart_acquire":
            pages[idx], = more
        elif op == "cart_release":
            slot, = more
            _require(slot == pages.get(idx), "lost merged source")
            release[idx] = seq
        elif op == "sd_issue":
            _require(control is None and source is None, "SD issued before restore or prior join")
            source = idx
        elif op == "sd_confirm":
            _require(source == idx and control is None, "SD confirmed during PI or out of order")
            source = None
        elif op == "ram_acquire":
            dest[idx], = more
            _require(control is None, "landing acquired during prior PI")
        elif op == "pi_source":
            sources[idx] = tuple(more)
        elif op == "pi_issue":
            _require(control is None and idx in sources, "missing PI source or double issue")
            control = idx
            demand.append(idx)
        elif op == "pi_idle":
            _require(control == idx, "PI idle without owner")
        elif op == "pi_join_restore":
            _require(control == idx and "pi_idle" in pos[idx], "restore without PI completion")
            control = None
        elif op == "consume_begin":
            _require(len(starts) == len(ends), "concurrent foreground consumers")
            starts.append(idx)
        elif op == "consume_end":
            _require(len(starts) > len(ends) and starts[-1] == idx, "unowned consumer release")
            ends.append(idx)
        elif op != "carry_done":
            raise ValueError(f"unknown lease event {op}")
    ids = [c.index for c in chunk]
    ordinal = {idx: i for i, idx in enumerate(ids)}
    _require(control is source is None and demand == starts == ends == ids
             and set(pos) == set(ids), "incomplete ordered replay")
    leases = []
    stats = Counter()
    lookup = {c.index: c for c in chunk}
    readers = defaultdict(list)
    example = {}
    pi_steps = ("ram_acquire", "pi_source", "pi_issue", "pi_idle", "pi_join_restore",
                "consume_begin", "consume_end")
    for i, call in enumerate(chunk):
        idx = call.index
        row = pos[idx]
        _require(all(k in row for k in pi_steps) and all(row[a] < row[b]
                 for a,b in zip(pi_steps, pi_steps[1:])), "consumer before PI restore")
        role, first = sources[idx]
        expected = ("scratch" if idx not in transfers else
                    "hit" if transfers[idx].resident else "fill")
        _require(role == expected and first in lookup, "incorrect PI source kind")
        if role == "hit":
            _require("sd_issue" not in row and "sd_confirm" not in row and first == idx,
                     "SD command charged on a hit")
        else:
            prefix = pos[first]
            _require("sd_issue" in prefix and "sd_confirm" in prefix and
                     prefix["sd_issue"] < prefix["sd_confirm"] < row["pi_issue"],
                     "PI before SD confirmation")
            readers[first].append(idx)
        if role == "scratch":
            _require(first in pages and 0 <= pages[first] < plan.cart, "unallocated scratch")
            page = budget.cart[pages[first]]
            offset = (call.sector-lookup[first].sector)*sector
            _require(0 <= offset and offset + call.sectors*sector <= budget.page_bytes,
                     "merged source overflow")
            cart = page+offset
        else:
            _require(first == idx and idx in addresses and idx not in pages,
                     "unbacked permanent source")
            cart = addresses[idx]
        carry = retained.get(idx, 0)
        _require(bool(carry) == ("carry_done" in row), "missing or extra carry")
        if carry:
            _require(carry == sector and i and
                     chunk[i-1].sector+chunk[i-1].sectors == call.sector and
                     pos[ids[i-1]]["consume_end"] < row["carry_done"] < row["consume_begin"],
                     "carry outside previous last use or wrong sector")
            if plan.ram == 1:
                _require(row["carry_done"] < row["ram_acquire"], "in-place carry overwritten")
            stats["carries"] += 1
        stop = row["consume_end"]
        if plan.ram > 1 and i+1 < len(ids) and retained.get(ids[i+1]):
            stop = pos[ids[i+1]].get("carry_done", -1)
            _require(stop > row["consume_end"], "old landing dropped before carry")
        slot = dest[idx]
        _require(0 <= slot < plan.ram and carry+call.sectors*sector <= budget.landing_bytes,
                 "unbacked PI destination")
        leases.append((slot, Lease("ram", row["ram_acquire"], stop+1)))
        stats[role] += 1
        # A wide grouped read can straddle several staging pages. PI is
        # still charged one additional piece for every interior boundary.
        stats["pi_pieces"] += 1 + ((cart % pi_page)+call.sectors*sector-1)//pi_page
        stats["pi_bytes"] += call.sectors*sector
        if role != "hit":
            stats["sd_bytes"] += call.sectors*sector
        if role not in example or (carry and not example[role]["carry"]):
            example[role] = dict(callback=idx, source=first, cart=cart, bytes=call.sectors*sector,
                                 dst=budget.ram[slot]+carry, carry=carry, edges=ticks[idx],
                                 sd_confirm=ticks[first].get("sd_confirm"))
    for head, members in readers.items():
        _require(head == members[0] and
                 all(ordinal[a]+1 == ordinal[b] and lookup[b].boundary == "within" and
                     lookup[a].sector+lookup[a].sectors == lookup[b].sector
                     for a,b in zip(members, members[1:])), "noncontiguous command")
        if head in pages:
            _require(pos[head]["cart_acquire"] < pos[head]["sd_issue"] and
                     release.get(head, -1) > pos[members[-1]]["pi_join_restore"],
                     "cart page recycled before final PI handback")
            leases.append((pages[head], Lease("cart", pos[head]["cart_acquire"], release[head]+1)))
        length = sum(lookup[key].sectors*sector for key in members)
        stats["card_starts"] += (length+pi_page-1)//pi_page
    _require(pages.keys() == release.keys() and set(pages) <= set(readers)
             and set(readers) == {idx for idx in pos if "sd_issue" in pos[idx]},
             "orphaned page or SD command")
    peaks = validate_leases(leases, budget)
    stats["commands"] = len(readers)
    stats["pi_transfers"] = len(ids)
    stats["events"] = len(events)
    return dict(counts=dict(stats), peaks=peaks, examples=example)
