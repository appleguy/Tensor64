"""One command for any model: work, prompt length and reply length to times and idle.

    whole_reply.py WORK.json MACHINE.json --prompt 22 --reply 10 [--picks PICKS.json | --uniform-picks SEED]

WORK.json describes one pass over the model: stages in order, and per stage the
blocks it reads. A cost in microseconds is a number (for each position) or
{"pass": once, "position": for each position, "past": for each position and each
earlier position}. A stage with "positions": "last" runs for the last position
only. A block with "choice": [group, item] is read only if a position picked it.
With "early_after": stage it may be read from then on, before the choice is final,
if a position's picks also list the item under "early" (a guess that was right).
Early items go first. Reads for wrong guesses are not charged.
A stage or block with "kind" and "either": {processor: costs} can run in more than
one place, on top of its own costs; the planner picks one for each kind.
A block's "alone_cpu_us" is CPU work between two launches: it waits for both processors
and the RSP stands idle for it. Plain "cpu" can run beside the block's RSP time.
Costs may also name a "job" from work["jobs"] and its "launches" (see launches.py);
the planner then picks how many positions a launch carries and which code stays loaded.
work["prepare_ahead"] = {option: {"ready": {job: {"launch": share, "block": share}}, "ram_bytes": n,
"start_us": {job: us}}} lists ways to do CPU work of a job before the RSP halts: that share of the
job's "alone" time, and of its block's "alone_cpu_us", runs beside the RSP instead. Shares come from a
replay of single launches (launch_queue.py); start_us is extra CPU time a launch; ram_bytes is kept in RDRAM.
A stage's "codes": [{"input": name, "format": number format, "us": cost}] lists the vectors its matrices read and the
CPU cost to code each. Name it at every stage that needs it: it is charged once a pass and format, at its first use.
work["options"] = {name: [option, ...]} offers different programs for the same result. A stage, or a row of pool,
ram_fixed, cart_fixed or small_read, with "when": {name: [options]} exists only under those options; the planner picks one of each.
The planner also picks the order in which a stage runs its picked items.
Nothing here knows a model's name, sizes or layer count.
"""

import argparse
import itertools
from collections import Counter
import json
import math
import multiprocessing
import random
import time
import zlib
from copy import deepcopy
from pathlib import Path

from check_list import check
from coverage import coverage, lines
from geometry import CART_WINDOWS, PlacementError
from launches import Launches, kept_choices, largest, useful_sizes
from workload import ONCE, expand

RESOURCES = ("CPU", "RSP", "PI", "SD")
HEAD = "blocks of each group kept in the cartridge"
ORDER = "order of the picked items"
AHEAD = "launches prepared ahead"
PASS = "prompt positions a pass"
FREED = "working areas of the prompt, later"
HOLD = "weights that stay from the second word on"
BANKS = "cartridge bank of each card page"
ORDERS = ("listed", "alternate", "most used first")
CPU_MORE = ("cpu_beside", "cpu_beside_rsp", "cpu_beside_both", "cpu_refills", "cpu_writebacks")     # what comes with CPU work; see the list of costs below
COSTS = ("cpu", "rsp", "pre_cpu", "pre_rsp", "parallel_cpu_us", "alone_cpu_us", *CPU_MORE, "alone_beside", "rsp_moves")


def cost(price, count, start):
    """Microseconds for count positions that follow start earlier ones."""
    if isinstance(price, dict):
        unknown = set(price) - {"pass", "position", "past"}
        if unknown:
            raise ValueError(f"unknown cost parts {sorted(unknown)}")
        past = count * start + count * (count - 1) // 2
        return price.get("pass", 0.) + count * price.get("position", 0.) + past * price.get("past", 0.)
    return count * price


def together(one, two):
    """Two costs of the same item as one."""
    if not isinstance(one, dict) and not isinstance(two, dict):
        return one + two
    one, two = (row if isinstance(row, dict) else {"position": row} for row in (one, two))
    return {key: one.get(key, 0.) + two.get(key, 0.) for key in {**one, **two}}


def uniform_picks(work, positions, seed):
    """Stated stand-in for a recorded choice: every item equally likely."""
    draw = random.Random(seed)
    return [{group: draw.sample(range(row["items"]), row["take"])
             for group, row in work["choices"].items()} for _ in range(positions)]


def in_order(blocks, how):
    """Blocks of picked items, item by item. Alternate: most used, least used, second most used, ..."""
    uses = {}
    for item, users, _ in blocks:
        uses[item] = users
    names = list(uses)
    if how != "listed":
        names.sort(key=lambda item: -uses[item])
    if how == "alternate":
        names = [names[k//2] if k % 2 == 0 else names[-1 - k//2] for k in range(len(names))]
    place = {item: k for k, item in enumerate(names)}
    return [block for _, _, block in sorted(blocks, key=lambda row: place[row[0]])]


def pass_stages(work, start, count, picks, prefix, launches, how="listed"):
    """Stages of one pass over count positions, with names of their own."""
    work = dict(work)
    rows = work.get("small_read") or ()
    rows = [rows] if isinstance(rows, dict) else rows
    # Every position looks up a row of its own.
    work["small_read"] = [dict(row, name=f'{row["name"]} {prefix}{k}') for row in rows
                          for k in range(1 if row.get("positions") == "last" else count)]
    stages, coded = [], set()

    def run(item, cpu, rsp, users):
        for name, times in item.pop("runs", ()):
            added = launches.run(name, times, users)
            share = launches.ready.get(name, {}).get("block", 0.)
            if share and item.get("alone_cpu_us"):
                item[cpu] += item["alone_cpu_us"] * share
                item["alone_cpu_us"] *= 1 - share
            item[cpu] += added["cpu"]
            item[rsp] += added["rsp"]
            if added["moves"]:
                item["rsp_moves"] = item.get("rsp_moves", 0.) + added["moves"]
            if added["alone"]:
                if "pre_cpu" in item:
                    item["pre_cpu"] += added["alone"]
                else:
                    item["alone_cpu_us"] = item.get("alone_cpu_us", 0.) + added["alone"]

    for index, source in enumerate(expand(work)["stages"]):
        stage = deepcopy(source)
        here = 1 if stage.pop("positions", "all") == "last" else count
        begin = start + count - here
        stage["op"] = prefix + stage["op"]
        stage["token_start"] = index == 0
        for key in STEP_COSTS:
            if key in stage:
                stage[key] = cost(stage[key], here, begin)
        # A vector read by several matrices is coded once a pass and number format, at its first use.
        for row in stage.pop("codes", ()):
            if (row["input"], row["format"]) not in coded:
                coded.add((row["input"], row["format"]))
                for key, us in (("pre_cpu", row["us"]), *((key, row[key]) for key in CPU_MORE if key in row)):
                    stage[key] = stage.get(key, 0.) + cost(us, here, begin)
        run(stage, "pre_cpu", "pre_rsp", here)
        blocks, ahead = [], []
        for block in stage["blocks"]:
            users = here
            fence = block.pop("early_after", None)
            choice = block.pop("choice", None)
            if choice is not None:
                group, item = choice
                block["item"] = [group, item]        # which pick it belongs to, for its order and its transfers
                users = sum(item in pick[group] for pick in picks[count-here:])
                if not users:
                    continue
                if fence and any(item in pick.get("early", {}).get(group, ()) for pick in picks[count-here:]):
                    block["prefetch_after"] = prefix + fence
            if not block.get("lookup"):
                for key in BLOCK_COSTS:
                    if key in block:
                        block[key] = cost(block[key], users, begin)
                run(block, "cpu", "rsp", users)
            (ahead if "prefetch_after" in block else blocks).append((tuple(choice) if choice else block["name"], users, block))
        if how != "listed" and any("choice" in block for block in source["blocks"]):
            ahead, blocks = in_order(ahead, how), in_order(blocks, how)
        else:
            ahead, blocks = ([row[2] for row in rows] for rows in (ahead, blocks))
        blocks = stage["blocks"] = ahead + blocks
        for use in (stage, *blocks):
            if "known_after" in use:
                use["known_after"] = prefix + use["known_after"]
        stages.append(stage)
    return stages


def kinds(work):
    """Every kind of work with a choice of processor, and its options in listed order."""
    found = {}
    for stage in work["stages"]:
        for item in (stage, *stage["blocks"]):
            if "either" in item:
                names = tuple(item["either"])
                if not names or found.setdefault(item["kind"], names) != names:
                    raise ValueError(f'{item["kind"]}: every use must offer the same processors')
    return found


def under(work, where):
    """The work left when one option of each name in work["options"] is taken; the first is the default."""
    options = work.get("options", {})
    taken = {name: where.get(name, names[0]) for name, names in options.items()}
    if any(taken[name] not in names for name, names in options.items()):
        raise ValueError(f"no such option: {taken}")

    def kept(rows):
        for row in rows:
            when = row.get("when", {})
            if unknown := {name for name, names in when.items() if not set(names) <= set(options.get(name, ()))}:
                raise ValueError(f"when names options nobody offers: {sorted(unknown)}")
            if all(taken[name] in names for name, names in when.items()):
                yield {key: value for key, value in row.items() if key != "when"}
    lists = {key: list(kept([work[key]] if isinstance(work[key], dict) else work[key]))
             for key in ("stages", "pool", "ram_fixed", "cart_fixed", "small_read") if work.get(key)}
    return {**{key: value for key, value in work.items() if key != "options"}, **lists}


def settings(work, positions=None):
    """All choices about programs, processors, launch sizes and loaded code: {name: options}.

    positions: most positions in a pass; launch sizes that can never help with so many are left out.
    """
    found = {name: tuple(names) for name, names in work.get("options", {}).items()}
    if set(found) & set(kinds(work)):
        raise ValueError("an option and a kind of work share a name")
    found.update({kind: names for kind, names in kinds(work).items()})
    found.update({f"{name}: positions a launch": tuple(range(largest(job), 0, -1)) if positions is None else useful_sizes(job, positions)
                  for name, job in work.get("jobs", {}).items()})
    if any("choice" in block for stage in work["stages"] for block in stage["blocks"]):
        found[ORDER] = ORDERS
    if any("load_us" in job for job in work.get("jobs", {}).values()):
        found["code kept loaded"] = tuple(kept_choices(work))
    if work.get("prepare_ahead"):
        found[AHEAD] = ("none", *work["prepare_ahead"])
    sizes = Counter(row["group"] for row in work.get("pool", ()) if "group" in row and "home" not in row)
    if sizes and "cart_head" not in work:
        # The card starts on the rest of a group while its first blocks come from the cartridge.
        found[HEAD] = tuple(range(max(sizes.values())+1))
    banks = work.get("card_page_banks", ())
    if banks:
        # Pages take the banks in turn. Starting on another bank only matters next to data kept for good.
        found[BANKS] = (None, *((banks[0], *rest) for rest in itertools.permutations(banks[1:])))
    return found


def page_banks(work, mask):
    """Cartridge memory banks this model's data and card pages may use."""
    stride = mask & -mask
    windows = work.get("cart_windows", CART_WINDOWS)
    return sorted({(at & mask) // stride for lo, hi in windows for at in range(lo // stride * stride, hi, stride)})


# Work that shares RDRAM takes longer. Only window.py and places.py charge it, for the time the two really overlap:
# cpu_beside      its CPU work, with a cartridge transfer running all through it
# cpu_beside_rsp  its CPU work, with the RSP moving data all through it
# cpu_beside_both its CPU work, with both all through it (not the sum of the two; without this cost it is)
# cpu_refills     data-cache lines its CPU work reads from RDRAM, and cpu_writebacks those it writes back: for the event simulator
# alone_beside    its work with the RSP idle (alone_cpu_us), with a cartridge transfer running all through it
# rsp_moves       how much of its RSP time the RSP spends moving data
BESIDES = ("parallel_cpu_us", "alone_cpu_us", *CPU_MORE, "alone_beside", "rsp_moves")
STEP_COSTS = ("pre_cpu", "pre_rsp", "parallel_cpu_us", *CPU_MORE, "rsp_moves")
BLOCK_COSTS = ("cpu", "rsp", *BESIDES)


def refuse_lost_costs(work):
    """A step and a block name their costs differently. A cost under a name nobody reads would count as nothing: refuse it."""
    for stage in work["stages"]:
        for item, known in ((stage, STEP_COSTS), *((block, BLOCK_COSTS) for block in stage["blocks"])):
            lost = {key for key in item if key in {*COSTS, "cpu_us", "rsp_us"}} - set(known)
            for option in item.get("either", {}).values():
                lost |= set(option) - set(known) - {"job", "launches", "handover"}
            if lost:
                raise ValueError(f"{item.get('name') or item.get('op')}: no such cost here: {', '.join(sorted(lost))}; known: {', '.join(sorted(known))}")


def assign(work, where):
    """Give each item with a choice the costs of the processor picked for its kind."""
    refuse_lost_costs(work)
    options = kinds(work)
    if set(where) - set(options) or any(where[kind] not in options[kind] for kind in where):
        raise ValueError(f"no such processor choice: {where}")

    def settle(item):
        block = "bytes" in item
        runs = [(item["job"], item.get("launches", 1))] if "job" in item else []
        if "either" in item:
            kind = item["kind"]
            option = dict(item["either"][where.get(kind, options[kind][0])])
            if "job" in option:
                runs.append((option.pop("job"), option.pop("launches", 1)))
            item = {key: value for key, value in item.items() if key not in ("either", "kind")}
            # The choice comes on top of work the item has anyway.
            for key, value in option.items():
                item[key] = together(item[key], value) if key in item and key in COSTS else value
        if runs:
            kernel = work["jobs"][runs[0][0]].get("kernel")
            named = dict(kernel=kernel) if kernel else {}
            free = dict(cpu=0., rsp=0.) if block else dict(pre_cpu=0., pre_rsp=0.)
            item = {**named, **free, **item, "runs": runs}
            item.pop("job", None)
            item.pop("launches", None)
        return item
    return dict(work, stages=[settle(dict(stage, blocks=[settle(block) for block in stage["blocks"]]))
                              for stage in work["stages"]]) if options or "jobs" in work else work


def combine(stages, most):
    """Let one cartridge transfer carry up to most neighboring blocks of a stage."""
    if most < 2:
        return stages
    plain = {"name", "bytes", "cpu", "rsp", "joins", "kernel", "parts"}
    parts = lambda block: block.get("parts") or [(block.get("kernel", "-"), block["bytes"])]
    result = []
    for stage in stages:
        blocks, held = [], 0
        for block in stage["blocks"]:
            last = blocks[-1] if blocks else None
            if last is not None and held < most and set(last) <= plain and set(block) <= plain:
                blocks[-1] = dict(last, name=f'{last["name"]} + {block["name"]}',
                                  parts=[*parts(last), *parts(block)],
                                  **{key: last[key] + block[key] for key in ("bytes", "cpu", "rsp")})
                held += 1
            else:
                blocks.append(block)
                held = 1
        result.append(dict(stage, blocks=blocks))
    return result


def combine_pool(work, most):
    """combine() for blocks from a pool: neighbors of one item become one pool entry."""
    rows = {row["name"]: row for row in work["pool"]}
    whole, merged, stages = {}, {}, []
    gates = ("known_after", "early_after", "known_at", "prefetch_after", "home", "pi_class", "choice")
    for stage in work["stages"]:
        blocks = []
        for block in stage["blocks"]:
            last = blocks[-1] if blocks else None
            row = rows[block["pool"]]
            if (last and len(last["members"]) < most and all(last.get(key) == block.get(key) for key in gates)
                    and all((key in last) == (key in block) for key in BESIDES)
                    and not {"handover", "either", "sd_sector"} & (set(last) | set(block))
                    and all(rows[last["members"][0]].get(key) == row.get(key) for key in ("uses", "home"))
                    and type(last["cpu"]) is type(block["cpu"]) is not dict
                    and type(last["rsp"]) is type(block["rsp"]) is not dict):
                last["members"].append(block["pool"])
                last["parts"].append((block.get("kernel", "-"), block["bytes"]))
                for key in ("bytes", "cpu", "rsp", *(key for key in BESIDES if key in block)):
                    last[key] += block[key]
                if "runs" in block:
                    last["runs"] = [*last.get("runs", ()), *block["runs"]]
            else:
                blocks.append(dict(block, members=[block["pool"]], parts=[(block.get("kernel", "-"), block["bytes"])]))
        for block in blocks:
            members = tuple(block.pop("members"))
            name = " + ".join((members[0], members[-1])) if len(members) > 1 else members[0]
            for member in members:
                if whole.setdefault(member, members) != members:
                    raise ValueError(f"{member}: read with different neighbors in different stages")
            merged[name] = dict(rows[members[0]], name=name, bytes=sum(rows[m]["bytes"] for m in members))
            block.update(pool=name, name=name)
        stages.append(dict(stage, blocks=blocks))
    pool, seen = [], set()
    for row in work["pool"]:
        members = whole.get(row["name"], (row["name"],))
        if members not in seen:
            seen.add(members)
            name = " + ".join((members[0], members[-1])) if len(members) > 1 else members[0]
            pool.append(merged.get(name, row))
    return dict(work, stages=stages, pool=pool)


def reply_work(work, prompt, reply, *, picks=None, batch=None, carry=1, where=(), least=False):
    """Whole reply as one replay. The first token is the prompt, in passes of at most batch."""
    if min(prompt, reply) < 1:
        raise ValueError("prompt and reply need at least one token")
    where = dict(where)
    options = settings(work)
    if set(where) - set(options) or any(where[name] not in options[name] and not (
            name == BANKS and where[name] and set(where[name]) <= set(work["card_page_banks"])) for name in where):
        raise ValueError(f"no such choice: {where}")
    work = under(work, where)
    ahead = work.get("prepare_ahead", {}).get(where.get(AHEAD), {})
    launches = Launches(work, {name: where[f"{name}: positions a launch"] for name in work.get("jobs", {})
                               if f"{name}: positions a launch" in where},
                        where.get("code kept loaded", ()), least, ahead)
    work = assign(work, {kind: where[kind] for kind in kinds(work) if kind in where})
    pooled = "pool" in work and "small_read" not in work
    if pooled and carry > 1:
        work = combine_pool(work, carry)
    batch = batch or prompt
    positions = prompt + reply - 1
    if "routes" in work or "decode_program" in work:
        raise ValueError("this entry needs choices on the blocks, not one token's recorded routes")
    chosen = [block for stage in work["stages"] for block in stage["blocks"] if "choice" in block]
    if chosen and (picks is None or len(picks) < positions):
        raise ValueError(f"blocks depend on a choice: give picks for {positions} positions")
    picks = picks or [{}] * positions
    if isinstance(batch, tuple):                     # These parts of the prompt, in order.
        if min(batch) < 1 or sum(batch) != prompt:
            raise ValueError("the parts of the prompt must add up to it")
        spans = [(sum(batch[:k]), count) for k, count in enumerate(batch)]
    else:
        spans = [(at, min(batch, prompt-at)) for at in range(0, prompt, batch)]
    spans += [(at, 1) for at in range(prompt, positions)]
    stages = []
    for index, (start, count) in enumerate(spans):
        rows = pass_stages(work, start, count, picks[start:start+count], f"pass.{index}.", launches, where.get(ORDER, "listed"))
        if start + count < prompt:
            # Only the last prompt position produces a token.
            rows = [row for row, source in zip(rows, expand(work)["stages"])
                    if source.get("positions") != "last"]
        stages += rows if pooled else combine(rows, carry)
    result = {key: value for key, value in work.items() if key not in (*ONCE, "choices", "jobs", "imem_bytes", "prepare_ahead")}
    result["ram_fixed"] = [dict(name=row["name"], bytes=row["bytes"]
                                + row.get("bytes_per_position", 0) * positions
                                + row.get("bytes_per_batch_position", 0) * max(count for _, count in spans))
                           for row in work["ram_fixed"]]
    if ahead.get("ram_bytes"):
        result["ram_fixed"].append(dict(name=AHEAD, bytes=ahead["ram_bytes"]))
    result.setdefault("cart_fixed", [])
    if HEAD in where:
        result["cart_head"] = where[HEAD]
    if where.get(BANKS):
        result["page_banks"] = where[BANKS]
    if chosen and "pool" not in result:
        raise ValueError("chosen blocks need a pool that lists every block with its use rate")
    result.update(stages=stages, score_once=True, replay_epoch=0, card_layout="proposed", launches=launches.report())
    return result, sum(start < prompt for start, _ in spans)


def bound(planner, work, machine, prompt, reply, *, picks=None, cold=False):
    """A time no plan of this model can beat, whatever its settings, in milliseconds.

    Tokens follow one another, since each needs the one before it. Processor work
    is the least over every choice of processor, with CPU and RSP side by side.
    Each pass must move what it reads beyond all memory that could hold it, at
    the full rate, while it runs: memory was at most full of its blocks when the
    token before it ended. So each pass takes at least its largest limit, and the
    passes add up. Every block that moves costs its own transfer with its start; memory is taken to hold
    those that save most bus time for their bytes. A first word from an empty start reads every block it uses from the
    card, and each run of neighbours on the card (in the order of the description's pool) costs a start, or the gap
    before it is read too. Ordering inside a token and contention are left out, so the true limit is higher.

    The bus and card sums also hold when a word's weights are read ahead during the word before: no launch of a word
    starts before the last word ends, so all that memory did not hold at that moment still has to move after it.

    cold: memory starts with only what the description itself puts there, and keeps what it reads.
    """
    options = kinds(work)
    if work.get("options"):          # The least over every program; each has its own fixed memory and its own passes.
        programs = [bound(planner, under(work, dict(zip(work["options"], names))), machine, prompt, reply, picks=picks, cold=cold)
                    for names in itertools.product(*work["options"].values())]
        return min(programs, key=lambda row: row["ms"])
    best = None
    for names in itertools.product(*options.values()):
        whole, first = reply_work(work, prompt, reply, picks=picks, where=tuple(zip(options, names)), least=True)
        planner.configure(whole, machine)
        passes = []
        for stage in planner.S:
            if stage.get("token_start") or not passes:
                passes.append(dict(cpu=0., rsp=0., bytes={}, card=0, us={}, card_us=0., reads=set()))
            row = passes[-1]
            row["cpu"] += stage["pre_cpu"] + stage.get("parallel_cpu_us", 0.)
            row["rsp"] += stage["pre_rsp"]
            for block in stage["blocks"]:
                row["cpu"] += block["cpu"] + block.get("parallel_cpu_us", 0.) + block.get("alone_cpu_us", 0.)
                row["rsp"] += block["rsp"]
                home = planner.POOL.get(block.get("pool"), block).get("home")
                bus = planner.PRICE.transfer(block)
                us = bus.occupancy(block["bytes"]) + bus.handover_us
                if home == "card":
                    row["card"] += block["bytes"]
                    row["card_us"] += us
                elif home != "ram":
                    row["bytes"][block["name"]] = block["bytes"]
                    row["us"][block["name"]] = us
                if home != "ram" and block.get("pool") in planner.POOL:
                    row["reads"].add(block["pool"])
            if "program" in stage:
                raise ValueError(f'{stage["op"]}: no bound yet for an ordered program')
        compute = sum(max(row["cpu"], row["rsp"]) for row in passes) / 1000
        if best is None or compute < best[0]:
            best = compute, passes, first
    compute, passes, first = best
    positions = prompt + reply - 1
    used = sum(row["bytes"] + row.get("bytes_per_position", 0) * positions
               + row.get("bytes_per_batch_position", 0) for row in work["ram_fixed"])
    # Weights the description itself keeps in RDRAM move in no word, and their room can hold nothing else.
    used += sum(row["bytes"] for row in planner.POOL.values() if row.get("home") == "ram")
    ram = max(0, planner.RAM[1] - planner.RAM[0] - used)
    cart = sum(hi - lo for lo, hi in planner.CART) - sum(row["bytes"] for row in work.get("cart_fixed", ()))
    moved = [sum(row["bytes"].values()) for row in passes]
    sd = max(price.rate_MBps for price in planner.PRICE.sd.values())
    start = min(price.fixed_us for price in planner.PRICE.sd.values())
    rows = list(planner.POOL.values())

    def crossing(row, near):
        """Least bus time of a pass when memory already holds `near` bytes of its blocks."""
        left = row["card_us"]
        for name in sorted(row["us"], key=lambda name: -row["us"][name] / max(1, row["bytes"][name])):
            part = min(1., near / row["bytes"][name]) if row["bytes"][name] else 1.
            near -= part * row["bytes"][name]
            left += row["us"][name] * (1 - part)
        return left

    def runs(row):
        """Least card time beyond the bytes of a pass that reads all its blocks: starts, or gaps read through."""
        extra, gap = 0., None                       # gap: bytes since the last block read; None before the first
        for block in rows:
            if block["name"] in row["reads"]:
                extra += start if gap is None else min(start, gap / sd)
                gap = 0
            elif gap is not None:
                gap += block["bytes"]
        return extra

    def floors(moved, passes, empty=False):
        hold = [(0, 0) if empty and not k else (ram, cart) for k in range(len(passes))]
        return {"CPU": sum(row["cpu"] for row in passes) / 1000, "RSP": sum(row["rsp"] for row in passes) / 1000,
                "PI": sum(crossing(row, near) for row, (near, _) in zip(passes, hold)) / 1000,
                "SD": sum((max(0, size - near - far) + row["card"]) / sd + (0 if near or far else runs(row))
                          for size, row, (near, far) in zip(moved, passes, hold)) / 1000}
    alone = floors(moved, passes, cold)
    limits = {"processors": compute, "PI": alone["PI"], "SD": alone["SD"]}
    # The processor mix above is the one with least compute; only without a choice may passes mix limits.
    mixed = sum(max(floors([size], [row], cold and not k).values()) for k, (size, row) in enumerate(zip(moved, passes)))
    if all(len(names) < 2 for names in options.values()):
        limits["each word by its largest limit"] = mixed
    name = max(limits, key=limits.get)
    return dict(ms=limits[name], limit=name, limits_ms=limits,
                # Each resource by itself, for the processors picked in this bound.
                floors_ms=dict(first=floors(moved[:first], passes[:first], cold), reply=alone))


def evaluate(planner, work, machine, prompt, reply, choice, *, picks=None, batch=None, carry=1, where=()):
    """Times of one checked plan in milliseconds, or PlacementError."""
    whole, passes = reply_work(work, prompt, reply, picks=picks, batch=batch, carry=carry, where=where)
    planner.configure(whole, machine)
    result = planner.run(tuple(choice), emit=True)
    if len(result) != 9:
        raise PlacementError(result[1])
    _, stats, homes, transfers, reads, details, _, far, _ = result
    marks = details["token_marks_ms"]
    first, total = marks[passes-1], marks[-1]
    pieces = details["token_pieces"]
    lanes = {name: [row[name.lower()]["busy"]["total_ms"] for row in pieces] for name in ("CPU", "RSP")}
    # A transfer also holds the bus until the next one can start.
    for name, rows, extra in (("PI", transfers, True), ("SD", reads, False)):
        busy = [0.] * len(marks)
        for row in rows:
            after = planner.PRICE.transfer(planner.B[row["i"]]).handover_us if extra else 0.
            lo, hi, left = row["start"]/1000, (row["end"]+after)/1000, 0.
            for index, right in enumerate(marks):
                busy[index] += max(0., min(hi, right) - max(lo, left))
                left = right
        lanes[name] = busy
    resources = {}
    for name in RESOURCES:
        split = sum(lanes[name][:passes]), sum(lanes[name][passes:])
        resources[name] = dict(busy_ms=sum(split), idle_ms=total-sum(split),
                               first=dict(busy_ms=split[0], idle_ms=first-split[0]),
                               later=dict(busy_ms=split[1], idle_ms=total-first-split[1]))
    resources["PI"]["idle_by_cause_ms"] = details["pi_idle_ms"]
    resources["SD"]["idle_by_cause_ms"] = {key: row["total_ms"] for key, row in
                                           details["card_idle"]["causes"].items()}
    for name in ("CPU", "RSP"):
        resources[name]["idle_by_cause_ms"] = {
            cause: sum(row[name][cause] for row in details["processor_idle_ms"])
            for cause in details["processor_idle_ms"][0][name]}
    return dict(model=work["model"], prompt=prompt, reply=reply, prompt_passes=passes,
                first_ms=first, later_ms=[b-a for a, b in zip(marks[passes-1:], marks[passes:])],
                reply_ms=total, resources=resources,
                bytes=dict(cartridge_to_ram=sum(row["bytes"] for row in transfers),
                           card=sum(row["bytes"] for row in reads)),
                transfers=len(transfers), card_reads=len(reads),
                kept_bytes=sum(z for space, _, z, name in homes if space == "ram" and name[0] != "fix"),
                prices=dict(name=planner.PRICE.profile, source=planner.PRICE.source),
                choice=dict(zip(("landings", "blocks_a_read", "pages", "ram_rule", "cpu_beside_rsp"), choice),
                            batch=batch or prompt, blocks_a_transfer=carry,
                            processors={name: dict(where).get(name, () if name == "code kept loaded" else names[0])
                                        for name, names in settings(work).items()}),
                launches=whole["launches"], cpu_refills=details["cpu_refills"])


def traffic(planner, work, machine, prompt, reply, choice, *, picks=None, batch=None, carry=1, where=()):
    """The plan as lines a small guest can play, with waits in place of times.

    card N sector|- bytes cart_to free_after_move known_after_work
    move N cart_from ram_to bytes after_card free_after_work known_after_work
    step N cpu_us rsp_us stage            work with no data of its own
    work N ram_at bytes cpu_us rsp_us after_move kernel:bytes[,kernel:bytes...]
    token N                               everything above belongs to token N

    A plain cpu_us runs beside the same line's RSP time. a+b is a beside it and b
    after it. A buffer is free when the RSP part of its last work has ended.
    Each kind is numbered from 0 and runs in order. A wait names the last line of
    that kind that must be finished, or - for none. Steps and works share one
    number line. Sector - is a lookup whose place the description does not give;
    other sectors follow the order of first use from sector 0 of the data area.
    """
    whole, passes = reply_work(work, prompt, reply, picks=picks, batch=batch, carry=carry, where=where)
    planner.configure(whole, machine)
    result = planner.run(tuple(choice), emit=True)
    if len(result) != 9:
        raise PlacementError(result[1])
    _, _, _, transfers, reads, details, _, _, _ = result
    up = lambda size: -(-size // 512) * 512
    hexa = lambda address: f"{address:#010x}"
    show = lambda index: "-" if index is None else str(index)
    first = {}
    for index, block in enumerate(planner.B):
        first.setdefault(block["name"], index)

    def last_overlap(rows, address, size):
        """Newest earlier row whose bytes this one would overwrite or read."""
        return next((k for k in range(len(rows)-1, -1, -1)
                     if rows[k][0] < address + size and address < rows[k][0] + rows[k][1]), None)

    works, of_block, stage_last, token = [], {}, {}, -1
    for index, stage in enumerate(planner.S):
        if stage.get("program"):
            raise ValueError(f'{stage["op"]}: an ordered program is not in the playable list yet')
        token += bool(stage.get("token_start")) or not index
        if stage["pre_cpu"] or stage["pre_rsp"] or not stage["blocks"]:
            works.append((token, None, stage))
        for block in range(sum(len(s["blocks"]) for s in planner.S[:index]),
                           sum(len(s["blocks"]) for s in planner.S[:index+1])):
            of_block[block] = len(works)
            works.append((token, block, stage))
        stage_last[stage["op"]] = len(works) - 1
    token_last = {at: k for k, (at, _, _) in enumerate(works)}

    def known(block):
        row, (at, _, stage) = planner.B[block], works[of_block[block]]
        gate = row.get("known_after") or ("known_at" not in row and stage.get("known_after"))
        if gate:
            return stage_last[gate]
        return token_last.get(at-1) if "known_at" in row else None

    cards, moves, move_of, lines = [], [], {}, {}
    sectors = planner.card_order(sorted({use[1] for row in reads for use in row["names"]}))
    for row in reads:
        blocks = [use[1] for use in row["names"]]
        head = planner.B[blocks[0]]
        sector = head.get("sd_sector", sectors.get(head.get("pool", head["name"])))
        cards.append(dict(address=row["to"], size=sum(map(up, row["sizes"])), sector=sector, blocks=blocks))
    card_of = {block: k for k, row in enumerate(cards) for block in row["blocks"]}
    for row in transfers:
        move_of[row["i"]] = len(moves)
        moves.append(row)
    landed, filled = [], []
    for k, row in enumerate(moves):
        size = -(-row["bytes"] // 16) * 16
        older = last_overlap(landed, row["to"], size)
        landed.append((row["to"], size))
        free = None if older is None else of_block[moves[older]["i"]]
        lines["move", k] = (works[of_block[row["i"]]][0], f'move {k} {hexa(row["source"])} {hexa(row["to"])} '
                            f'{row["bytes"]} {show(card_of.get(row["i"]))} {show(free)} {show(known(row["i"]))}')
    for k, row in enumerate(cards):
        older = last_overlap(filled, row["address"], row["size"])
        filled.append((row["address"], row["size"]))
        free = None if older is None else max(move_of[block] for block in cards[older]["blocks"])
        gate = max((g for g in map(known, row["blocks"]) if g is not None), default=None)
        lines["card", k] = (works[of_block[row["blocks"][0]]][0], f'card {k} {show(row["sector"])} {row["size"]} '
                            f'{hexa(row["address"])} {show(free)} {show(gate)}')
    homes_at = result[5]
    for k, (at, block, stage) in enumerate(works):
        if block is None:
            lines["work", k] = at, f'step {k} {stage["pre_cpu"]:.3f} {stage["pre_rsp"]:.3f} {stage["op"]}'
            continue
        row = planner.B[block]
        if "alone_cpu_us" in row:
            raise ValueError("the list for a guest has no line for alone_cpu_us yet")
        move = move_of.get(block)
        address = moves[move]["to"] if move is not None else homes_at["b", first[row["name"]]]
        clock = f'{row["cpu"]:.3f}'
        if "parallel_cpu_us" in row or not choice[4]:
            clock = f'{row.get("parallel_cpu_us", 0.):.3f}+{clock}'
        kernels = ",".join(f"{kernel}:{size}" for kernel, size in
                           row.get("parts") or [(row.get("kernel", "-"), row["bytes"])])
        lines["work", k] = at, (f'work {k} {hexa(address)} {row["bytes"]} {clock} {row["rsp"]:.3f} '
                                f'{show(move)} {kernels}')
    text = [f'# {work["model"]}: prompt {prompt}, reply {reply}, first token is token {passes-1}']
    for at in range(token + 1):
        text.append(f"token {at}")
        text += [line for (kind, _), (owner, line) in sorted(
            lines.items(), key=lambda item: (("card", "move", "work").index(item[0][0]), item[0][1])) if owner == at]
    return text


def offered(planner, work, prompt, carries=(1, 2, 3, 4)):
    """Every setting a plan can take, in the order of a point, and the names of those after the seventh."""
    places = settings(work, prompt)
    return [(2, 4, 8, 12, 16, 20, 24, 32), (1, 2, 3, 4), (1, 2, 4, 6, 8), planner.RAM_RULES, (0, 1),
            list(dict.fromkeys(max(1, -(-prompt//k)) for k in (1, 2, 3, 4, 8))), carries,
            *(tuple(names) for names in places.values())], places


def at(planner, work, machine, prompt, reply, picks, places, point):
    return evaluate(planner, work, machine, prompt, reply, point[:5], picks=picks, batch=point[5], carry=point[6],
                    where=tuple(zip(places, point[7:])))


def order(plan):
    """Of two plans that take as long, the one that leaves more CPU time free."""
    return ((round(plan["reply_ms"], 6), round(plan["resources"]["CPU"]["busy_ms"], 6)) if plan else (float("inf"), 0.))


def _ready(*given):
    global GIVEN
    import plan
    GIVEN = plan, *given


def _try(point):
    try:
        return point, order(at(*GIVEN, point)), None
    except PlacementError as problem:
        return point, None, str(problem)


def every(planner, work, machine, prompt, reply, *, picks=None, processes=None, state=None, say=None, together=200000):
    """Time every combination of the settings. The best is proven best of these, not of every possible plan.

    Above `together` combinations it takes memory settings and programs in turn, each group in full, and says so.

    state: a file that gains one line for each plan, so that a stopped run goes on where it was.
    """
    options, places = offered(planner, work, prompt)
    total = math.prod(map(len, options))
    key = zlib.crc32(json.dumps([work, machine, prompt, reply, picks, options], sort_keys=True, default=str).encode())
    done = {}
    if state is not None and not (state.exists() and state.stat().st_size):
        state.write_text(f"{key}\n")
    if state is not None:
        first, *rows = state.read_text().splitlines()
        if first != str(key):
            raise ValueError(f"{state} belongs to another problem")
        for row in rows:
            try:
                point, result = json.loads(row)
            except ValueError:                 # The line being written when the run stopped.
                continue
            done[tuple(tuple(x) if isinstance(x, list) else x for x in point)] = result and tuple(result)
    log = state.open("a") if state is not None else None

    def run(pool, points, name):
        left, began = [point for point in points if point not in done], time.time()
        random.Random(1).shuffle(left)         # So that the time left can be judged from the time taken.
        for count, (point, result, _) in enumerate(pool.imap_unordered(_try, left, 8), 1):
            done[point] = result
            if log:
                log.write(json.dumps([point, result]) + "\n")
            if count % 2000 == 0 or count == len(left):
                if log:
                    log.flush()
                if say:
                    say(f"{name}: {count} of {len(left)} plans, {time.time()-began:.0f} s, best "
                        f"{min((row for row in done.values() if row), default=('none',))[0]}")

    with multiprocessing.Pool(processes, _ready, (work, machine, prompt, reply, picks, places)) as pool:
        if total <= together:
            run(pool, itertools.product(*options), "every setting")
            standing = "best of all {done} settings, {fits} of them fit"
        else:
            # Too many together: all memory settings for the best programs, all programs for the best memory settings, until neither helps.
            memory = {*range(7), *(7+k for k, name in enumerate(places) if name in (HEAD, BANKS))}
            found = search(planner, work, machine, prompt, reply, picks=picks)["choice"]
            best = tuple(found[name] for name in ("landings", "blocks_a_read", "pages", "ram_rule", "cpu_beside_rsp", "batch",
                                                  "blocks_a_transfer")) + tuple(found["processors"].get(name, names[0]) for name, names in places.items())
            settled = 0
            for turn in itertools.count():
                free = memory if turn % 2 else set(range(len(options))) - memory
                run(pool, itertools.product(*(names if k in free else (best[k],) for k, names in enumerate(options))),
                    "memory settings" if turn % 2 else "programs")
                fits = {point: result for point, result in done.items() if result}
                better = min(fits, key=lambda point: (fits[point], str(point)), default=best)
                settled = settled + 1 if better == best else 1
                best = better
                if settled == 2:
                    break
            standing = f"no other memory setting helps with its programs, nor other programs with its memory settings; {{done}} of {total} combinations timed, {{fits}} fit"
    if log:
        log.close()
    fits = {point: result for point, result in done.items() if result}
    if not fits:
        raise PlacementError("no plan fits")
    best = min(fits, key=lambda point: (fits[point], str(point)))
    return finish(planner, work, machine, prompt, reply, picks, places, best, at(planner, work, machine, prompt, reply, picks, places, best),
                  len(done), len(done) - len(fits), standing.format(done=len(done), fits=len(fits)))


def search(planner, work, machine, prompt, reply, *, picks=None, carries=(1, 2, 3, 4)):
    """Change one setting at a time until none shortens the reply. Not a proof."""
    options, places = offered(planner, work, prompt, carries)
    seen, refused = {}, {}

    def score(point):
        if point not in seen:
            try:
                seen[point] = at(planner, work, machine, prompt, reply, picks, places, point)
            except PlacementError as problem:
                seen[point] = None
                refused[point] = str(problem)
        return order(seen[point])

    starts = [(8, 1, 2, "first", overlap, batch, 1, *(names[0] for names in places.values()))
              for overlap in (1, 0) for batch in options[5]]
    best = min(starts, key=score)
    while True:
        before = score(best)
        for place, values in enumerate(options):
            best = min([best, *(best[:place] + (value,) + best[place+1:] for value in values)], key=score)
        if not score(best) < before:
            break
    if seen[best] is None:
        raise PlacementError(f"no plan fits: {next(iter(refused.values()))}")
    return finish(planner, work, machine, prompt, reply, picks, places, best, seen[best], len(seen), len(refused), "best found, not proven")


def finish(planner, work, machine, prompt, reply, picks, places, best, plan, tried, refused, standing):
    limit = bound(planner, work, machine, prompt, reply, picks=picks)
    return dict(plan, coverage=coverage(work, places, planner.PRICE, plan["cpu_refills"]), bound=limit, gap_ms=plan["reply_ms"]-limit["ms"], plans_tried=tried, standing=standing, plans_refused=refused)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("machine", type=Path)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--reply", type=int, required=True)
    parser.add_argument("--picks", type=Path)
    parser.add_argument("--uniform-picks", type=int, metavar="SEED")
    parser.add_argument("--build", help="price profile in the machine file")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--every", type=Path, metavar="STATE", help="time every combination of settings on all cores; goes on from this file")
    parser.add_argument("--traffic", type=Path, help="write the chosen plan as a list a guest can play")
    args = parser.parse_args()
    import plan as planner
    work = json.loads(args.work.read_text())
    machine = json.loads(args.machine.read_text())
    if args.build:
        profile = machine["build_prices"][args.build]
        work.update(build=args.build, sd_clock_mhz=profile.get("sd_clock_mhz"))
        if "sd_bank" in profile:
            work.setdefault("card_page_banks", page_banks(work, machine["sd_bank_overlap"][profile["sd_bank"]]["bank_mask"]))
    picks, standing = None, "none needed"
    if args.picks:
        picks, standing = json.loads(args.picks.read_text()), f"recorded: {args.picks.name}"
    elif args.uniform_picks is not None:
        picks = uniform_picks(work, args.prompt + args.reply - 1, args.uniform_picks)
        standing = f"invented: uniform, seed {args.uniform_picks}"
    if args.every:
        result = every(planner, work, machine, args.prompt, args.reply, picks=picks, state=args.every, say=lambda text: print(text, flush=True))
    else:
        result = search(planner, work, machine, args.prompt, args.reply, picks=picks)
    result["picks"] = standing
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")
    if args.traffic:
        pick = result["choice"]
        text = traffic(
            planner, work, machine, args.prompt, args.reply,
            [pick[key] for key in ("landings", "blocks_a_read", "pages", "ram_rule", "cpu_beside_rsp")],
            picks=picks, batch=pick["batch"], carry=pick["blocks_a_transfer"],
            where=tuple(pick["processors"].items()))
        args.traffic.write_text("\n".join(text) + "\n")
        if problems := check(text):
            raise SystemExit(f"{args.traffic} is not safe to play:\n" + "\n".join(problems[:20]))
    later = result["later_ms"]
    print(f'{result["model"]}: first {result["first_ms"]:.1f} ms, later '
          f'{sum(later)/len(later) if later else 0:.1f} ms each, reply {result["reply_ms"]:.1f} ms')
    for name, row in result["resources"].items():
        print(f'  {name:3} busy {row["busy_ms"]:9.1f}  idle {row["idle_ms"]:9.1f}  '
              f'(first {row["first"]["idle_ms"]:.1f}, later {row["later"]["idle_ms"]:.1f})')
        print("       " + "; ".join(f"{cause} {ms:.1f}" for cause, ms in row["idle_by_cause_ms"].items() if ms >= .05))
    for name, row in result["launches"].items():
        print(f'  {name}: launches by positions {row["launches"]}')
        print("       " + "; ".join(f'{part["processor"]} {part["part"]} {part["ms"]:.1f} ({part["source"]})'
                                    for part in row["ms"] if part["ms"] >= .05))
    print(f'  bound {result["bound"]["ms"]:.1f} ms ({result["bound"]["limit"]}), gap {result["gap_ms"]:.1f}')
    for name, row in result["bound"]["floors_ms"].items():
        print(f'  {name} needs at least: ' + ", ".join(f"{lane} {ms:.1f}" for lane, ms in row.items()) + " ms")
    print(f'  {result["choice"]}\n  prices: {result["prices"]["name"]}; choices: {result["picks"]}; '
          f'{result["plans_tried"]} plans tried, {result["standing"]}')
    for line in lines(result["coverage"]):
        print("  " + line)


if __name__ == "__main__":
    main()
