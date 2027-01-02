"""A stretch of one pass with the order of every card read, transfer, launch and piece of CPU work free.

    window.py WORK.json MACHINE.json --build PROFILE --prompt N --reply N --picks FILE --word K --stages LO HI
              [--read-blocks 4] [--pages 8] [--landings 24] [--where JSON] [--seconds S] [--output OUT.json]

WORK.json is what whole_reply.py takes. Two plans are timed under the same rules:
  listed   every lane takes its work in the order of the description, as plan.py does, each piece as soon as it can
  free     CP-SAT picks the order on all four lanes and every start, with a lower bound
Rules. A block's address is known when its stage says so. Asking for a read or a transfer takes CPU time first. A
read holds a card page until its last block has moved; a transfer holds landing space until the RSP has used it.
CPU work on a block's results starts when its launch has ended. "alone" work needs CPU and RSP together, and holds
back the later blocks of its item until the earlier ones are done. A stage's own work needs the whole stage before it.
A block comes from the home the description gives it, else from the card.
Not in it: bus beside card slowdown, cache refills, RDRAM rows, other sizes of reads (--read-blocks is fixed), the
choice of homes, and what the stretch before left behind.
"""
import argparse
import bisect
import heapq
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from launches import price as cost_of
from whole_reply import CPU_MORE

sys.path.append(str(Path(__file__).resolve().parents[2] / "kernels"))     # instruction_memory

LANES = "SD", "PI", "RSP", "CPU"


STARTS = "how transfers start, picked items", "how transfers start, other steps"


def ways(machine, build):
    """{name: costs} of the ways a program may start its bus transfers, from a build's prices; {} if it lists none.

    "starts": {name: {"ask_us": CPU time before each transfer, "list_us": CPU time once for the transfers of one read,
    "irq_us": CPU time an interrupt takes at each transfer's end, "gap_us": time the bus then waits for the next start, in place of the price's handover_us,
    "queued", "one_block_ahead": as in the bus price, "source": text}}. "ask_low_us" and "ask_high_us" say how sure ask_us is. An interrupt does not wait for the CPU job it falls in; it
    makes that job longer."""
    found = machine.get("build_prices", {}).get(build, {}).get("starts", {})
    for name, row in found.items():
        if not row.get("source") or set(row) - {"ask_low_us", "ask_high_us", "ask_us", "list_us", "irq_us", "gap_us", "queued", "one_block_ahead", "source"}:
            raise ValueError(f"way to start transfers {name!r}: needs a source and only known costs")
        if any(not 0 <= row.get(key, 0.) < 1e4 for key in ("ask_us", "list_us", "irq_us", "gap_us")) or any(
                type(row.get(key, True)) is not bool for key in ("queued", "one_block_ahead")):
            raise ValueError(f"way to start transfers {name!r}: a cost is out of range")
    return found


def moments(jobs):
    """{read: its pieces that land before it ends}"""
    found = defaultdict(list)
    for name, job in jobs.items():
        if "at" in job:
            found[job["after"][0]].append(name)
    return found


def pool(jobs, landing):
    """RDRAM for these jobs: `landing` bytes, and the homes of weights that arrive during them. A home is free for other
    blocks until its weight comes, so a cold first word has far more landing space than the words after it. One slot is set
    aside when there are small blocks, which share it."""
    shared = max((job.get("space", 0) for job in jobs.values()), default=0) if any(map(small, jobs.values())) else 0
    return landing + sum(job["space"] for job in jobs.values() if "stays" in job and "lent" not in job or "work" in job) - shared


def small(job):
    return job.get("space") == 0 and bool(job.get("bytes")) and "stays" not in job


def slotted(jobs, slot):
    """Each block takes one whole slot, so when enough are free there is always an address that stays free until its last use.
    Blocks up to an eighth of a slot share one. A weight that stays and is smaller than a slot goes straight to its own home,
    which no other block uses; one that stays where it landed (`lent`) keeps the whole slot. `bytes` is the true size."""
    for job in jobs.values():
        if job.get("space"):
            size = job["bytes"] = job["space"]
            job["space"] = 0 if (size < slot - 15 if "stays" in job and "lent" not in job else size <= slot // 8) else slot
    return jobs


def users(job):
    """Jobs after which the page or landing space this job took is free again."""
    return job["until"] if isinstance(job["until"], list) else [job["until"]]


def stretch(planner, work, machine, prompt, reply, word, lo, hi, *, picks=None, where=(), read_blocks=4, read_sectors=None, one_thread=False, scouts=0, space=None, cold=False, share=0):
    """Jobs of stages lo to hi of pass number word (0 is the prompt): {name: dict(lanes, ns, after, until, space)}.

    word None: the whole reply, one pass after another; lo and hi must then cover everything.

    space: (landings, pages, home rule) of whole_reply.py. Weights then live where that plan puts them, checked at real
    addresses. Without it every weight whose home the description leaves open is read from the card.

    cold: nothing but the weights the description itself puts in RDRAM is loaded beforehand. Each other weight comes from the
    card at its first use, goes to its home and stays there, so later uses read the home. Needs the first word and space.

    one_thread: a guest whose CPU does one thing at a time. It starts the next transfer of a matrix right after a launch and
    waits for it before it uses the launch's results; a new matrix begins when the last one is finished. Only blocks that
    were picked are read from the card ahead of that. A matrix is the blocks whose names differ in the last word only.
    one_thread="behind": the same, but within a matrix it launches the next block first and then uses the results of the one
    before, while the RSP works.

    scouts: so many of the first positions of a prompt run ahead. A position needs only itself and earlier ones, so once the
    items the first few use are done, those go on to the next choice and name items to read while the other items still run.
    Each item still runs once for all its positions, so results do not change. Steps between choices run in two parts and
    bring their weights from the cartridge twice, except for the first `share` blocks of each such step: those stay landed
    until the later positions have used them too.

    where may name whole_reply.PASS: the prompt then goes through the model in passes of at most so many positions, one after
    another, and only the last one names a word. Jobs of a stage keep its number in every pass: "3p0" is stage 3 of the first.

    where may name whole_reply.FREED "landing space": working areas that grow with the positions of a pass take landing slots
    side by side until the first word is out, and later words land there. And whole_reply.HOLD (which, n): n more weights
    that live in the cartridge stay in the landing slot they get in the second word, for good: the first, the last or
    evenly spread ones. Both need the whole reply.

    cold="ram": the cartridge starts full, and weights kept in RDRAM come from the card at their first use, so that their
    homes can serve transfers until then.

    With a card price that has join_us, each piece of a read is a list entry of its own: it can move on as soon as its entry
    has ended, while the rest of the read still arrives. Each piece but the last then has a job "STAGE.item.block landed": no lane, no time, at a fixed moment after its read starts ("at").
    """
    from whole_reply import FREED, HOLD, PASS, reply_work
    # Loading a program is charged by `loaded`, for the order the RSP really runs in.
    kernels = {job["kernel"]: (job["kernel"], job["code_bytes"], round(cost_of(job["load_us"])[0] * 1000))
               for job in work.get("jobs", {}).values() if "load_us" in job}
    if kernels:
        work = dict(work, jobs={name: {key: value for key, value in job.items() if key != "load_us"} for name, job in work["jobs"].items()})
        where = tuple((name, way) for name, way in dict(where).items() if name != "code kept loaded")
    runs = lambda item: dict(program=kernels[item["kernel"]]) if item.get("kernel") in kernels else {}
    offered, asked = ways(machine, work.get("build")), {name: way for name, way in dict(where).items() if name in STARTS}
    if set(asked.values()) - set(offered):
        raise ValueError(f"no such way to start transfers: {sorted(set(asked.values()) - set(offered))}")
    where = tuple((name, way) for name, way in dict(where).items() if name not in STARTS)
    each = dict(where).get(PASS, prompt)
    freed, hold = dict(where).get(FREED) == "landing space", dict(where).get(HOLD, "none")
    if word is not None and (freed or hold != "none"):
        raise ValueError("memory that changes hands during a reply needs the whole reply")
    where = tuple((name, way) for name, way in where if name not in (PASS, FREED, HOLD))
    if not 0 < each <= prompt:
        raise ValueError(f"no such number of prompt positions a pass: {each}")
    parts = -(-prompt // each) - 1                   # passes before the one that names the first word
    halves = None
    if scouts:
        if parts:
            raise ValueError("positions run ahead only when the whole prompt is one pass")
        if word or one_thread or not 0 < scouts < prompt:
            raise ValueError("only some of the positions of a prompt can run ahead")
        split, _ = reply_work(work, prompt, reply, picks=picks, where=where, batch=(scouts, prompt - scouts))
        planner.configure(split, machine)
        halves = [{stage["op"].split(".", 2)[2]: dict(stage) for stage in planner.S if stage["op"].startswith(f"pass.{k}.")} for k in (0, 1)]
    whole, _ = reply_work(work, prompt, reply, picks=picks, where=where, batch=each)
    areas = 0                                        # landing slots the working areas of the prompt take
    if freed:
        a_position = {row["name"]: row["bytes_per_batch_position"] for row in work["ram_fixed"] if row.get("bytes_per_batch_position")}
        whole["ram_fixed"] = [dict(row, bytes=row["bytes"] - a_position.get(row["name"], 0) * (each - 1)) for row in whole["ram_fixed"]]
    planner.configure(whole, machine)
    if freed:
        areas = -(-sum(a_position.values()) * each // planner.SLOT)
    starts = [k for k, stage in enumerate(planner.S) if stage.get("token_start") or k == 0] + [len(planner.S)]
    naming = starts[parts]                           # where the pass that names the first word begins
    numbers = {stage["op"].split(".", 2)[2]: k for k, stage in enumerate(planner.S[naming:starts[parts + 1]])}
    starts = [0, *starts[parts + 1:]]                # words, the first with all its passes
    if word is None and (lo or hi is not None):
        raise ValueError("the whole reply has no part to cut out")
    stages = planner.S if word is None else planner.S[starts[word]:starts[word + 1]][lo:hi]
    if cold and (not space or word):
        raise ValueError("a cold start begins with the first word and needs homes")
    bank_of, page_bank = None, ()                    # cartridge memory banks of homes and card pages, when they are priced
    lives, arrived = {}, {}                          # arrived: the job after which a weight is in its home
    if space:
        landings, pages, rule = space
        put = planner.place(landings + areas, read_blocks, pages, rule)
        if put is None:
            raise planner.PlacementError("the weights and buffers do not fit")
        where_at = planner.placement(landings + areas, read_blocks, pages, rule, *put)[3]
        ram, far = put[0], set(put[1])
        lives = {block["name"]: "ram" if k in ram else "card" if k in far else "cart" for k, block in enumerate(planner.B)}
        if planner.PRICE.bank:
            mask = planner.PRICE.bank["bank_mask"]
            bank = lambda at: (at & mask) // (mask & -mask)
            bank_of = {planner.B[key[1]]["name"]: bank(at) for key, at in where_at.items() if key[0] == "b"}
            page_bank = tuple(bank(where_at["page", k]) for k in range(pages) if ("page", k) in where_at)
    pool = {row["name"]: row for row in planner.D.get("pool", ())}
    price, place = planner.PRICE, {name: k for k, name in enumerate(pool)}
    sectors = lambda block: -(-block["bytes"] // 512)
    rest = lambda block: lives.get(block["name"]) or block.get("home") or pool.get(block.get("pool"), {}).get("home", "card")
    given = lambda block: (pool.get(block.get("pool"), {}).get("home") or block.get("home")) == "ram"
    fills = lambda block: cold and rest(block) in (("ram",) if cold == "ram" else ("ram", "cart")) and not given(block) and block["name"] not in arrived and not block.get("lookup")
    home = lambda block: "card" if fills(block) else rest(block)
    jobs, ends, rank, turn_of, slot = {}, {}, 0, [None], [None]
    chosen, staying = set(), {}                      # weights that stay from the second word on: their names, then the job that landed each
    if hold != "none" and len(starts) > 2:
        which, many = hold
        names = list(dict.fromkeys(block["name"] for stage in planner.S[starts[1]:starts[2]] for block in stage["blocks"] if rest(block) == "cart"
                                   and "item" not in block and "pieces" not in block and not block.get("lookup") and block["bytes"] > planner.SLOT // 8))
        many = min(many, len(names))
        chosen = set(names[:many] if which == "first" else names[len(names) - many:] if which == "last" else [names[k * len(names) // many] for k in range(many)])

    def add(name, lanes, us, after=(), **more):
        nonlocal rank
        jobs[name] = dict(lanes=lanes, ns=round(us * 1000), after=sorted(set(after)), rank=rank, **more)
        if turn_of[0] is not None:                   # Positions that run ahead come right after the items they needed.
            jobs[name]["turn"] = turn_of[0] + rank / 1e7
        rank += 1
        return name

    extra = lambda row: {name: round(row[key] * 1000) for name, key in (("beside", "cpu_beside"), ("beside_rsp", "cpu_beside_rsp"), ("beside_both", "cpu_beside_both")) if row.get(key)} | {name: round(row[key]) for name, key in (("refills", "cpu_refills"), ("writebacks", "cpu_writebacks")) if row.get(key)}
    moving = lambda row: {"moves": round(row["rsp_moves"] * 1000)} if row.get("rsp_moves") else {}

    def steps():
        """(label, stage, its blocks, what it waits for, what names a block, what else a block's launch waits for)."""
        before = list(areas_of)                      # what the next stage waits for
        for number, stage in enumerate(stages):
            at, index = stage["op"], number + lo + (starts[word] if word else 0)
            op = f"{lo + number - (0 if word else naming)}"
            if index < naming:
                _, k, name = at.split(".", 2)
                op = f"{numbers[name]}p{k}"
            known = ends.get(stage["known_after"], []) if "known_after" in stage else []
            if number and stage.get("token_start"):
                before = before or fronts[0] + fronts[1]
                if index > naming:                    # The words of a prompt are known from the start.
                    last_word[:] = before
            if not halves or not at.startswith("pass.0."):
                yield op, stage, stage["blocks"], before, lambda block: (
                    ends.get(block["known_after"], []) if "known_after" in block else last_word if "known_at" in block else known), None
                before = ends[at]
                continue
            name = at.split(".", 2)[2]
            first, second = (half.get(name) for half in halves)
            if "known_after" not in stage or first is None:
                for k, part in ((0, first), (1, second)):
                    turn_of[0] = None if k else slot[0]
                    if part is not None:             # The later positions also need what the first ones left behind here.
                        yield f"{op}{'ab'[k]}", part, part["blocks"], fronts[k] + (ends.get((0, name), []) if k else []), lambda block: known, None
                        fronts[k] = ends[k, name] = ends[part["op"]]
                continue
            # Picked items: the first positions' items first, each as soon as it is named and all its positions are ready.
            gates = []
            for k, part in ((0, first), (1, second)):
                turn_of[0] = None if k else slot[0]
                work_us = part["pre_cpu"] + part.get("parallel_cpu_us", 0.)
                gates.append([add(f"{op}{'ab'[k]} cpu", ("CPU",), work_us, fronts[k], **extra(part))] if work_us else list(fronts[k]))
            early, late = ({block["name"] for block in part["blocks"]} for part in (first, second))
            told = [ends.get((k, stage["known_after"].split(".", 2)[2]), []) for k in (0, 1)]
            order = sorted(stage["blocks"], key=lambda block: (block["name"] not in early, block["name"] in late) if block["name"] in early else (True, True))
            turn_of[0] = None
            yield (op, dict(stage, pre_cpu=0., pre_rsp=0., parallel_cpu_us=0., rsp_moves=0., **dict.fromkeys(CPU_MORE, 0.)), order, [],
                   lambda block: told[block["name"] not in early], lambda block: gates[block["name"] in late])
            slot[0] = max((jobs[job]["rank"] for job, name in finished.items() if name in early), default=rank) + .5
            fronts[0] = gates[0] + [job for job, block in finished.items() if block in early]
            fronts[1] = gates[1] + list(ends[at])

    fronts, finished, reader, last_word, kept = [[], []], {}, {}, [], {}     # kept: blocks still landed for the later positions
    areas_of = [add(f"0 area {k}", ("PI",), 0, space=planner.SLOT, work=True) for k in range(areas)]
    second = starts[1] - naming if word is None else 0       # number of the first stage of the second word
    for op, stage, listed_blocks, before, told, wait in steps():
        finished.clear()
        first_word = "p" in op or int(op.rstrip("ab")) < second
        gate = before
        own = stage.get("transfers", {})             # a stage whose program asks for transfers in its own way
        picked = any("item" in block for block in listed_blocks)
        begun = offered.get(asked.get(STARTS[0 if picked else 1]))
        if begun:
            own = {"queued": True, "one_block_ahead": False, **{key: begun[key] for key in ("queued", "one_block_ahead") if key in begun}}
        if any(key not in ("queued", "one_block_ahead") or type(value) is not bool for key, value in own.items()):
            raise ValueError(f"{stage['op']}: transfers takes queued and one_block_ahead, true or false")
        if stage["pre_cpu"] + stage.get("parallel_cpu_us", 0.):
            gate = [add(f"{op} cpu", ("CPU",), stage["pre_cpu"] + stage.get("parallel_cpu_us", 0.), gate, **extra(stage))]
        if stage["pre_rsp"]:
            gate = [add(f"{op} rsp", ("RSP",), stage["pre_rsp"], gate, **runs(stage), **moving(stage))]
        matrix = lambda block: block["name"].rsplit(" ", 1)[0]
        turn = lambda prior, block, gate: gate if prior is None else prior[1] if prior[0] == matrix(block) else [prior[2]]
        reads, done, items = [], [], defaultdict(lambda: dict(done=[], wall=[]))
        early = bool(halves) and stage["op"].startswith("pass.0.") and op[-1] == "a"
        if early:
            kept.clear()
            holds = {block["name"] for block in listed_blocks[:share]}
        for block in listed_blocks:
            at = place.get(block.get("pool"))
            last = reads[-1] if reads else None
            if last and at is not None and at == last[-1][0] + 1 and len(last) < read_blocks and block.get("joins", True) and (
                    home(block) == home(last[-1][1]) == "card" and rest(block) == rest(last[-1][1])) and (
                    not read_sectors or sum(sectors(b) for _, b in last) + sectors(block) <= read_sectors) and (
                    not one_thread or matrix(block) == matrix(last[-1][1])):
                last.append((at, block))
            else:
                reads.append([(at, block)])
        opened, last_launch = (None, None), []       # one block ahead: this matrix and its first launch, then the last launch so far
        prior = None                                 # one thread: matrix, set-up and CPU work of the block before
        for r, group in enumerate(reads):
            first = group[0][1]
            address = told(first)
            size = sum(sectors(block) * 512 for _, block in group)
            if one_thread and "known_after" not in {**stage, **first}:
                address = address + turn(prior, first, gate)
            held = address                           # what the group's transfers wait for
            again = home(first) == "card" and bool(halves) and stage["op"].startswith("pass.1.") and op[-1] == "b" and first["name"] in reader
            if again:                                # Its page is still in the cartridge.
                held = [reader[first["name"]]]
            elif home(first) == "card":
                sd = price.read(stage)
                ask = [add(f"{op}.{r} ask card", ("CPU",), sd.cpu_us, address)] if sd.cpu_us else address
                joins = sd.join_us or 0.
                held = [add(f"{op}.{r} card", ("SD",), sd.occupancy(size, False) + joins * (len(group) - 1), ask)]
                if bank_of is not None:              # Its writes wait for bus reads beside them, longer in the same bank.
                    idle, same, other = price.bank["bank_samples"]
                    to = bank_of.get(first["name"]) if rest(first) == "cart" else None
                    jobs[held[0]].update(beside=round(size / 512 * (other - idle) * 1000), same=round(size / 512 * (same - other) * 1000),
                                         data=round(size / sd.rate_MBps * 1000), **(dict(bank=to) if to is not None else dict(banks=page_bank)))
                if sd.join_us is not None:
                    came = 0
                    for b, (_, block) in enumerate(group[:-1]):
                        came += sectors(block) * 512
                        add(f"{op}.{r}.{b} landed", (), 0, held, at=round((sd.occupancy(came, False) + joins * b) * 1000))
            elif first["name"] in arrived and home(first) == "cart":
                held = address + [arrived[first["name"]]]
            moves, filling = [], {block["name"] for _, block in group if fills(block)}
            for b, (_, block) in enumerate(group):
                name, bus = f"{op}.{r}.{b}", price.transfer(block)
                item = items[json.dumps(block.get("item", [op, r]))]
                alone, ready = block.get("alone_cpu_us", 0.), gate + item["wall"] + (wait(block) if wait else [])
                free = []                            # when the one thread may ask for this block
                if one_thread:
                    free = turn(prior, block, gate)
                    follows = one_thread == "behind" and prior and prior[0] == matrix(block)
                    ready = ready + ([prior[3] if follows else prior[2]] if prior else [])
                if alone > 50.:                      # More than a launch: it uses what this item's blocks before it made.
                    ready = item["wall"] = [add(f"{name} alone", ("CPU", "RSP"), alone, ready + item["done"],
                                                 **({"beside": round(block["alone_beside"] * 1000)} if block.get("alone_beside") else {}))]
                    free = ready if one_thread else free
                landed, firsts = [], []
                if home(block) == "ram" and block["name"] in arrived:
                    landed = [arrived[block["name"]]]
                elif block["name"] in staying:
                    landed = [staying[block["name"]]]
                elif op[-1] == "b" and block["name"] in kept:
                    landed = [kept[block["name"]]]
                elif home(block) != "ram":
                    came = [f"{name} landed"] if f"{name} landed" in jobs else held
                    if own.get("one_block_ahead", bus.one_block_ahead):
                        came = came + (opened[1] if opened[0] == matrix(block) else last_launch or before)
                    cost = bus.cpu_us if not begun else begun.get("ask_us", 0.) + (0. if moves else begun.get("list_us", 0.))
                    ask = [add(f"{name} ask bus", ("CPU",) if own.get("queued", bus.queued) else ("CPU", "PI"), cost, came + free)] if cost else came + free
                    if begun and not begun.get("ask_us") and moves:
                        ask = ask + jobs[moves[0]]["after"]      # The list was made before its first transfer.
                    gap = (begun or {}).get("gap_us", bus.handover_us)
                    pieces, hold = block.get("pieces", [block["bytes"]]), block["bytes"]
                    if sum(pieces) != block["bytes"] or any(type(piece) is not int or piece <= 0 for piece in pieces):
                        raise ValueError(f"{block['name']}: pieces are whole bytes that add up to the block")
                    for k, piece in enumerate(pieces[:-1]):     # A block across two card reads: the CPU starts each piece after the one before.
                        part = add(f"{name} piece {k} bus", ("PI",), bus.occupancy(piece) + gap, ask, space=hold, carries=piece)
                        if begun and begun.get("irq_us"):
                            jobs[part]["steals"] = round(begun["irq_us"] * 1000)
                        firsts, hold = firsts + [part], 0
                        ask = [add(f"{name} piece {k + 1} ask bus", ("CPU",) if own.get("queued", bus.queued) else ("CPU", "PI"), cost, [part] + free)] if cost else [part]
                    landed = [add(f"{name} bus", ("PI",), bus.occupancy(pieces[-1]) + gap, ask,
                                  space=hold, carries=pieces[-1])]
                    if begun and begun.get("irq_us"):
                        jobs[landed[0]]["steals"] = round(begun["irq_us"] * 1000)
                    if bank_of is not None:          # The bank it reads: its home's, or that of the page a card read took.
                        jobs[landed[0]].update(dict(source=held[0]) if home(block) == "card" and rest(block) != "cart" and not block["name"] in arrived else
                                               dict(bank=bank_of[block["name"]]) if block["name"] in bank_of else {})
                    if not first_word and block["name"] in chosen:
                        jobs[landed[0]].update(stays=True, lent=True)
                        staying[block["name"]] = landed[0]
                    if block["name"] in filling and rest(block) == "ram":
                        jobs[landed[0]]["stays"] = True
                    moves += landed
                if 0 < alone <= 50.:
                    ready = [add(f"{name} set-up", ("CPU", "RSP"), alone, ready + landed)]
                run = add(f"{name} rsp", ("RSP",), block["rsp"], ready + landed, **runs(block), **moving(block))
                last_launch = ready if 0 < alone <= 50. else [run]
                if opened[0] != matrix(block):
                    opened = matrix(block), last_launch
                for part in firsts:
                    jobs[part]["until"] = run
                if landed and jobs[landed[0]].get("lent") is True:
                    jobs[landed[0]]["lent"] = run    # its first use
                for move in landed:
                    if move in moves and "stays" not in jobs[move]:
                        jobs[move]["until"] = run
                        if early and block["name"] in holds:
                            kept[block["name"]] = move
                    elif move == kept.get(block["name"]):
                        jobs[move]["until"] = [jobs[move]["until"], run]
                after = add(f"{name} cpu", ("CPU",), block["cpu"] + block.get("parallel_cpu_us", 0.), [run], **extra(block))
                if one_thread:
                    if follows:                      # Its results wait until this launch has been set up.
                        jobs[prior[2]]["after"] = sorted({*jobs[prior[2]]["after"], *ready, *landed})
                    elif prior and prior[0] == matrix(block) and landed:
                        jobs[prior[2]]["after"] = sorted({*jobs[prior[2]]["after"], *landed})
                    prior = matrix(block), sorted({*ready, *landed}), after, run
                item["done"].append(after)
                done.append(after)
                finished[after] = block["name"]
                if halves and home(block) == "card" and not wait:
                    reader[block["name"]] = held[0]
            if home(first) == "card" and rest(first) != "cart":
                jobs[held[0]]["until"] = jobs[held[0]].get("until", []) + moves
            for move, (_, block) in zip(moves, group):
                if block["name"] in filling:         # A weight for the cartridge stays where the card read put it.
                    arrived[block["name"]] = held[0] if rest(block) == "cart" else move
        ends[stage["op"]] = done or gate
        if first_word:
            closing = ends[stage["op"]]
    for area in areas_of:                            # The last stage of the first word is the last to use them.
        jobs[area]["until"] = list(closing)
    return slotted(jobs, planner.SLOT)


def listed(jobs, pages, room):
    """Starts when card, bus and RSP keep the listed order; the CPU takes the earliest listed piece that is ready."""
    waiting = {name: len(job["after"]) for name, job in jobs.items()}
    nexts, left, inside = defaultdict(list), defaultdict(int), moments(jobs)
    for name, job in jobs.items():
        for other in () if "at" in job else job["after"]:
            nexts[other].append(name)
    frees = defaultdict(list)
    for name, job in jobs.items():
        if "until" in job:
            kind = "page" if job["lanes"] == ("SD",) else "space"
            for other in users(job):
                frees[other].append(name)
                left[name] += 1
    queue = {lane: [n for n, job in jobs.items() if lane in job["lanes"]] for lane in LANES}
    head, busy, start, now, events = dict.fromkeys(LANES, 0), dict.fromkeys(LANES, False), {}, 0, []
    ready = [(job["rank"], name) for name, job in jobs.items() if job["lanes"] == ("CPU",) and not waiting[name]]
    heapq.heapify(ready)

    def begin(name):
        job = jobs[name]
        start[name] = now
        for lane in job["lanes"]:
            busy[lane] = True
            if lane != "CPU":
                head[lane] += 1
        heapq.heappush(events, (now + job["ns"], job["rank"], name))
        for other in inside.get(name, ()):
            start[other] = now + jobs[other]["at"]
            heapq.heappush(events, (start[other], jobs[other]["rank"], other))

    while True:
        for lane in ("SD", "PI", "RSP"):
            if head[lane] < len(queue[lane]) and not busy[lane]:
                name = queue[lane][head[lane]]
                job = jobs[name]
                if not waiting[name] and not any(busy[x] for x in job["lanes"]) and (
                        lane != "SD" or pages or "until" not in job) and room >= job.get("space", 0):
                    pages -= lane == "SD" and "until" in job       # A weight that stays takes no page.
                    room -= job.get("space", 0)
                    begin(name)
        if ready and not busy["CPU"]:
            begin(heapq.heappop(ready)[1])
        if not events:
            break
        now = events[0][0]
        while events and events[0][0] == now:
            name = heapq.heappop(events)[2]
            for lane in jobs[name]["lanes"]:
                busy[lane] = False
            for other in frees[name]:
                left[other] -= 1
                if not left[other]:
                    pages += jobs[other]["lanes"] == ("SD",)
                    room += jobs[other].get("space", 0)
            for other in nexts[name]:
                waiting[other] -= 1
                if not waiting[other] and jobs[other]["lanes"] == ("CPU",):
                    heapq.heappush(ready, (jobs[other]["rank"], other))
    if len(start) < len(jobs):
        raise ValueError("the listed order cannot finish with so few pages or so little landing space")
    return start


def ahead(jobs, pages, room, notice=()):
    """Starts when every lane takes the first ready job in listed order, skipping those that cannot start yet.

    The last page and landing space are kept for the first listed job still to start, so the plan cannot lock itself up.
    What nobody can use yet fills at most half of the pages and of the landing space.
    notice: lanes that get their next work only between CPU jobs, as in a program that does not look while it computes.
    """
    nexts, waiting, inside = defaultdict(list), {name: len(job["after"]) for name, job in jobs.items()}, moments(jobs)
    for name, job in jobs.items():
        for other in () if "at" in job else job["after"]:
            nexts[other].append(name)
    turn = {name: -1 if "work" in job else job.get("turn", job["rank"]) for name, job in jobs.items()}
    frees, left = defaultdict(list), {}
    for name, job in jobs.items():
        if "until" in job:
            left[name] = len(users(job))
            for other in users(job):
                frees[other].append(name)
    lane_of = lambda job: "both" if set(job["lanes"]) == {"CPU", "RSP"} else "+".join(job["lanes"])
    move_of = lambda lane: next((x for x in lane.split("+") if x in ("SD", "PI")), None)
    held = sorted({lane_of(job) for job in jobs.values()} - {*LANES, "both", ""})       # Transfers the CPU waits for.
    ready, queue, head = defaultdict(list), defaultdict(list), defaultdict(int)
    for name in sorted(jobs, key=turn.get):
        queue[lane_of(jobs[name])].append(name)
    biggest = max((job.get("space", 0) for job in jobs.values()), default=0)
    half, parked = dict(SD=pages / 2, PI=(room - sum(job["space"] for job in jobs.values() if "work" in job)) / 2), dict(SD=0, PI=0)

    def needs(move):
        """What the launch that uses a landed block waits for, apart from that block."""
        found, look = set(), users(jobs[move])[:1] if "until" in jobs[move] else [jobs[move]["lent"]]
        while look:
            for other in jobs[look.pop()]["after"]:
                if move in jobs[other]["after"]:     # Its set-up, which waits for the block too.
                    look.append(other)
                elif other != move:
                    found.add(other)
        return found
    user = {name: needs(name) for name, job in jobs.items() if "PI" in job["lanes"] and ("until" in job or "lent" in job) and "work" not in job}
    user.update({name: set().union(*(user[move] for move in job["until"] if move in user)) for name, job in jobs.items()
                 if "SD" in job["lanes"] and "until" in job})
    missing = {name: len(rows) for name, rows in user.items()}      # work still to do before a block that landed can be used
    lets = defaultdict(list)
    for name, rows in user.items():
        for other in rows:
            lets[other].append(name)
    busy, start, now, events = dict.fromkeys(LANES, False), {}, 0, []
    alike = defaultdict(lambda: defaultdict(list))   # Transfers that are ready, by what decides whether they can start.

    def offer(name):
        job, lane = jobs[name], lane_of(jobs[name])
        rows = alike[lane][job.get("space", 0), "until" in job, bool(missing.get(name))] if move_of(lane) else ready[lane]
        heapq.heappush(rows, (turn[name], name))

    def fits(move, size, paged, early, keep):
        if keep and early and parked[move] + (size or 1) > half[move]:
            return False
        return (pages > keep or not paged) if move == "SD" else room >= size + keep * biggest

    def transfer(lane, move, oldest):
        """The first ready transfer that can start: the head of a group of like ones, or the first listed, which may take the last space."""
        found = []
        if not waiting[oldest] and fits(move, jobs[oldest].get("space", 0), "until" in jobs[oldest], bool(missing.get(oldest)), False):
            found.append((turn[oldest], oldest))
        for kind, rows in alike[lane].items():
            while rows and (rows[0][1] in start or bool(missing.get(rows[0][1])) != kind[2]):
                heapq.heappop(rows)                  # It started, or moved to another group.
            if rows and fits(move, *kind, True):
                found.append(rows[0])
        return min(found)[1] if found else None
    for name in jobs:
        if not waiting[name]:
            offer(name)
    while True:
        for lane in ("SD", "PI", *held, "both", "RSP", "CPU"):
            lanes, move = ("CPU", "RSP") if lane == "both" else tuple(lane.split("+")), move_of(lane)
            if any(busy[x] for x in lanes) or not (alike if move else ready)[lane] or lane in notice and busy["CPU"]:
                continue
            if lane == "both" and jobs[ready[lane][0][1]]["ns"] > 50_000 and any(ready[x] and ready[x][0] < ready[lane][0] for x in lanes):
                continue                             # Earlier work of one processor goes first, except before a short set-up.
            if lane == "RSP" and ready["both"] and ready["both"][0] < ready[lane][0]:
                continue                             # The RSP waits for the CPU to join it.
            while head[lane] < len(queue[lane]) and queue[lane][head[lane]] in start:
                head[lane] += 1
            if head[lane] == len(queue[lane]):
                continue
            name = transfer(lane, move, queue[lane][head[lane]]) if move else heapq.heappop(ready[lane])[1]
            if name is None:
                continue
            pages -= move == "SD" and "until" in jobs[name]
            room -= jobs[name].get("space", 0)
            if move and missing.get(name):
                parked[move] += jobs[name].get("space", 1)
            start[name] = now
            for x in lanes:
                busy[x] = True
            heapq.heappush(events, (now + jobs[name]["ns"], jobs[name]["rank"], name))
            for other in inside.get(name, ()):
                start[other] = now + jobs[other]["at"]
                heapq.heappush(events, (start[other], jobs[other]["rank"], other))
        if not events:
            break
        now = events[0][0]
        while events and events[0][0] == now:
            name = heapq.heappop(events)[2]
            for x in jobs[name]["lanes"]:
                busy[x] = False
            for other in frees[name]:
                left[other] -= 1
                if not left[other]:
                    pages += "SD" in jobs[other]["lanes"]
                    room += jobs[other].get("space", 0)
                    half["PI"] += jobs[other]["space"] / 2 if "work" in jobs[other] else 0
            for other in lets[name]:
                missing[other] -= 1
                if not missing[other] and other in start:
                    parked[move_of(lane_of(jobs[other]))] -= jobs[other].get("space", 1)
                elif not missing[other] and not waiting[other]:
                    offer(other)
            for other in nexts[name]:
                waiting[other] -= 1
                if not waiting[other]:
                    offer(other)
    if len(start) < len(jobs):
        raise ValueError("this order cannot finish with so few pages or so little landing space")
    return start


def latest(jobs, start):
    """The latest start of every job that keeps each lane's order and the end of the plan; space is not looked at."""
    last = max(start[name] + job["ns"] for name, job in jobs.items())
    after, late = defaultdict(list), {}
    for name, job in jobs.items():
        for other in job["after"]:
            after[other].append(name)
    for lane in LANES:
        row = sorted((name for name, job in jobs.items() if lane in job["lanes"]), key=lambda name: (start[name], start[name] + jobs[name]["ns"]))
        for name, other in zip(row, row[1:]):
            after[name].append(other)
    for name in sorted(jobs, key=lambda name: (start[name] + jobs[name]["ns"], start[name]), reverse=True):
        late[name] = min((late.get(other, start[other]) for other in after[name]), default=last) - jobs[name]["ns"]
    return late


def refined(jobs, pages, room, rounds=3):
    """`ahead`, then again with each job's turn set by how late it could have started: what the end waits for goes first."""
    length = lambda plan: max(plan[name] + job["ns"] for name, job in jobs.items())
    best = start = ahead(jobs, pages, room)
    for _ in range(rounds):
        late = latest(jobs, start)
        try:
            start = ahead({name: dict(job, turn=late[name] + job["rank"] / 1e7) for name, job in jobs.items()}, pages, room)
        except ValueError:
            break
        if length(start) >= length(best):
            break
        best = start
    return best


def beside(jobs, start):
    """{job: ns it needs for the transfers that run during it}, and {card read: the page it takes}.

    beside: what a job takes longer when the bus works all through it (a card read: through the arrival of its data).
    beside_rsp: what it takes longer when the RSP moves data all through it; moves: how long an RSP job does that.
    beside_both: what it takes longer when both do at once; without it, the sum of the two.
    same: what a card read takes longer still when those transfers read the cartridge memory bank it writes.
    Each read takes the free page whose bank clashes least with the transfers beside it. Those read pages filled earlier,
    so taking the reads in order settles every bank."""
    bus = sorted((start[name], start[name] + job["ns"], name) for name, job in jobs.items() if job["lanes"] == ("PI",) and job["ns"])
    begins, need, page, taken = [row[0] for row in bus], {}, {}, {}
    ends = sorted((end, jobs[name]["steals"]) for _, end, name in bus if "steals" in jobs[name])
    stolen, total = [row[0] for row in ends], [0, *itertools.accumulate(row[1] for row in ends)]

    def bank(name):
        job = jobs[name]
        if "source" in job:                          # A piece that lands early belongs to its read.
            name = job["source"] if "at" not in jobs[job["source"]] else jobs[job["source"]]["after"][0]
            job = jobs[name]
        return job.get("bank") if name not in page else job["banks"][page[name]]

    if ends:                                         # An interrupt just before a job still holds the CPU when it starts.
        late = max(row[1] for row in ends)
        for name, job in jobs.items():
            if "CPU" in job["lanes"] and job["ns"]:
                need[name] = job.get("plain", job["ns"]) + total[bisect.bisect_left(stolen, start[name] + job["ns"])] - total[bisect.bisect_right(stolen, start[name] - late)]
    moving = sorted((start[name], start[name] + job["ns"], min(1., job["moves"] / job["ns"])) for name, job in jobs.items() if job.get("moves") and job["ns"])
    launched = [row[0] for row in moving]
    for name in sorted((name for name, job in jobs.items() if job.get("beside") or job.get("beside_rsp") or "banks" in job), key=start.get):
        job = jobs[name]
        full, end = job.get("plain", job["ns"]), start[name] + job["ns"]
        begin = start[name] + (full - job["data"] if "data" in job else 0)
        shared, at = defaultdict(int), max(0, bisect.bisect_right(begins, begin) - 1)
        while at < len(bus) and bus[at][0] < end:
            if (both := min(end, bus[at][1]) - max(begin, bus[at][0])) > 0:
                shared[bank(bus[at][2]) if "data" in job else None] += both
            at += 1
        clash = 0
        if job.get("banks"):
            spare = [k for k in range(len(job["banks"])) if taken.get(k, 0) <= start[name]]
            if not spare:
                raise ValueError(f"{name} finds no free card page")
            page[name] = min(spare, key=lambda k: (shared.get(job["banks"][k], 0), taken.get(k, 0)))
            taken[page[name]] = max(start[x] + jobs[x]["ns"] for x in users(job))
            clash = shared.get(job["banks"][page[name]], 0)
        elif "bank" in job:
            clash = shared.get(job["bank"], 0)
        busy, twice = 0., 0.                         # the RSP moves data; and a cartridge transfer runs at the same time
        if job.get("beside_rsp"):                    # The RSP runs one job at a time, so these do not overlap.
            at = max(0, bisect.bisect_right(launched, begin) - 1)
            while at < len(moving) and moving[at][0] < end:
                low, high, share = max(begin, moving[at][0]), min(end, moving[at][1]), moving[at][2]
                busy += max(0, high - low) * share
                if "beside_both" in job and high > low:
                    other = max(0, bisect.bisect_right(begins, low) - 1)
                    while other < len(bus) and bus[other][0] < high:
                        twice += max(0, min(high, bus[other][1]) - max(low, bus[other][0])) * share
                        other += 1
                at += 1
        if end > begin:
            need[name] = need.get(name, full) + math.ceil((job.get("beside", 0) * sum(shared.values()) + job.get("same", 0) * clash + job.get("beside_rsp", 0) * busy
                                                            + twice * (job.get("beside_both", 0) - job.get("beside", 0) - job.get("beside_rsp", 0))) / (end - begin))
    return need, page


def demands(jobs, start):
    """{job: what it asks of the console}, for the event simulator: its lanes, what it waits for, its ns with nothing else using
    RDRAM (interrupts of transfers that end in it included), and its traffic: refills and writebacks (cache lines), moves
    (ns of an RSP job spent moving data), carries (bytes of a cartridge transfer)."""
    quiet = {name: {key: value for key, value in job.items() if key not in ("beside", "beside_rsp", "beside_both")} if "CPU" in job["lanes"] else job for name, job in jobs.items()}
    need, _ = beside(quiet, start)
    asks = {}
    for name, job in jobs.items():
        cpu = "CPU" in job["lanes"]
        asks[name] = dict(alone=need.get(name, job.get("plain", job["ns"])) if cpu else job["ns"], after=job["after"],
                          **{key: job[key] for key in ("at", "refills", "writebacks", "moves", "carries") if job.get(key) is not None})
    return asks


def extras(jobs):
    """{job: the most ns that transfers beside it can add}."""
    most = {name: job.get("same", 0) + (max(job.get("beside", 0), job.get("beside_rsp", 0), job["beside_both"]) if "beside_both" in job
                                        else job.get("beside", 0) + job.get("beside_rsp", 0)) for name, job in jobs.items()}
    taking = [(job["ns"], job["steals"]) for job in jobs.values() if job.get("steals")]
    if taking:                                       # Transfers run one at a time, so only so many, the shortest, can end in a given time.
        each, ends = max(row[1] for row in taking), list(itertools.accumulate(sorted(row[0] for row in taking)))
        for name, job in jobs.items():
            if "CPU" in job["lanes"] and job["ns"]:
                base = job.get("plain", job["ns"]) + most[name]
                count = 0                            # those that end inside the job, which grows with each: one under way, then whole ones, and one just before it
                while (more := min(len(ends), bisect.bisect_right(ends, base + each * (count + 1)) + 1)) > count:
                    count = more
                most[name] += each * count
    return {name: extra for name, extra in most.items() if extra and jobs[name]["ns"]}


def longer(jobs, times):
    """The same jobs with these longer times; pieces of a card read land later in step with it."""
    jobs, inside = dict(jobs), moments(jobs)
    for name, ns in times.items():
        full = jobs[name].get("plain", jobs[name]["ns"])
        jobs[name] = dict(jobs[name], ns=ns, plain=full)
        for piece in inside.get(name, ()):
            first = jobs[piece].get("plain", jobs[piece]["at"])
            jobs[piece] = dict(jobs[piece], at=math.ceil(first * ns / full), plain=first)
    return jobs


def loaded(jobs, start, room=4096):
    """The jobs with the time to load RSP programs, the least any use of instruction memory takes for the order in `start`.

    `own` keeps a job's time without a load. Which programs stay is chosen exactly for this order (kernels/instruction_memory.py)."""
    order = sorted((name for name, job in jobs.items() if "program" in job and job["ns"]), key=start.get)
    if not order:
        return jobs
    from instruction_memory import least_loads
    size = {jobs[name]["program"][0]: jobs[name]["program"][1:] for name in order}
    _, loads, _ = least_loads([jobs[name]["program"][0] for name in order], {name: row[0] for name, row in size.items()},
                              {name: row[1] for name, row in size.items()}, room)
    takes = {order[at]: size[program][1] for at, program, _ in loads}
    new = {name: jobs[name].get("own", jobs[name]["ns"]) + takes.get(name, 0) for name in order}
    return {**jobs, **{name: dict(jobs[name], ns=ns, own=jobs[name].get("own", jobs[name]["ns"])) for name, ns in new.items()
                       if ns != jobs[name]["ns"] or "own" in jobs[name]}}


def shifted(jobs, old, start):
    """The plan `start` of the jobs `old`, moved only as far as the longer times in `jobs` need. Every lane keeps its order,
    and a job that needs a page or landing space waits for all that had been given back when it started. So it is always legal."""
    end = lambda name: start[name] + old[name]["ns"]
    backs = {"page": [], "space": []}
    for name, job in old.items():
        if "until" in job:
            backs["page" if job["lanes"] == ("SD",) else "space"].append((max(map(end, users(job))), name))
    for rows in backs.values():
        rows.sort()
    new, lane_free, given, given_at = {}, dict.fromkeys(LANES, 0), dict(page=0, space=0), dict(page=0, space=0)
    for name in sorted(jobs, key=lambda name: (start[name], jobs[name]["rank"])):
        job = jobs[name]
        if "at" in job:
            new[name] = new[job["after"][0]] + job["at"]
            continue
        begin = max([new[other] + jobs[other]["ns"] for other in job["after"]] + [lane_free[lane] for lane in job["lanes"]], default=0)
        if "until" in job or "stays" in job:
            kind = "page" if job["lanes"] == ("SD",) else "space"
            rows = backs[kind]
            while given[kind] < len(rows) and rows[given[kind]][0] <= start[name]:
                given_at[kind] = max([given_at[kind]] + [new[x] + jobs[x]["ns"] for x in users(old[rows[given[kind]][1]]) if x in new])
                given[kind] += 1
            begin = max(begin, given_at[kind])
        new[name] = begin
        for lane in job["lanes"]:
            lane_free[lane] = begin + job["ns"]
    return new


def settled(order, jobs, pages, room, rounds=12):
    """(jobs, starts) by `order`, where every job has the time it needs beside the transfers that run during it.

    The order is found once; then times grow and the plan shifts with them until every job has what it needs. Times only grow,
    so the result can always be kept, if sometimes a little too long. A fresh order for the grown times is taken if it is shorter."""
    most = extras(jobs)
    start = order(jobs, pages, room)
    old, jobs = jobs, loaded(jobs, start)
    if jobs is not old:
        start = shifted(jobs, old, start)
    if not most:
        return jobs, start
    full = lambda name: jobs[name].get("plain", jobs[name]["ns"])
    short = lambda need: {name: min(need[name] + most[name] // 50, full(name) + most[name]) for name in most if need.get(name, 0) > jobs[name]["ns"]}
    for turn in itertools.count():
        need, page = beside(jobs, start)
        grown = short(need)                          # A little more than it needs, or the last few would move for many rounds.
        if not grown:
            break
        if turn >= rounds - 1:                       # Still moving: these get all they can need, so each is here once at most.
            grown = {name: full(name) + most[name] for name in grown}
        old, jobs = jobs, longer(jobs, grown)
        start = shifted(jobs, old, start)
    length = lambda plan: max(plan[name] + job["ns"] for name, job in jobs.items())
    try:
        again = order(jobs, pages, room)
        others = loaded(jobs, again)
        again = shifted(others, jobs, again) if others is not jobs else again
        if max(again[name] + job["ns"] for name, job in others.items()) < length(start):
            need, other = beside(others, again)
            if not any(need.get(name, 0) > others[name]["ns"] for name in most):
                jobs, start, page = others, again, other
    except ValueError:
        pass                                         # This order locks up with the longer times.
    return {name: dict(job, page=page[name]) if name in page else job for name, job in jobs.items()}, start


def check(jobs, start, pages, room):
    """What a plan breaks, by its own sums."""
    end = {name: start[name] + job["ns"] for name, job in jobs.items()}
    wrong = [f"{name} starts before {other} ends" for name, job in jobs.items() for other in job["after"]
             if (start[name] != start[other] + job["at"] if "at" in job else start[name] < end[other])]
    for lane in LANES:
        rows = sorted((start[n], end[n], n) for n, job in jobs.items() if lane in job["lanes"] and job["ns"])
        wrong += [f"{b[2]} and {a[2]} share {lane}" for a, b in zip(rows, rows[1:]) if b[0] < a[1]]
    slot = max((job.get("space", 0) for job in jobs.values()), default=0)
    for kind, limit in (("page", pages), ("space", room), ("shared slot", slot)):
        moves = []
        for name, job in jobs.items():
            if "stays" in job and kind == "space":
                moves.append((start[name], job["space"]))
            if "until" in job and (small(job) if kind == "shared slot" else (job["lanes"] == ("SD",)) == (kind == "page")):
                size = 1 if kind == "page" else job["space"] if kind == "space" else job["bytes"]
                last = max(end[n] for n in users(job))
                moves += [(start[name], size), (last, -size)]
        used = 0
        for at, size in sorted(moves):
            used += size
            if used > limit:
                wrong.append(f"more than {limit} of {kind} in use at {at}")
                break
    return wrong


def floor(jobs):
    """ns no order can beat. On each lane, jobs that cannot start before `a` and have at least `t` to go after them run one
    after another, so the end is at least a + their work + t. This is the largest over every a and t.

    Jobs join in falling order of t; a tree over their earliest starts keeps the best a + work as they do (Vilim's theta tree)."""
    from graphlib import TopologicalSorter
    order = list(TopologicalSorter({name: job["after"] for name, job in jobs.items()}).static_order())
    early, left = dict.fromkeys(order, 0), {name: jobs[name]["ns"] for name in order}   # left: from its start to the end
    gap = lambda name, other: jobs[name]["at"] if "at" in jobs[name] else jobs[other]["ns"]
    for name in order:
        early[name] = max((early[other] + gap(name, other) for other in jobs[name]["after"]), default=0)
    for name in reversed(order):
        for other in jobs[name]["after"]:
            left[other] = max(left[other], gap(name, other) + left[name])
    best = max((early[name] + left[name] for name in order), default=0)
    for lane in {lane for job in jobs.values() for lane in job["lanes"]}:
        names = sorted((name for name in order if lane in jobs[name]["lanes"]), key=early.get)
        size = 1 << len(names).bit_length()
        work, ends = [0] * (2 * size), [float("-inf")] * (2 * size)
        place = {name: size + k for k, name in enumerate(names)}
        after = lambda name: left[name] - jobs[name]["ns"]
        for name in sorted(names, key=after, reverse=True):
            at = place[name]
            work[at], ends[at] = jobs[name]["ns"], early[name] + jobs[name]["ns"]
            while at > 1:
                at //= 2
                work[at] = work[2 * at] + work[2 * at + 1]
                ends[at] = max(ends[2 * at + 1], ends[2 * at] + work[2 * at + 1])
            best = max(best, ends[1] + after(name))
    return best


def free(jobs, pages, room, hint, *, seconds=None, name="window"):
    """(starts, lower bound in ns, proven) with every order free."""
    from ortools.sat.python import cp_model
    from proven import solve
    model = cp_model.CpModel()
    limit = max(hint[n] + job["ns"] for n, job in jobs.items())
    start = {n: model.new_int_var(0, limit - job["ns"], n) for n, job in jobs.items()}
    end = {n: start[n] + job["ns"] for n, job in jobs.items()}
    lanes, held = defaultdict(list), dict(page=[], space=[])
    for n, job in jobs.items():
        model.add_hint(start[n], hint[n])
        span = model.new_fixed_size_interval_var(start[n], job["ns"], n)
        for lane in job["lanes"]:
            lanes[lane].append(span)
        if "stays" in job:                           # Its home is taken from here to the end.
            size = model.new_int_var(0, limit, n + " held")
            held["space"].append((model.new_interval_var(start[n], size, limit, n + " hold"), job["space"]))
            model.add_hint(size, limit - hint[n])
        for other in job["after"]:
            if "at" in job:
                model.add(start[n] == start[other] + job["at"])
            else:
                model.add(start[n] >= end[other])
        if "until" in job:
            page = job["lanes"] == ("SD",)
            until = users(job)
            last = model.new_int_var(0, limit, n + " free")
            model.add_hint(last, max(hint[x] + jobs[x]["ns"] for x in until))
            for other in until:
                model.add(last >= end[other])
            size = model.new_int_var(0, limit, n + " held")
            held["page" if page else "space"].append((model.new_interval_var(start[n], size, last, n + " hold"), 1 if page else job["space"]))
            model.add_hint(size, max(hint[x] + jobs[x]["ns"] for x in until) - hint[n])
    for spans in lanes.values():
        model.add_no_overlap(spans)
    for kind, most in (("page", pages), ("space", room)):
        if held[kind]:
            model.add_cumulative([span for span, _ in held[kind]], [size for _, size in held[kind]], most)
    least = floor(jobs)
    finish = model.new_int_var(least, limit, "finish")
    model.add_hint(finish, limit)
    for value in end.values():
        model.add(finish >= value)
    model.minimize(finish)
    solver, status = solve(model, name, seconds=seconds)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(hint), least, False
    return {n: solver.value(x) for n, x in start.items()}, solver.best_objective_bound, status == cp_model.OPTIMAL


def both(jobs, pages, room, *, seconds=None, name="window"):
    """Listed order, work-ahead order, and the free order searched from the shorter of them.

    Work that takes longer beside a transfer gets all of that time here, which can always be kept. Without it no order
    gains more than the sum of it, so the bound is lowered by that sum, or is the floor of the jobs without it if that is
    higher, and such a plan is not called proven."""
    plain = floor(jobs)
    most = extras(jobs)
    extra = sum(most.values())
    jobs = longer(jobs, {name: jobs[name]["ns"] + more for name, more in most.items() if more})
    length = lambda plan: max(plan[n] + job["ns"] for n, job in jobs.items()) / 1e6
    plans = {"listed": listed(jobs, pages, room)}
    try:
        plans["ahead"] = refined(jobs, pages, room)
    except ValueError:
        pass                                         # Too little space to work ahead.
    best, low, proven = free(jobs, pages, room, min(plans.values(), key=length), seconds=seconds, name=name)
    plans["free"] = best
    bare, jobs = jobs, loaded(jobs, best)            # Loads depend on the order, so they come after it; the bound has none.
    if jobs is not bare:
        before = bare
        plans = {kind: (loaded(before, plan), plan) for kind, plan in plans.items()}
        plans = {kind: (rows, shifted(rows, before, plan)) for kind, (rows, plan) in plans.items()}
        for rows, plan in plans.values():
            if wrong := check(rows, plan, pages, room):
                raise ValueError("; ".join(wrong[:5]))
        ends = {kind: max(plan[n] + job["ns"] for n, job in rows.items()) / 1e6 for kind, (rows, plan) in plans.items()}
        return dict(jobs=len(jobs), **{f"{kind}_ms": end for kind, end in ends.items()}, bound_ms=max(plain, low - extra) / 1e6,
                    proven=ends["free"] * 1e6 <= max(plain, low - extra), loads_ms=sum(job["ns"] - job.get("own", job["ns"]) for job in jobs.values()) / 1e6,
                    busy_ms={lane: sum(job["ns"] for job in jobs.values() if lane in job["lanes"]) / 1e6 for lane in LANES},
                    starts={kind: plan for kind, (_, plan) in plans.items()})
    for plan in plans.values():
        if wrong := check(jobs, plan, pages, room):
            raise ValueError("; ".join(wrong[:5]))
    return dict(jobs=len(jobs), **{f"{kind}_ms": length(plan) for kind, plan in plans.items()}, bound_ms=max(plain, low - extra) / 1e6, proven=proven and not extra,
                busy_ms={lane: sum(job["ns"] for job in jobs.values() if lane in job["lanes"]) / 1e6 for lane in LANES},
                starts=plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=Path)
    parser.add_argument("machine", type=Path)
    parser.add_argument("--build", required=True)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--reply", type=int, required=True)
    parser.add_argument("--picks", type=Path)
    parser.add_argument("--where", type=json.loads, default={}, help="choices of whole_reply.py, as JSON")
    parser.add_argument("--word", type=int, default=1, help="pass number; 0 is the prompt")
    parser.add_argument("--stages", type=int, nargs=2, default=(0, None))
    parser.add_argument("--read-blocks", type=int, default=4)
    parser.add_argument("--read-sectors", type=int)
    parser.add_argument("--one-thread", action="store_true", help="replay a guest whose CPU does one thing at a time; no search")
    parser.add_argument("--positions-ahead", type=int, nargs="+", default=[0], help="prompt only: numbers of first positions that run ahead; each is solved")
    parser.add_argument("--pages", type=int, default=8)
    parser.add_argument("--landings", type=int, default=24)
    parser.add_argument("--seconds", type=float, help="stop early; the result then says so")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import plan
    work, machine = json.loads(args.work.read_text()), json.loads(args.machine.read_text())
    work.update(build=args.build, sd_clock_mhz=machine["build_prices"][args.build].get("sd_clock_mhz"))
    jobs_of = lambda scouts: stretch(plan, work, machine, args.prompt, args.reply, args.word, *args.stages, read_blocks=args.read_blocks,
                                     read_sectors=args.read_sectors, one_thread=args.one_thread, scouts=scouts,
                                     picks=json.loads(args.picks.read_text()) if args.picks else None, where=tuple(args.where.items()))
    room_of = lambda jobs: args.landings * max(job.get("space", 0) for job in jobs.values())
    if args.one_thread:
        jobs = jobs_of(0)
        start = listed(jobs, args.pages, room_of(jobs))
        if wrong := check(jobs, start, args.pages, room_of(jobs)):
            raise ValueError("; ".join(wrong[:5]))
        print(f"{max(start[n] + job['ns'] for n, job in jobs.items()) / 1e6:.1f} ms; busy " + ", ".join(
            f"{lane} {sum(job['ns'] for job in jobs.values() if lane in job['lanes']) / 1e6:.1f}" for lane in LANES))
        return
    results = []
    for scouts in args.positions_ahead:
        jobs = jobs_of(scouts)
        result = dict(positions_ahead=scouts, pages=args.pages, landings=args.landings, **both(
            jobs, args.pages, room_of(jobs), seconds=args.seconds, name=f"window {work['model']} {args.word} {args.stages} ahead {scouts}"))
        results.append(result)
        if args.output:                              # Kept after each one, so a stopped run still has its answers.
            args.output.write_text(json.dumps(results) + "\n")
        print(f'{scouts} positions ahead: {result["jobs"]} jobs; listed order {result["listed_ms"]:.1f} ms, '
              f'work-ahead order {result.get("ahead_ms", float("nan")):.1f}, free order {result["free_ms"]:.1f}, '
              f'bound {result["bound_ms"]:.1f}, {"proven best" if result["proven"] else "stopped early, not proven"}')
        print("  busy " + ", ".join(f"{lane} {ms:.1f}" for lane, ms in result["busy_ms"].items()), flush=True)
    if len(results) > 1:
        print(f'best {min(row["free_ms"] for row in results):.1f} ms; no order of these choices is under {min(row["bound_ms"] for row in results):.1f}')


if __name__ == "__main__":
    main()
