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
import heapq
import json
from collections import defaultdict
from pathlib import Path

LANES = "SD", "PI", "RSP", "CPU"


def stretch(planner, work, machine, prompt, reply, word, lo, hi, *, picks=None, where=(), read_blocks=4, read_sectors=None, one_thread=False):
    """Jobs of stages lo to hi of pass number word (0 is the prompt): {name: dict(lanes, ns, after, until, space)}.

    one_thread: a guest whose CPU does one thing at a time. It starts the next transfer of a matrix right after a launch and
    waits for it before it uses the launch's results; a new matrix begins when the last one is finished. Only blocks that
    were picked are read from the card ahead of that. A matrix is the blocks whose names differ in the last word only.
    """
    from whole_reply import reply_work
    whole, _ = reply_work(work, prompt, reply, picks=picks, where=where)
    planner.configure(whole, machine)
    starts = [k for k, stage in enumerate(planner.S) if stage.get("token_start") or k == 0]
    stages = planner.S[starts[word]:(starts + [len(planner.S)])[word + 1]][lo:hi]
    pool = {row["name"]: row for row in planner.D.get("pool", ())}
    price, place = planner.PRICE, {name: k for k, name in enumerate(pool)}
    sectors = lambda block: -(-block["bytes"] // 512)
    home = lambda block: block.get("home") or pool.get(block.get("pool"), {}).get("home", "card")
    jobs, ends, rank = {}, {}, 0

    def add(name, lanes, us, after=(), **more):
        nonlocal rank
        jobs[name] = dict(lanes=lanes, ns=round(us * 1000), after=sorted(set(after)), rank=rank, **more)
        rank += 1
        return name

    before = []                                      # what the next stage waits for
    for number, stage in enumerate(stages):
        op, gate = f"{lo + number}", before
        known = ends.get(stage["known_after"], []) if "known_after" in stage else []
        if stage["pre_cpu"] + stage.get("parallel_cpu_us", 0.):
            gate = [add(f"{op} cpu", ("CPU",), stage["pre_cpu"] + stage.get("parallel_cpu_us", 0.), gate)]
        if stage["pre_rsp"]:
            gate = [add(f"{op} rsp", ("RSP",), stage["pre_rsp"], gate)]
        matrix = lambda block: block["name"].rsplit(" ", 1)[0]
        turn = lambda prior, block, gate: gate if prior is None else prior[1] if prior[0] == matrix(block) else [prior[2]]
        reads, done, items = [], [], defaultdict(lambda: dict(done=[], wall=[]))
        for block in stage["blocks"]:
            at = place.get(block.get("pool"))
            last = reads[-1] if reads else None
            if last and at is not None and at == last[-1][0] + 1 and len(last) < read_blocks and block.get("joins", True) and (
                    home(block) == home(last[-1][1]) == "card") and (
                    not read_sectors or sum(sectors(b) for _, b in last) + sectors(block) <= read_sectors) and (
                    not one_thread or matrix(block) == matrix(last[-1][1])):
                last.append((at, block))
            else:
                reads.append([(at, block)])
        prior = None                                 # one thread: matrix, set-up and CPU work of the block before
        for r, group in enumerate(reads):
            first = group[0][1]
            address = ends.get(first["known_after"], []) if "known_after" in first else known
            size = sum(sectors(block) * 512 for _, block in group)
            if one_thread and "known_after" not in {**stage, **first}:
                address = address + turn(prior, first, gate)
            held = address                           # what the group's transfers wait for
            if home(first) == "card":
                sd = price.read(stage)
                ask = [add(f"{op}.{r} ask card", ("CPU",), sd.cpu_us, address)] if sd.cpu_us else address
                held = [add(f"{op}.{r} card", ("SD",), sd.occupancy(size, False), ask)]
            moves = []
            for b, (_, block) in enumerate(group):
                name, bus = f"{op}.{r}.{b}", price.transfer(block)
                item = items[json.dumps(block.get("choice", [op, r]))]
                alone, ready = block.get("alone_cpu_us", 0.), gate + item["wall"]
                free = []                            # when the one thread may ask for this block
                if one_thread:
                    free = turn(prior, block, gate)
                    ready = ready + ([prior[2]] if prior else [])
                if alone > 50.:                      # More than a launch: it uses what this item's blocks before it made.
                    ready = item["wall"] = [add(f"{name} alone", ("CPU", "RSP"), alone, ready + item["done"])]
                    free = ready if one_thread else free
                landed = []
                if home(block) != "ram":
                    ask = [add(f"{name} ask bus", ("CPU",), bus.cpu_us, held + free)] if bus.cpu_us else held + free
                    landed = [add(f"{name} bus", ("PI",), bus.occupancy(block["bytes"]) + bus.handover_us, ask, space=block["bytes"])]
                    moves += landed
                if 0 < alone <= 50.:
                    ready = [add(f"{name} set-up", ("CPU", "RSP"), alone, ready + landed)]
                run = add(f"{name} rsp", ("RSP",), block["rsp"], ready + landed)
                for move in landed:
                    jobs[move]["until"] = run
                after = add(f"{name} cpu", ("CPU",), block["cpu"] + block.get("parallel_cpu_us", 0.), [run])
                if one_thread:
                    if prior and prior[0] == matrix(block) and landed:
                        jobs[prior[2]]["after"] = sorted({*jobs[prior[2]]["after"], *landed})
                    prior = matrix(block), sorted({*ready, *landed}), after
                item["done"].append(after)
                done.append(after)
            if home(first) == "card":
                jobs[held[0]]["until"] = moves
        before = ends[stage["op"]] = done or gate
    return jobs


def listed(jobs, pages, room):
    """Starts when card, bus and RSP keep the listed order; the CPU takes the earliest listed piece that is ready."""
    waiting = {name: len(job["after"]) for name, job in jobs.items()}
    nexts, left = defaultdict(list), defaultdict(int)
    for name, job in jobs.items():
        for other in job["after"]:
            nexts[other].append(name)
    frees = defaultdict(list)
    for name, job in jobs.items():
        if "until" in job:
            kind = "page" if job["lanes"] == ("SD",) else "space"
            for other in job["until"] if kind == "page" else [job["until"]]:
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

    while True:
        for lane in ("SD", "PI", "RSP"):
            if head[lane] < len(queue[lane]) and not busy[lane]:
                name = queue[lane][head[lane]]
                job = jobs[name]
                if not waiting[name] and not any(busy[x] for x in job["lanes"]) and (
                        lane != "SD" or pages) and room >= job.get("space", 0):
                    pages -= lane == "SD"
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


def check(jobs, start, pages, room):
    """What a plan breaks, by its own sums."""
    end = {name: start[name] + job["ns"] for name, job in jobs.items()}
    wrong = [f"{name} starts before {other} ends" for name, job in jobs.items() for other in job["after"] if start[name] < end[other]]
    for lane in LANES:
        rows = sorted((start[n], end[n], n) for n, job in jobs.items() if lane in job["lanes"] and job["ns"])
        wrong += [f"{b[2]} and {a[2]} share {lane}" for a, b in zip(rows, rows[1:]) if b[0] < a[1]]
    for kind, limit in (("page", pages), ("space", room)):
        moves = []
        for name, job in jobs.items():
            if "until" in job and (job["lanes"] == ("SD",)) == (kind == "page"):
                size = 1 if kind == "page" else job["space"]
                last = max(end[n] for n in job["until"]) if kind == "page" else end[job["until"]]
                moves += [(start[name], size), (last, -size)]
        used = 0
        for at, size in sorted(moves):
            used += size
            if used > limit:
                wrong.append(f"more than {limit} of {kind} in use at {at}")
                break
    return wrong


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
        for other in job["after"]:
            model.add(start[n] >= end[other])
        if "until" in job:
            page = job["lanes"] == ("SD",)
            until = job["until"] if page else [job["until"]]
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
    finish = model.new_int_var(0, limit, "finish")
    model.add_hint(finish, limit)
    for value in end.values():
        model.add(finish >= value)
    model.minimize(finish)
    solver, status = solve(model, name, seconds=seconds)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(hint), 0., False
    return {n: solver.value(x) for n, x in start.items()}, solver.best_objective_bound, status == cp_model.OPTIMAL


def both(jobs, pages, room, *, seconds=None, name="window"):
    first = listed(jobs, pages, room)
    best, low, proven = free(jobs, pages, room, first, seconds=seconds, name=name)
    for plan in (first, best):
        if wrong := check(jobs, plan, pages, room):
            raise ValueError("; ".join(wrong[:5]))
    length = lambda plan: max(plan[n] + job["ns"] for n, job in jobs.items()) / 1e6
    return dict(jobs=len(jobs), listed_ms=length(first), free_ms=length(best), bound_ms=low / 1e6, proven=proven,
                busy_ms={lane: sum(job["ns"] for job in jobs.values() if lane in job["lanes"]) / 1e6 for lane in LANES},
                starts=dict(listed=first, free=best))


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
    parser.add_argument("--pages", type=int, default=8)
    parser.add_argument("--landings", type=int, default=24)
    parser.add_argument("--seconds", type=float, help="stop early; the result then says so")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import plan
    work, machine = json.loads(args.work.read_text()), json.loads(args.machine.read_text())
    work.update(build=args.build, sd_clock_mhz=machine["build_prices"][args.build].get("sd_clock_mhz"))
    jobs = stretch(plan, work, machine, args.prompt, args.reply, args.word, *args.stages, read_blocks=args.read_blocks,
                   read_sectors=args.read_sectors, one_thread=args.one_thread,
                   picks=json.loads(args.picks.read_text()) if args.picks else None, where=tuple(args.where.items()))
    room = args.landings * max(job.get("space", 0) for job in jobs.values())
    if args.one_thread:
        start = listed(jobs, args.pages, room)
        if wrong := check(jobs, start, args.pages, room):
            raise ValueError("; ".join(wrong[:5]))
        print(f"{max(start[n] + job['ns'] for n, job in jobs.items()) / 1e6:.1f} ms; busy " + ", ".join(
            f"{lane} {sum(job['ns'] for job in jobs.values() if lane in job['lanes']) / 1e6:.1f}" for lane in LANES))
        return
    result = both(jobs, args.pages, room, seconds=args.seconds, name=f"window {work['model']} {args.word} {args.stages}")
    if args.output:
        args.output.write_text(json.dumps(result) + "\n")
    print(f'{result["jobs"]} jobs; listed order {result["listed_ms"]:.1f} ms, free order {result["free_ms"]:.1f}, '
          f'bound {result["bound_ms"]:.1f}, {"proven best" if result["proven"] else "stopped early, not proven"}')
    print("  busy " + ", ".join(f"{lane} {ms:.1f}" for lane, ms in result["busy_ms"].items()))


if __name__ == "__main__":
    main()
