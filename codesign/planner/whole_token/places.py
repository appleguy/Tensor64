"""Choose together, over a whole reply: landings, the weights that stay in RDRAM, card pages, blocks a card read, how many
prompt positions a pass takes or run ahead, how many blocks stay landed for the positions behind them, from a preloaded start whether kept
weights are in RDRAM already or come at their first use, and every choice the work itself lists (whole_reply.settings:
processors, launch sizes, scans, orders). Every plan is replayed as jobs with every wait (window.py); the best legal one
is kept.

  python places.py WORK.json MACHINE.json --prompt 16 --reply 10 --picks P.json --where JSON [--cold] [--workers 8]
                   [--minutes 30] [--build 260m] --output OUT.json
  python places.py ... --start OUT.json --part 0 20 28 [--seconds S] --output PART.json    every order free in a stretch of its best plan

Weights are named by step: {step: pieces kept}. Only weights every word uses can stay, so nothing depends on a prompt.
Later words are alike, so the search replays three words and repeats the last; the answer is replayed in full.
It is a search, not a proof: the result carries the floor no plan can beat (whole_reply.bound).
"""
import argparse, itertools, json, random, time
from multiprocessing import Pool
import plan
from coverage import coverage, lines
from duties import program, step_of
from window import STARTS, ahead, both, check, pool, refined, settled, stretch, ways
from whole_reply import FREED, HOLD, PASS, bound, page_banks, settings

SHORT = 3


def steps():
    """{step: [names of weights every word uses]} of the loaded work, without those the description places itself."""
    found, seen = {}, set()
    for stage in plan.S:
        for block in stage["blocks"]:
            row = plan.POOL.get(block.get("pool"))
            if row and row["uses"] >= 1 and not row.get("home") and row["name"] not in seen:
                seen.add(row["name"])
                found.setdefault(stage["op"], []).append(row["name"])
    return found


def word_of(name, size):
    return step_of(name) // size


def passes(task, way):
    """How many passes the prompt takes."""
    return -(-task["prompt"] // dict(way).get(PASS, task["prompt"]))


def build(task, point, reply, word=None, lo=0, hi=None, **program):
    """Jobs of one plan: the whole reply, or stages lo to hi of one word (0 is the prompt). program: limits of a running program, for stretch()."""
    landings, pages, scouts, keep, blocks, way, share, late = point
    rule = tuple(name for step, count in keep for name in task["names"][step][:count])
    return stretch(plan, task["work"], task["machine"], task["prompt"], reply, word, lo, hi, picks=task["picks"], where=way,
                   scouts=0 if word or passes(task, way) > 1 else scouts, cold=not word and (task["cold"] or late and "ram"), read_blocks=blocks, space=(landings, pages, rule), share=share, **program)


def replay(task, point, reply, order=ahead):
    """(whole ms, first ms, problem) of one plan, replayed for `reply` words and stretched to the full reply."""
    landings, pages = point[:2]
    try:
        jobs = build(task, point, reply)
        jobs, start = settled(order, jobs, pages, pool(jobs, landings * plan.SLOT))
    except (plan.PlacementError, ValueError) as problem:
        return None, None, str(problem)[:100]
    wrong = check(jobs, start, pages, pool(jobs, landings * plan.SLOT))
    if wrong:
        return None, None, str(wrong[0])[:100]
    ends, size = {}, task["stages"]
    for name, job in jobs.items():
        word = word_of(name, size)
        ends[word] = max(ends.get(word, 0), start[name] + job["ns"])
    words = [ends[word] / 1e6 for word in sorted(ends)]
    return words[-1] + (task["reply"] - reply) * (words[-1] - words[-2]), words[0], None


TASK = None


def begin(task):
    global TASK
    TASK = task


def trial(point):
    return point, replay(TASK, point, min(SHORT, TASK["reply"]))


def fitted(point, task):
    """The same plan naming only weights that fit beside its landings, so that equal plans are tried once.

    A plan of another build may start a search: steps and options this one does not have are left out."""
    landings, pages, scouts, keep, blocks, way, share, late = point
    scouts = scouts if task.get("ahead") is None else task["ahead"]
    way = tuple((name, option) for name, option in way if name not in task["choices"] or option in task["choices"][name])
    way += tuple((name, option) for name, option in task["where"] if name not in dict(way))
    scouts = scouts if passes(task, way) == 1 else 0
    each = dict(way).get(PASS, task["prompt"])
    room, kept = task["room"] - landings * task["landing"] + task["a_position"] * (task["prompt"] - each), []
    if dict(way).get(FREED) == "landing space":
        room += task["a_position"] * (each - 1) + -(each * task["a_position"] // task["landing"]) * task["landing"]
    for step, count in keep:
        if step not in task["names"]:
            continue
        count = min(count, len(task["names"][step]), max(0, room) // task["sizes"][step])
        if count:
            kept.append((step, count))
            room -= count * task["sizes"][step]
    order = list(task["names"])
    return landings, pages, scouts, tuple(sorted(kept, key=lambda row: order.index(row[0]))), blocks, way, share if scouts else 0, late and not task["cold"]


def near(point, task, rng):
    """A plan close to this one: one or two changes in any of the choices."""
    landings, pages, scouts, keep, blocks, way, share, late = point
    names, most, keep, way = task["names"], max(0, task["prompt"] - 1), dict(keep), dict(way)
    for _ in range(rng.choice((1, 1, 2))):
        kind = rng.random()
        if kind < .2:
            landings = max(4, landings + rng.choice((-16, -8, -4, -2, 2, 4, 8, 16)))
        elif kind < .27:
            pages = max(2, min(64, rng.choice((pages // 2, pages * 2, pages - 1, pages + 1))))
        elif kind < .37:
            scouts = max(0, min(most, scouts + rng.choice((-2, -1, 1, 2))))
        elif kind < .42:
            blocks = rng.choice((1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36))
        elif kind < .47:
            share = rng.choice((0, 2, 4, 8, 99))
        elif kind < .5 and not task["cold"]:
            late = not late
        elif kind < .65 and task["choices"]:
            name = rng.choice(list(task["choices"]))
            way[name] = rng.choice(task["choices"][name])
        else:
            to = rng.choice(list(names))
            kept = [step for step in keep if step != to]
            count = rng.choice((1, 2, 4, 8, len(names[to])))
            if kept and rng.random() < .8:
                out = rng.choice(kept)
                count = min(count, keep[out])
                keep[out] -= count
            if rng.random() < .8:
                keep[to] = min(len(names[to]), keep.get(to, 0) + count)
    # Any order of the steps, as the last ones named lose out when room is short.
    order = [step for step in names if keep.get(step)]
    if rng.random() < .3:
        rng.shuffle(order)
    return landings, pages, scouts, tuple((step, keep[step]) for step in order), blocks, tuple(way.items()), share, late


def starts(task):
    """Keep the first steps' weights, the last steps', or none by name, at a few sizes of landing space."""
    names, prompt = task["names"], task["prompt"]
    full = [(step, len(names[step])) for step in names]
    for landings in (16, 32, 48, 64):
        for keep in (full, [(names_step, 0) for names_step in names], full[len(full) // 2:], full[-1:]):
            yield landings, 16, min(6, max(0, prompt - 1)), tuple(row for row in keep if row[1]), 4, task["where"], 0, False


def search(task, minutes, workers, seed=1, log=print):
    rng, best, seen, tried, end = random.Random(seed), [], set(), 0, time.time() + minutes * 60
    with Pool(workers, begin, (task,)) as pool:
        batch = list(starts(task)) + list(task.get("from", ()))
        while True:
            batch = [point for point in dict.fromkeys(fitted(point, task) for point in batch) if point not in seen]
            seen.update(batch)
            for point, (whole, first, problem) in pool.imap_unordered(trial, batch):
                tried += 1
                if problem is None:
                    best.append((whole, first, point))
            best = sorted(best, key=lambda row: (row[0], row[1]))[:24]
            log(f"{tried} plans, best {best[0][0]:.0f} ms, first word {best[0][1]:.0f}, {best[0][2]}")
            if time.time() > end:
                return best, tried
            batch = []
            while len(batch) < workers * 4:          # Better plans are changed more often; the rest keep the search broad.
                batch.append(near(best[min(len(best) - 1, int(rng.expovariate(.35)))][2], task, rng))


def prepare(work, machine, prompt, reply, *, picks, where, cold):
    """The task for `search`: every choice with its options, and the weights that may stay, over all options."""
    choices = {name: options for name, options in settings(work, prompt).items() if len(options) > 1 and name != "code kept loaded"}
    if offered := ways(machine, work.get("build")):
        choices.update({name: tuple(offered) for name in STARTS if len(offered) > 1})
    choices[PASS] = tuple(dict.fromkeys(-(-prompt // k) for k in range(1, prompt + 1)))
    if reply > 2:
        choices[HOLD] = ("none", *((which, many) for many in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48) for which in ("first", "spread", "last")))
        if prompt > 1 and any(row.get("bytes_per_batch_position") for row in work["ram_fixed"]):
            choices[FREED] = ("kept", "landing space")
    where = tuple(({name: options[0] for name, options in choices.items()} | dict(where)).items())
    names, sizes = {}, {}
    for option in itertools.product(*work.get("options", {}).values()):
        way = tuple((dict(where) | dict(zip(work.get("options", {}), option)) | {PASS: prompt, FREED: "kept", HOLD: "none"}).items())
        stretch(plan, work, machine, prompt, 2, None, 0, None, picks=picks, where=way, space=(4, 4, "first"), cold=cold)
        for step, rows in steps().items():
            if step not in names:
                names[step] = rows
                sizes[step] = max(plan.up(plan.POOL[name]["bytes"], 16) + 8 for name in rows)
    stages = next(index for index, stage in enumerate(plan.S) if index and stage.get("token_start"))
    # What is left of RDRAM after the program and the weights that always stay, as plan.shelve counts it.
    room = plan.RAM[1] - plan.RAM[0] - plan.ramfix - 4096 - sum(
        plan.up(row["bytes"], 16) + 8 for row in plan.POOL.values() if row.get("home") == "ram")
    return dict(work=work, machine=machine, prompt=prompt, reply=reply, picks=picks, where=where, cold=cold, names=names,
                stages=stages, choices=choices, room=room, landing=plan.SLOT, sizes=sizes,
                a_position=sum(row.get("bytes_per_batch_position", 0) for row in work["ram_fixed"]))


def cheapest(machine, build):
    """The machine with the least CPU time any way of starting a transfer takes, for a floor that holds for all of them."""
    offered = ways(machine, build)
    if not offered:
        return machine
    least = min(row.get("ask_us", 0.) + row.get("irq_us", 0.) for row in offered.values())
    profile = machine["build_prices"][build]
    bus = {name: dict(row, cpu_us=min(row.get("cpu_us") or 0., least)) for name, row in profile["pi"].items()}
    return {**machine, "build_prices": {**machine["build_prices"], build: {**profile, "pi": bus}}}


def covered(task):
    """What this search chose, only priced, or left out."""
    own = {"prompt positions running ahead": range(task["prompt"] if task.get("ahead") is None else 1),
           "when kept weights arrive": (False,) if task["cold"] else (False, True)}
    return coverage(task["work"], task["choices"] | own, plan.PRICE, dict(standing="missing", why="this solver does not charge them"), jobs=True)


def part(task, point, word, lo, hi, *, seconds=None):
    """One stretch of a plan with every order free (CP-SAT): best time, lower bound, and whether it ended on a proof."""
    jobs = build(task, point, task["reply"], word, lo, hi)
    return dict(word=word, stages=[lo, hi], plan=point, **both(
        jobs, point[1], pool(jobs, point[0] * plan.SLOT), seconds=seconds, name=f"{task['work']['model']} word {word} stages {lo}-{hi}"))


def points(rows):
    """Plans out of a file, as `search` takes them."""
    return [(a, b, c, tuple(map(tuple, keep)), d, tuple((name, tuple(way) if isinstance(way, list) else way) for name, way in where), *rest, *(0, False)[len(rest):])
            for a, b, c, keep, d, where, *rest in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work"); parser.add_argument("machine")
    parser.add_argument("--build", required=True)
    parser.add_argument("--prompt", type=int, required=True); parser.add_argument("--reply", type=int, required=True)
    parser.add_argument("--picks"); parser.add_argument("--where", default="{}")
    parser.add_argument("--cold", action="store_true"); parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--minutes", type=float, default=30); parser.add_argument("--start", help="an earlier OUT.json")
    parser.add_argument("--fix", type=json.loads, default={}, help="choices that may not change, as JSON, to price what an option is worth")
    parser.add_argument("--ahead", type=int, help="hold this many prompt positions running ahead; 0 is one group of all")
    parser.add_argument("--part", type=int, nargs=3, metavar=("WORD", "LO", "HI"), help="no search: solve these stages of the best plan in --start")
    parser.add_argument("--seconds", type=float, help="with --part: stop early; the result then says so")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    load = lambda path: json.load(open(path))
    work, machine = load(args.work), load(args.machine)
    work.update(build=args.build, sd_clock_mhz=machine["build_prices"][args.build].get("sd_clock_mhz"))
    if "sd_bank" in (profile := machine["build_prices"][args.build]):
        work.setdefault("card_page_banks", page_banks(work, machine["sd_bank_overlap"][profile["sd_bank"]]["bank_mask"]))
    picks = load(args.picks) if args.picks else None
    task = prepare(work, machine, args.prompt, args.reply, picks=picks, where=tuple((json.loads(args.where) | args.fix).items()), cold=args.cold)
    task["choices"] = {name: options for name, options in task["choices"].items() if name not in args.fix}
    task["ahead"] = args.ahead
    if args.start:
        task["from"] = points(row["plan"] for row in load(args.start)["best"])
        task["from"] = [(*point[:5], tuple((dict(point[5]) | args.fix).items()), *point[6:]) for point in task["from"]]
        if not args.cold:                            # A preloaded start can do all a cold one can.
            task["from"] += [(*point[:7], True) for point in task["from"]]
    if args.part:
        row = part(task, task["from"][0], *args.part, seconds=args.seconds)
        row["stopped_early"] = not row["proven"]
        json.dump(row, open(args.output, "w"))
        print(f"word {args.part[0]} stages {args.part[1]}-{args.part[2]}: {row['jobs']} jobs, rule {row.get('ahead_ms', row['listed_ms']):.1f} ms, every order free "
              f"{row['free_ms']:.1f}, bound {row['bound_ms']:.1f}, gap {row['free_ms'] - row['bound_ms']:.1f}, {'proven best' if row['proven'] else 'stopped on time, not proven'}")
        return
    best, tried = search(task, args.minutes, args.workers, log=lambda line: print(line, flush=True))
    rows = []
    for whole, first, point in best[:5]:
        full = replay(task, point, args.reply, refined)
        rows.append(dict(whole_ms=full[0], first_ms=full[1], problem=full[2], estimate_ms=whole, plan=point))
    rows.sort(key=lambda row: row["whole_ms"] or 1e18)
    jobs = build(task, rows[0]["plan"], args.reply)
    needs = program(jobs, rows[0]["plan"][1], pool(jobs, rows[0]["plan"][0] * plan.SLOT), [stage["op"] for stage in plan.S][-task["stages"]:], args.reply)
    floor = bound(plan, work, cheapest(machine, args.build), args.prompt, args.reply, picks=picks, cold=args.cold)["ms"]
    json.dump(dict(model=work["model"], cold=args.cold, plans_tried=tried, floor_ms=floor, proven=False, best=rows, the_program_must=needs, coverage=covered(task)), open(args.output, "w"), indent=1)
    print(f"{work['model']} {'cold' if args.cold else 'preloaded'}: {rows[0]['whole_ms']:.0f} ms, first word {rows[0]['first_ms']:.0f}, "
          f"floor {floor:.0f}, {tried} plans, a search and not a proof\n  {rows[0]['plan']}")
    print("  the program must give units their next work while the CPU computes; ms lost if it looks only between CPU jobs: "
          f"{needs['ms_lost_if_it_looks_only_between_cpu_jobs']}; if the CPU waits for each transfer: {needs['ms_lost_if_the_cpu_waits_for_each_transfer']}")
    for line in lines(covered(task)):
        print("  " + line)


if __name__ == "__main__":
    main()
