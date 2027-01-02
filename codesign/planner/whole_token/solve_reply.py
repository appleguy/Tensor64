"""Solves a whole reply of any model: priced.json in, plan.json out. Nothing here names a model.

priced.json: {"work": description, "machine": prices, "build": name of its price profile,
              "prompt_positions": n, "words": n, "start": "cold" or "preloaded",
              "picks": experts of each position (optional), "where": choices to begin with (optional)}

plan.json:   plan       the choices: what stays where, landing space, positions ahead, blocks a read, way of each step
             jobs       {name: {start, end, lanes, page?}} in ns, of the whole reply, and finish
             buffers    {name: {space, bytes, writer, readers, start, end}}: each landing buffer and cartridge page, for addresses
             words_ms, whole_ms, floor_ms (no plan at all can be faster), gap_ms
             options    {choice: {option: {ms, chosen}}}: the same plan with only this option changed, a few words replayed by the plain
                        rule and stretched to the whole reply; ms is null with "why" when it does not fit. Other choices are not tuned
                        again, so a difference is what the option does to this plan, not its best possible effect
             link       how far free order and start times were searched, stretch by stretch, and how many stretches are proven
             coverage   what was chosen, only priced, missing
             proof      in words, what is proven and what stopped on time

Steps: search over the choices by replay (places.py), then every order and start time free in overlapping stretches (link.py)."""
import argparse
import json
import os
import time
from pathlib import Path

import plan
from coverage import lines
from duties import program
from link import linked
from places import build, cheapest, covered, points, prepare, search, word_of
from whole_reply import bound, page_banks
from window import ahead, check, demands, pool, refined, settled, users


def compared(task, point):
    """What each option of each choice does to this plan, with everything else as it is."""
    from places import SHORT, replay
    words, out, chosen = min(SHORT, task["reply"]), {}, dict(point[5])
    for name, options in task["choices"].items():
        out[name] = {}
        for option in options:
            whole, first, problem = replay(task, (*point[:5], tuple((chosen | {name: option}).items()), *point[6:]), words)
            out[name][json.dumps(option) if isinstance(option, (tuple, list)) else str(option)] = dict(
                ms=whole, first_ms=first, chosen=option == chosen[name], **({"why": problem} if problem else {}))
    return out


def solve(priced, *, minutes=60, link_minutes=60, workers=None, seconds=30, sizes=(250, 1000), begin=(), log=print):
    work, machine, name = dict(priced["work"]), priced["machine"], priced["build"]
    prompt, words, cold = priced["prompt_positions"], priced["words"], priced["start"] == "cold"
    if priced["start"] not in ("cold", "preloaded"):
        raise ValueError("start: cold or preloaded")
    workers, profile, picks = workers or os.cpu_count(), machine["build_prices"][name], priced.get("picks")
    work.update(build=name, sd_clock_mhz=profile.get("sd_clock_mhz"))
    if "sd_bank" in profile:
        work.setdefault("card_page_banks", page_banks(work, machine["sd_bank_overlap"][profile["sd_bank"]]["bank_mask"]))
    task = prepare(work, machine, prompt, words, picks=picks, where=tuple(priced.get("where", {}).items()), cold=cold)
    task["from"] = points(begin)
    if not cold:                                     # A preloaded start can do all a cold one can.
        task["from"] += [(*point[:7], True) for point in task["from"]]
    best, tried = search(task, minutes, workers, log=log)
    found = None
    for _, _, point in best[:5]:                     # Estimates of a few words; the whole reply decides.
        jobs = build(task, point, words)
        room = pool(jobs, point[0] * plan.SLOT)
        for order in (ahead, refined):
            try:
                row = (*settled(order, jobs, point[1], room), point, room)
            except ValueError:
                continue
            end = max(row[1][job] + row[0][job]["ns"] for job in row[0])
            if found is None or end < found[0]:
                found = end, row
    if found is None:
        raise ValueError("no plan fits the whole reply")
    jobs, start, point, room = found[1]
    pages, until, link = point[1], time.time() + link_minutes * 60, []
    for size in sizes:
        left = until - time.time()
        if left <= 0:
            break
        row = linked(jobs, start, pages, room, size=size, seconds=seconds, total=left, workers=workers, log=log)
        jobs, start = row.pop("jobs"), row.pop("starts")
        link.append(dict(row, jobs_a_stretch=size))
    if wrong := check(jobs, start, pages, room):
        raise AssertionError(wrong[0])
    options = compared(task, point)
    build(task, point, words)                        # `plan` holds this plan again, for the program's duties below.
    end = {job: start[job] + row["ns"] for job, row in jobs.items()}
    finish, ends = max(end.values()), {}
    for job in jobs:
        word = word_of(job, task["stages"])
        ends[word] = max(ends.get(word, 0), end[job])
    buffers = {}
    for job, row in jobs.items():
        if "until" in row or "stays" in row:
            page, readers = row["lanes"] == ("SD",), users(row) if "until" in row else []
            if not page and not row.get("bytes"):    # A later piece of a block: it lands in the first piece's buffer.
                continue
            buffers[job] = dict({key: True for key in ("lent", "work") if key in row}, space="cartridge" if page else "rdram", bytes=point[4] * plan.SLOT if page else row["bytes"],
                                slot=point[4] * plan.SLOT if page else row["space"],   # 0: shares a slot, or has its own home.
                                writer=job, readers=list(readers), start=start[job], end=max((end[other] for other in readers), default=finish))
    asks = demands(jobs, start)
    floor = bound(plan, work, cheapest(machine, name), prompt, words, picks=picks, cold=cold)["ms"]
    last = link[-1] if link else None
    return dict(
        model=work.get("model"), start=priced["start"], prompt_positions=prompt, words=words, plan=point, plans_tried=tried,
        pi_rate=max(row["rate_MBps"] for row in machine["build_prices"][name]["pi"].values()),
        whole_ms=finish / 1e6, words_ms=[ends[word] / 1e6 for word in sorted(ends)], floor_ms=floor, gap_ms=finish / 1e6 - floor, finish=finish,
        jobs={job: dict(asks[job], start=start[job], end=end[job], lanes=list(row["lanes"]), **({"page": row["page"]} if "page" in row else {})) for job, row in jobs.items()},
        buffers=buffers, options=options, link=link, coverage=covered(task),
        the_program_must=program(jobs, pages, room, [stage["op"] for stage in plan.S][-task["stages"]:], words),
        proof="choices: a search that stopped on time, not proven. Order and start times: " + (
            "not searched beyond the rules" if not last else
            f"{last['proven_windows']} of {last['windows']} stretches of {last['jobs_a_stretch']} jobs proven best with the rest as it is; "
            + ("no stretch gains any more" if last["settled"] else "stopped on time")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("priced"); parser.add_argument("--output", required=True)
    parser.add_argument("--minutes", type=float, default=60, help="search over the choices")
    parser.add_argument("--link-minutes", type=float, default=60, help="free order and start times")
    parser.add_argument("--seconds", type=float, default=30, help="most for one stretch")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--from", dest="begin", help="an earlier plan.json, or the output of places.py")
    args = parser.parse_args()
    begin = []
    if args.begin:
        old = json.loads(Path(args.begin).read_text())
        begin = [old["plan"]] if "plan" in old else [row["plan"] for row in old["best"]]
    found = solve(json.loads(Path(args.priced).read_text()), minutes=args.minutes, link_minutes=args.link_minutes, workers=args.workers,
                  seconds=args.seconds, begin=begin, log=lambda line: print(line, flush=True))
    Path(args.output).write_text(json.dumps(found))
    print(f"{found['model']} {found['start']}: {found['whole_ms']:.0f} ms, first word {found['words_ms'][0]:.0f}, floor {found['floor_ms']:.0f}, "
          f"gap {found['gap_ms']:.0f} ms ({100 * found['gap_ms'] / found['floor_ms']:.1f}%)\n  {found['proof']}")
    print("\n".join("  " + line for line in lines(found["coverage"])))


if __name__ == "__main__":
    main()
