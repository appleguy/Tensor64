"""Times one given plan of a whole reply on the same price list the solver uses. Nothing is searched or fitted, and nothing here names a model.

priced.json is solve_reply.py's input. --plan is its `plan`: [landings, pages, positions ahead, kept weights, blocks a read, choices, share, late].
Choices left out take the first option offered. --program says what the running program cannot do yet, for example
{"queued": false, "one_block_ahead": true}: the CPU starts each transfer once the bus is idle, and asks for one block of the next matrix. "one_thread" (true or "behind") and "read_sectors" are window.stretch()'s rules for a program whose CPU does one thing at a time.
Use it to check the prices against a build that has run."""
import argparse
import copy
import json
from pathlib import Path

import plan
from places import build, prepare, word_of
from whole_reply import page_banks
from window import LANES, ahead, check, listed, pool, settled

ORDERS = {"ahead": ahead, "listed": listed}
WHOLE = "one_thread", "read_sectors"             # Rules for the whole program; the rest are about its transfers.


def score(priced, point, program=None, order="ahead"):
    """{first_ms, later_ms, whole_ms, words_ms, busy_ms}"""
    work, machine, name = dict(priced["work"]), copy.deepcopy(priced["machine"]), priced["build"]
    profile, cold = machine["build_prices"][name], priced["start"] == "cold"
    for row in (*profile.get("starts", {}).values(), *profile["pi"].values()):
        row.update({key: value for key, value in (program or {}).items() if key not in WHOLE})
    work.update(build=name, sd_clock_mhz=profile.get("sd_clock_mhz"))
    if "sd_bank" in profile:
        work.setdefault("card_page_banks", page_banks(work, machine["sd_bank_overlap"][profile["sd_bank"]]["bank_mask"]))
    task = prepare(work, machine, priced["prompt_positions"], priced["words"], picks=priced.get("picks"), where=(), cold=cold)
    asked = dict(point[5])
    for choice, option in asked.items():
        if choice not in task["choices"] or option not in task["choices"][choice]:
            raise ValueError(f"{choice}: {option!r} is not offered; offered: {task['choices'].get(choice)}")
    point = (*point[:3], tuple(map(tuple, point[3])), point[4], tuple((dict(task["where"]) | asked).items()), *point[6:])
    jobs = build(task, point, priced["words"], **{key: value for key, value in (program or {}).items() if key in WHOLE})
    room = pool(jobs, point[0] * plan.SLOT)
    jobs, start = settled(ORDERS[order], jobs, point[1], room)
    if wrong := check(jobs, start, point[1], room):
        raise AssertionError(wrong[0])
    ends, busy = {}, {}
    for job, row in jobs.items():
        word = word_of(job, task["stages"])
        ends[word] = max(ends.get(word, 0), start[job] + row["ns"])
        for lane in row["lanes"]:
            busy.setdefault(lane, {}).setdefault(word, 0)
            busy[lane][word] += row["ns"]
    ends = [ends[word] / 1e6 for word in sorted(ends)]
    words, later = [end - before for end, before in zip(ends, [0, *ends])], max(1, len(ends) - 1)
    return dict(plan=point, first_ms=words[0], later_ms=sum(words[1:]) / later, whole_ms=ends[-1], words_ms=words, busy_ms={
        lane: dict(first=busy[lane].get(0, 0) / 1e6, later=sum(ns for word, ns in busy[lane].items() if word) / 1e6 / later)
        for lane in LANES if lane in busy})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("priced")
    parser.add_argument("--plan", type=json.loads, required=True)
    parser.add_argument("--program", type=json.loads, default={})
    parser.add_argument("--order", choices=ORDERS, default="ahead")
    args = parser.parse_args()
    found = score(json.loads(Path(args.priced).read_text()), args.plan, args.program, args.order)
    print(f"first {found['first_ms']:.0f} ms, later {found['later_ms']:.0f}, whole reply {found['whole_ms']:.0f}")
    print("busy, ms: " + ", ".join(f"{lane} {row['first']:.0f} / {row['later']:.0f}" for lane, row in found["busy_ms"].items()))


if __name__ == "__main__":
    main()
