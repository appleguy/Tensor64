"""What a program must do for a plan's times to hold: which unit gets its next work while the CPU computes, inside which
CPU work, and what the reply loses when the program looks only between CPU jobs. Works on any jobs of window.py."""
import bisect
import re
from collections import defaultdict
from window import ahead

UNIT = dict(SD="card", PI="bus", RSP="RSP")
PART = {"cpu": "results and next inputs", "set-up": "launch set-up", "alone": "work done by the CPU while the RSP waits",
        "ask bus": "asking for a transfer", "ask card": "asking for a card read"}


def step_of(name):
    """The number of a job's step: "12", "12a" or "12p0" before its first dot or space."""
    return int(re.match(r"\d+", name)[0])


def part(name, steps):
    """(step, what the job does) in words, without layer numbers."""
    place, _, kind = name.partition(" ")
    place = place.split(".")
    step = steps[step_of(place[0]) % len(steps)].split(".")[-1].lstrip("0123456789 ")
    return step, PART.get(kind, kind) if len(place) > 1 else "work around the step"


def duties(jobs, start, steps, words):
    """{"first word" or "later words": [{unit, inside, step, times a word, longest wait ms}]}: starts that fall inside a
    CPU job, most often first. The wait is what is left of that job when the unit could start."""
    rows = sorted((start[name], start[name] + job["ns"], name) for name, job in jobs.items() if "CPU" in job["lanes"])
    begins, found = [row[0] for row in rows], defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for name, job in jobs.items():
        if "CPU" in job["lanes"] or "at" in job:
            continue
        at = bisect.bisect_left(begins, start[name]) - 1          # The CPU job that began before this start.
        if at >= 0 and rows[at][1] > start[name]:
            step, work = part(rows[at][2], steps)
            word = step_of(name) // len(steps)
            row = found["later words" if word else "first word"][UNIT[job["lanes"][0]], work, step]
            row[0] += 1
            row[1] = max(row[1], rows[at][1] - start[name])
    return {when: [dict(unit=unit, inside=work, step=step, times_a_word=round(count / max(1, words - 1 if when != "first word" else 1), 1),
                        longest_wait_ms=round(wait / 1e6, 3))
                   for (unit, work, step), (count, wait) in sorted(group.items(), key=lambda row: -row[1][0])]
            for when, group in found.items()}


def losses(jobs, pages, room):
    """{units served only between CPU jobs: ms the whole reply grows}."""
    length = lambda start: max(start[name] + job["ns"] for name, job in jobs.items()) / 1e6
    best, found = length(ahead(jobs, pages, room)), {}
    for lanes in (("SD",), ("PI",), ("RSP",), ("SD", "PI"), ("SD", "PI", "RSP")):
        try:
            found[" and ".join(UNIT[lane] for lane in lanes)] = round(length(ahead(jobs, pages, room, notice=lanes)) - best, 1)
        except ValueError:
            found[" and ".join(UNIT[lane] for lane in lanes)] = None
    return found


def blocked(jobs, pages, room):
    """ms the whole reply grows when the CPU also waits for every transfer (or every card read) it asks for."""
    length = lambda jobs, start: max(start[name] + job["ns"] for name, job in jobs.items()) / 1e6
    best, found = length(jobs, ahead(jobs, pages, room)), {}
    for lane in ("PI", "SD"):
        held = {name: dict(job, lanes=("CPU", lane)) if job["lanes"] == (lane,) else job for name, job in jobs.items()}
        try:
            found[UNIT[lane]] = round(length(held, ahead(held, pages, room)) - best, 1)
        except ValueError:
            found[UNIT[lane]] = None
    return found


def program(jobs, pages, room, steps, words):
    """All a program has to do for this plan, and what each part is worth, in one record."""
    start = ahead(jobs, pages, room)
    return dict(next_work_while_the_cpu_computes=duties(jobs, start, steps, words),
                ms_lost_if_it_looks_only_between_cpu_jobs=losses(jobs, pages, room),
                ms_lost_if_the_cpu_waits_for_each_transfer=blocked(jobs, pages, room))
