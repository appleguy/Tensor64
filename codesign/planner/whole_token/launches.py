"""Work that runs as launches of up to some number of positions, priced in parts.

work["jobs"] = {name: {
    "kernel": code it needs,  "code_bytes": its size,  "load_us": loading that code,
    "cpu": {part: us}, "cpu_item": {part: us},     CPU time a launch, and for each position in it
    "alone": {part: us}, "alone_item": {part: us}, CPU time during which the RSP stands idle
    "rsp": {part: us}, "rsp_item": {part: us},     the same for the RSP
    "rsp_measured": {"1": us, "2": us},            a whole launch of that size, used instead of the parts
    "rsp_moves": {"1": us, "2": us},               how much of a launch of that size the RSP spends moving data
    "most": n,  "memory": {"room": bytes, "fixed": bytes, "item": bytes}}}

Parts have free names: issue, cache write-back, DMA in, DMA out, weights, arithmetic.
A time is a number, [number, where it comes from], or "library:NAME" for a program in
codesign/kernels/costs.json, which brings its own standing (console or event). The positions in a launch are
limited by "most" and by what fits "room". A stage's inputs are all known when the
stage starts, so filling a launch takes no time of its own here.
"""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from itertools import chain, combinations
from pathlib import Path

FIELDS = {"kernel", "code_bytes", "load_us", "cpu", "cpu_item", "alone", "alone_item", "rsp", "rsp_item", "rsp_measured", "rsp_moves", "most", "memory"}
UNSTATED = "not stated"


@lru_cache(None)
def library():
    spec = spec_from_file_location("kernel_costs", Path(__file__).parents[2] / "kernels/costs.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def price(value):
    """A time and where it comes from."""
    if isinstance(value, str):
        if not value.startswith("library:"):
            raise ValueError(f"a time given by name must start with library: {value!r}")
        return library().cost(value.removeprefix("library:"))
    us, source = value if isinstance(value, (list, tuple)) else (value, UNSTATED)
    if us < 0:
        raise ValueError("a time cannot be negative")
    return us, source


def largest(job):
    """Most positions one launch can carry."""
    unknown = set(job) - FIELDS
    if unknown:
        raise ValueError(f"unknown job fields {sorted(unknown)}")
    memory = job.get("memory")
    limits = [job[key] for key in ("most",) if key in job]
    if memory:
        limits.append((memory["room"] - memory["fixed"]) // memory["item"])
    if not limits or min(limits) < 1:
        raise ValueError("a job needs room for at least one position: give most or memory")
    return min(limits)


def launch(job, count):
    """One launch of count positions: {processor: {(part, source): us}}."""
    result = {"cpu": {}, "alone": {}, "rsp": {}}
    measured = job.get("rsp_measured", {})
    for lane, row in result.items():
        if lane == "rsp" and str(count) in measured:
            us, source = price(measured[str(count)])
            row["whole launch", source] = us
            continue
        if lane == "rsp" and not (job.get("rsp") or job.get("rsp_item")):
            raise ValueError(f"no RSP price for {count} positions")
        for parts, times in ((job.get(lane, {}), 1), (job.get(lane + "_item", {}), count)):
            for part, value in parts.items():
                us, source = price(value)
                row[part, source] = row.get((part, source), 0.) + us * times
    return result


def best_split(job, positions, most, lanes=("cpu", "alone", "rsp")):
    """Sizes of the launches that carry all positions in the least time on lanes."""
    times = {n: sum(sum(launch(job, n)[lane].values()) for lane in lanes)
             for n in range(1, min(most, largest(job), positions) + 1)}

    @lru_cache(None)
    def least(left):
        return min(((times[n] + least(left-n)[0], (n, *least(left-n)[1])) for n in times if n <= left),
                   default=(0., ()))
    for left in range(positions):  # shallow recursion
        least(left)
    return least(positions)[1]


def useful_sizes(job, positions):
    """Limits on positions a launch worth trying, largest first. One is left out if another needs no more of any processor for any count."""
    def need(most):
        rows = []
        for count in range(1, positions + 1):
            lanes = [launch(job, n) for n in best_split(job, count, most)]
            rows += [sum(sum(row[lane].values()) for row in lanes) for lane in ("cpu", "alone", "rsp")]
        return rows
    kept = []
    for most in range(min(largest(job), positions), 0, -1):
        mine = need(most)
        if not any(all(a <= b + 1e-9 for a, b in zip(other, mine)) for _, other in kept):
            kept = [row for row in kept if not all(a <= b + 1e-9 for a, b in zip(mine, row[1]))] + [(most, mine)]
    return tuple(most for most, _ in kept)


def kept_choices(work):
    """Sets of kernels that can stay in instruction memory while every other one still loads."""
    size = {}
    for job in work.get("jobs", {}).values():
        if "code_bytes" in job and size.setdefault(job["kernel"], job["code_bytes"]) != job["code_bytes"]:
            raise ValueError(f'{job["kernel"]}: two code sizes')
    room = work.get("imem_bytes", 4096)
    if any(value > room for value in size.values()):
        raise ValueError("a kernel is larger than instruction memory")
    return [kept for kept in chain.from_iterable(combinations(size, n) for n in range(len(size) + 1))
            if sum(size[name] for name in kept) + max((value for name, value in size.items()
                                                     if name not in kept), default=0) <= room]


class Launches:
    """Turns the runs of one reply into processor times and keeps the count."""

    def __init__(self, work, most=(), kept=(), least=False, ahead=()):
        self.jobs, self.most, self.kept, self.least = work.get("jobs", {}), dict(most), set(kept), least
        self.loaded, self.held = None, set()
        ahead = dict(ahead)
        self.ready, self.start = ahead.get("ready", {}), ahead.get("start_us", {})
        if (set(self.ready) | set(self.start)) - set(self.jobs):
            raise ValueError("work prepared ahead names a job that is not listed")
        if any(not 0 <= share <= 1 for row in self.ready.values() for share in row.values()):
            raise ValueError("the share of work that is ready must be from 0 to 1")
        self.count = {name: dict(sizes={}, parts={}) for name in self.jobs}

    def add(self, name, lane, part, source, us):
        row = self.count[name]["parts"]
        key = lane, part, source
        row[key] = row.get(key, 0.) + us

    def run(self, name, times, positions):
        """Microseconds by processor of a job that needs times launches for each group."""
        job = self.jobs[name]
        most = self.most.get(name, largest(job))
        total, moves = dict(cpu=0., alone=0., rsp=0.), job.get("rsp_moves", {})
        if self.least:  # what no split can beat, one processor at a time, code already loaded
            for lane in total:
                total[lane] = times * sum(sum(launch(job, n)[lane].values())
                                          for n in best_split(job, positions, most, (lane,)))
            return dict(total, moves=0.)
        moved_us = 0.
        for n in best_split(job, positions, most):
            sizes = self.count[name]["sizes"]
            sizes[n] = sizes.get(n, 0) + times
            moved_us = moved_us + times * moves.get(str(n), 0.)
            for lane, parts in launch(job, n).items():
                for (part, source), us in parts.items():
                    self.add(name, lane, part, source, times * us)
                    total[lane] += times * us
            if name in self.start:
                us, source = price(self.start[name])
                self.add(name, "cpu", "start of a prepared launch", source, times * us)
                total["cpu"] += times * us
        # Prepared while the RSP was still running: the same CPU time, without stopping the RSP.
        moved = total["alone"] * self.ready.get(name, {}).get("launch", 0.)
        total["alone"] -= moved
        total["cpu"] += moved
        kernel = job.get("kernel")
        if "load_us" in job and kernel != self.loaded and kernel not in self.held:
            us, source = price(job["load_us"])
            self.add(name, "rsp", "code load", source, us)
            total["rsp"] += us
            if kernel in self.kept:
                self.held.add(kernel)
            else:
                self.loaded = kernel
        return dict(total, moves=moved_us)

    def report(self):
        """Per job: launches by size, and milliseconds by processor, part and source."""
        return {name: dict(launches={str(n): k for n, k in sorted(row["sizes"].items())},
                           ms=[dict(processor="CPU alone" if lane == "alone" else lane.upper(), part=part, source=source, ms=us/1000)
                               for (lane, part, source), us in row["parts"].items()])
                for name, row in self.count.items() if row["sizes"]}
