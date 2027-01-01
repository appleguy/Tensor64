"""CPU and RSP work and slack in the analytical replay, in microseconds."""

import itertools
from math import inf

from geometry import PlacementError

LANES = ("CPU", "RSP")
BINS_MS = (0.05, 0.25, 1, 5, 20)
# Ignore floating point seams below one picosecond.
EPS = 1e-6


def stretches(intervals, begin, end):
    """Return merged busy intervals and their complement inside the cut."""
    busy, idle = [], []
    cursor = begin
    for lo, hi in sorted(intervals):
        lo, hi = max(lo, begin), min(hi, end)
        if hi - lo <= EPS:
            continue
        if busy and lo <= cursor + EPS:
            busy[-1] = busy[-1][0], max(cursor, hi)
        else:
            if lo - cursor > EPS:
                idle.append((cursor, lo))
            busy.append((lo, hi))
        cursor = busy[-1][1]
    if end - cursor > EPS:
        idle.append((cursor, end))
    return busy, idle


def summary(intervals):
    lengths = [(hi-lo)/1000 for lo, hi in intervals]
    counts = [0] * (len(BINS_MS) + 1)
    for length in lengths:
        counts[sum(length + EPS/1000 >= bound for bound in BINS_MS)] += 1
    return dict(count=len(lengths), total_ms=sum(lengths), longest_ms=max(lengths, default=0.),
                histogram=counts)


def describe(lanes, begin, end):
    return {lane.lower(): dict(zip(("busy", "idle"), map(summary, stretches(rows, begin, end))))
            for lane, rows in lanes.items()}


def processor_idle(rows, waits, programs, begin, end):
    """Split one processor's idle time by what the next packet waited for.

    waits holds (start, end, cause) for packets no processor could start.
    Idle time outside them is spent waiting for the other processor's work,
    or inside an ordered program, which carries its own dependencies.
    """
    _, idle = stretches(rows, begin, end)
    causes = dict.fromkeys(("choice not known", "data not arrived", "inside a program",
                            "other processor"), 0.)
    # Waits do not overlap: each begins after the one before it has ended.
    marked = sorted([*waits, *((lo, hi, "inside a program") for lo, hi in programs)])
    at = 0
    for lo, hi in idle:
        left = hi - lo
        while at < len(marked) and marked[at][1] <= lo:
            at += 1
        for a, b, cause in itertools.islice(marked, at, None):
            if a >= hi:
                break
            part = min(hi, b) - max(lo, a)
            causes[cause] += part / 1000
            left -= part
        causes["other processor"] += max(0., left) / 1000
    return causes


CARD_CAUSES = ("read ready", "no free space", "address not known", "nothing left to read")


def card_idle(reads, busy, begin, end):
    """Split the card's idle time by what the reads still to come were waiting for.

    Each read gives name, known (its address is decided), space (its landing is
    free), start and end, in microseconds. Any idle time as "read ready" is a
    fault of the plan: some later read could have used the card.
    """
    _, idle = stretches(busy, begin, end)
    todo = sorted((row for row in reads if row["end"] > row["start"] + EPS),
                  key=lambda row: row["start"])
    causes = {cause: [] for cause in CARD_CAUSES}
    held = {}
    at = 0
    for lo, hi in idle:
        while at < len(todo) and todo[at]["start"] < lo - EPS:
            at += 1
        later = [row for row in todo[at:] if row["start"] >= hi - EPS]
        known = min((row["known"] for row in later), default=inf)
        first = min(later, key=lambda row: max(row["known"], row["space"]), default=None)
        ready = inf if first is None else max(first["known"], first["space"])
        decided = max(lo, min(hi, known))
        usable = max(decided, min(hi, ready))
        before = "address not known" if later else "nothing left to read"
        for cause, a, b in ((before, lo, decided), ("no free space", decided, usable),
                            ("read ready", usable, hi)):
            if b - a > EPS:
                causes[cause].append((a, b))
        if hi - usable > EPS:
            held[first["name"]] = held.get(first["name"], 0.) + (hi - usable) / 1000
    longest = sorted(held.items(), key=lambda item: (-item[1], str(item[0])))[:10]
    return dict(idle=summary(idle), causes={key: summary(rows) for key, rows in causes.items()},
                longest_ready_ms=longest)


def program_reads(jobs, edges, origin, read_ahead=None):
    """Describe a fixed program's card reads for card_idle.

    A job may name the jobs that decide its address (known_after) and that free
    its landing (space_after). A certain span of the read-ahead description is known
    from the start and free once its cartridge reservation begins.
    Otherwise a read counts as known and placed only once all it waits for is done,
    so a missing description never creates a fault.
    """
    spans = {row["id"] for row in (read_ahead or {}).get("certain_reads", ())}
    leases = {row["owner"]: row.get("after") for row in (read_ahead or {}).get("cart_reservations", ())}

    def done(keys):
        return max((edges[key][1] for key in keys), default=origin)

    rows = []
    for job in jobs:
        if job["resource"] != "SD" or job["id"] not in edges:
            continue
        start, finish = edges[job["id"]]
        waits = max(done((*job.get("after", ()), *job.get("post_after", ()))),
                    max((edges[key][0] for key in job.get("after_start", ())), default=origin),
                    *(edges[key][1] + lag for key, lag in job.get("after_delay", {}).items()),
                    *(edges[key][0] + lag for key, lag in job.get("after_start_delay", {}).items()),
                    origin + job.get("ready_us", 0))
        span = job.get("certain_read")
        certain = span in spans
        lease = leases.get(span)
        known = done(job["known_after"]) if "known_after" in job else origin if certain else waits
        space = (done(job["space_after"]) if "space_after" in job
                 else done(() if lease is None else (lease,)) if certain else waits)
        rows.append(dict(name=job["id"], known=min(known, start), space=min(space, start),
                         start=start, end=finish))
    return rows


def piece_count(tokens):
    return sum(unit["idle"]["count"] for token in tokens for unit in token.values())


class ReservationNeedsStart(PlacementError):
    def __init__(self, job):
        self.job = job
        _, delay, _, name, lane, _ = job
        super().__init__(f"reservation {name}: {lane} cannot start within {delay/1000:g} ms")


class ReservedWork:
    """Put one independent, nonpreemptive job per lane in each held window."""

    def __init__(self, reservations, epochs, at_start):
        self.jobs = []
        self.placed = []
        self.release = {}
        self.at_start = at_start
        for row, windows in reservations:
            for lo, hi in windows:
                active = [index for index, epoch in enumerate(epochs) if lo <= epoch < hi]
                for lane in LANES:
                    duration = row.get(lane.lower() + "_ms", 0) * 1000
                    if duration and active:
                        delay = row.get("max_delay_ms", inf) * 1000
                        self.jobs.append((active[0], delay, active[-1], row["name"], lane, duration))

    def place(self, job, token, lanes, start):
        _, _, _, name, lane, duration = job
        finish = start + duration
        lanes[lane].append((start, finish))
        self.placed.append(dict(name=name, unit=lane, token=token, start_us=start, end_us=finish))
        return finish

    def start_token(self, token, lanes, begin):
        head = dict.fromkeys(LANES, begin)
        for job in sorted(self.at_start):
            first, delay, _, name, lane, _ = job
            if first == token:
                if head[lane] > begin + delay + EPS:
                    raise PlacementError(f"reservation {name}: overlapping {lane} start deadlines")
                head[lane] = self.place(job, token, lanes, head[lane])
                self.jobs.remove(job)
        return max(head.values())

    def finish_token(self, token, lanes, begin, end):
        cut = end
        remaining = []
        lane_tail = dict.fromkeys(LANES, end)
        for first, delay, last, name, lane, duration in sorted(self.jobs):
            key = (first, delay, last, name, lane, duration)
            if token < first:
                remaining.append(key)
                continue
            release = self.release[key] = self.release.get(key, begin)
            deadline = release + delay
            _, gaps = stretches(lanes[lane], begin, end)
            start = next((lo for lo, hi in gaps
                          if lo <= deadline + EPS and hi-lo >= duration - EPS), None)
            if start is None and token < last and end <= deadline + EPS:
                remaining.append(key)
                continue
            if start is None:
                start = lane_tail[lane]
                lane_tail[lane] = start + duration
            if start > deadline + EPS:
                raise ReservationNeedsStart(key)
            finish = self.place(key, token, lanes, start)
            cut = max(cut, finish)
        self.jobs = remaining
        return cut
