"""CPU and RSP work and slack in the analytical replay, in microseconds."""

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
