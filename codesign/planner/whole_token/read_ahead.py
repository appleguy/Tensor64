"""Online spare-card admission from a first-token description.

The caller supplies only observed completions and the jobs currently in flight.
Time is integer nanoseconds. Rates used to certify a window are physical upper
rates. Prices used to admit a read are upper costs for that command and return.
"""
from collections import defaultdict
from graphlib import TopologicalSorter


def remaining_before(jobs, deadline, started, serial_rates):
    """Bound the remaining time to a graph event using mandatory predecessors."""
    graph = {row["id"]: row for row in jobs}
    if deadline not in graph or deadline in started:
        return 0
    relevant = {}
    pending = [deadline]
    while pending:
        name = pending.pop()
        if name in relevant or name in started:
            continue
        parents = graph[name].get("after", ())
        relevant[name] = [p for p in parents if p not in started]
        pending.extend(relevant[name])
    finishes = {}
    service = defaultdict(int)
    for name in TopologicalSorter(relevant).static_order():
        row = graph[name]
        lane = row["resource"]
        work = 0
        if name != deadline and lane != "SD":
            work = row.get("minimum_ns", 0)
            if row.get("serial_bytes") and lane in serial_rates:
                work = max(work, row["serial_bytes"] * 1000 // serial_rates[lane])
            if lane in serial_rates:
                service[lane] += work
        finishes[name] = work + max((finishes[p] for p in relevant[name]), default=0)
    return max(finishes[deadline], *service.values(), 0)


class ReadAhead:
    """Fill certain-use spans, in declared priority order, from their suffixes.

    A span's owner must exclusively reserve its destination from reservation
    readiness until the last required use. The other end of each span belongs
    to the existing demand path. Its live prefix is passed in sectors per span.
    """
    def __init__(self, description, prices):
        self.jobs = description["jobs"]
        self.spans = [dict(row) for row in description.get("certain_reads", ())]
        self.reservations = description.get("cart_reservations", ())
        self.serial_rates = description.get("serial_upper_MBps", {})
        self.prices = prices
        self.sector = prices["sector_bytes"]
        self.suffix = {}
        for read in self.spans:
            if (read["id"] in self.suffix or read["bytes"] <= 0
                    or any(read[key] % self.sector for key in ("bytes", "source", "destination"))):
                raise ValueError("invalid aligned certain-use span")
            self.suffix[read["id"]] = read["bytes"] // self.sector
        self.pending = None

    def _reserved(self, read, observed):
        lo, hi = read["destination"], read["destination"] + read["bytes"]
        owners = [row for row in self.reservations
                  if row["base"] < hi and lo < row["base"] + row["bytes"]]
        return (len(owners) == 1 and owners[0]["owner"] == read["id"]
                and owners[0]["base"] <= lo and hi <= owners[0]["base"]+owners[0]["bytes"]
                and owners[0]["through"] == read["last_use"] and read["last_use"] not in observed
                and (owners[0].get("after") is None or owners[0]["after"] in observed))

    def choose(self, *, deadline, started, observed, prefix, card_idle, demand_pending,
               free_credits, cold_first, fixed_window_ns=None, shorten=False):
        """Return one proposal. The caller commits only after posting succeeds."""
        if (not cold_first or not card_idle or demand_pending or free_credits < 1
                or self.pending):
            return None
        observed = set(observed)
        window = remaining_before(self.jobs, deadline, set(started) | observed,
                                  self.serial_rates)
        if fixed_window_ns is not None:
            window = min(window, fixed_window_ns)
        price = self.prices
        overhead = price["post_ns"] + price["start_ns"] + price["jump_ns"]
        restart = price["restart_ns"]
        capacity = (window-overhead-restart) // price["sector_ns"]
        if capacity <= 0:
            return None
        for read in self.spans:
            name = read["id"]
            lo, hi = prefix.get(name,0), self.suffix[name]
            if lo >= hi or not self._reserved(read, observed):
                continue
            sectors = min(hi-lo, price["max_sectors"])
            if shorten:
                sectors = min(sectors, capacity)
            if sectors > capacity:
                continue
            offset = hi-sectors
            return dict(id=name,offset=offset,sectors=sectors,
                        source=read["source"]+offset*self.sector,
                        destination=read["destination"]+offset*self.sector,
                        service_ns=overhead+sectors*price["sector_ns"],
                        reserve_ns=overhead+sectors*price["sector_ns"]+restart)
        return None

    def posted(self, read):
        if self.pending or self.suffix[read["id"]] != read["offset"]+read["sectors"]:
            raise ValueError("stale suffix proposal")
        self.pending = read

    def completed(self):
        if self.pending is None:
            raise ValueError("no in-flight read-ahead")
        self.suffix[self.pending["id"]] = self.pending["offset"]
        self.pending = None

    def prefix_limit(self, name):
        """Demand prefix may not cross this sector, including an in-flight suffix."""
        if self.pending and self.pending["id"] == name:
            return self.pending["offset"]
        return self.suffix[name]
