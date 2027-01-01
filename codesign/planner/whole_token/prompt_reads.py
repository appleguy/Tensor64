"""First-token replay adapter for the spare-card admission rule."""

from geometry import PlacementError
from read_ahead import ReadAhead


def prompt_read_options(description):
    """Read the linked, certain-use spans supplied by the model layers."""
    layers = description.get("read_ahead_layers", ())
    spans = list(description.get("certain_reads", ()))
    owners = list(description.get("cart_reservations", ()))
    for layer in layers:
        spans.extend(layer.get("certain_reads", ()))
        owners.extend(layer.get("cart_reservations", ()))
    return dict(certain_reads=spans, cart_reservations=owners,
                **description.get("prompt_read_ahead", {}))


class PromptReads:
    def __init__(self, jobs, options, receipt):
        # The post event depends on *completion* prerequisites only. An
        # after-start edge does not promise that the predecessor's work is owed.
        graph = [dict(job, after=tuple(dict.fromkeys(
            (*job.get("after", ()), *job.get("post_after", ()),
             *job.get("after_delay", {}))))) for job in jobs]
        named = {row["id"]: row for row in graph}
        named.update((row["id"], row) for row in options.get("window_jobs", ()))
        if any(row["last_use"] not in named for row in options["certain_reads"]):
            raise ValueError("read-ahead use must name a prompt job")
        self.policy = ReadAhead(dict(options, jobs=list(named.values())), options["prices"])
        self.sector = self.policy.sector
        self.spans = {row["id"]: row for row in self.policy.spans}
        # Only linked, preloaded bytes are initially resident, never a demand
        # inferred from a prior run or from future rows in this program.
        self.prefix = {key: row.get("resident_sectors", 0)
                       for key, row in self.spans.items()}
        if any(type(n) is not int or not 0 <= n <= self.policy.suffix[key]
               for key, n in self.prefix.items()):
            raise ValueError("invalid initially resident prefix")
        self.prefix_at = {key: float("-inf") for key in self.prefix}
        self.suffix_at = dict.fromkeys(self.prefix, float("-inf"))
        self.receipt = receipt
        self.charged_cpu = []
        self.cpu_windows = []
        self.shorten = options.get("shorten", False)
        self.credits = options.get("free_credits", 0)
        self.demands = {row["id"]: row for row in jobs if row["resource"] == "SD"}
        for row in self.demands.values():
            address = row.get("cart_address")
            if address is None:
                raise PlacementError(f"unknown SD destination for {row['id']}")
            for span in self.spans.values():
                lo, hi = span["destination"], span["destination"]+span["bytes"]
                if address < hi and lo < address+row["bytes"] and row.get("certain_read") != span["id"]:
                    raise PlacementError(f"{row['id']} aliases read-ahead destination {span['id']}")
        self.poll_guards = {row["id"]: row["read_ahead_until"] for row in jobs
                            if "read_ahead_until" in row}

    def pending_demand(self, observed, started, now, origin):
        for row in self.demands.values():
            complete = (*row.get("after", ()), *row.get("post_after", ()))
            if (origin + row.get("ready_us", 0) <= now
                    and observed.keys() >= set(complete)
                    and started.keys() >= set(row.get("after_start", ()))
                    and all(observed.get(key, float("inf")) + lag <= now
                            for key, lag in row.get("after_delay", {}).items())
                    and all(started.get(key, float("inf")) + lag <= now
                            for key, lag in row.get("after_start_delay", {}).items())):
                return True
        return False

    def cpu_start(self, start, duration):
        for lo, hi in self.charged_cpu:
            if start < hi and lo < start+duration:
                start = hi
        return start

    def offer(self, job, posted, card_free, begun, end, origin):
        """Use only named live polls before this demand's post."""
        polls = sorted((end[key], key) for key in job.get("read_ahead_polls", ()))
        idle_poll = job.get("read_ahead_on_idle")
        if idle_poll is not None:
            polls = sorted({*polls, (max(card_free,end[idle_poll]), idle_poll)})
        if not polls:
            return []
        reads = []
        restart = self.policy.prices["restart_ns"] / 1000
        for now, poll in polls:
            if now < card_free or now >= posted:
                continue
            begin = now + self.policy.prices["post_ns"] / 1000
            if any(now < hi and lo < begin for lo, hi in self.cpu_windows):
                continue
            observed = {key: hi for key, hi in end.items() if hi <= now}
            started = {key: lo for key, lo in begun.items() if lo <= now}
            if self.pending_demand(observed, started, now, origin):
                continue
            prefix = {key: n for key, n in self.prefix.items()
                      if self.prefix_at[key] <= now}
            # Before an earlier prefix settles, wait. Running the live prefix
            # backwards would make unknown sectors eligible to read twice.
            if len(prefix) != len(self.prefix):
                continue
            deadline = self.poll_guards.get(poll, job["id"])
            read = self.policy.choose(deadline=deadline, started=started,
                                      observed=observed, prefix=prefix, card_idle=True,
                                      demand_pending=False, free_credits=self.credits,
                                      cold_first=True, shorten=self.shorten)
            if read is None:
                continue
            card_free = now + read["service_ns"] / 1000
            if card_free + restart > posted + 1e-6:
                raise PlacementError(f"read-ahead exceeds the post window of {job['id']}")
            self.policy.posted(read)
            self.policy.completed()  # next decision is at or after card_free
            self.suffix_at[read["id"]] = card_free
            reads.append((begin, card_free, read["source"]//self.sector, read["sectors"]))
            self.charged_cpu.append((now, begin))
            self.receipt["commands"].append(dict(
                read, offer_us=now, start_us=begin, end_us=card_free,
                following=job["id"], demand_delay_us=max(0., card_free + restart - posted)))
        return reads

    def demand(self, job):
        """Clip a prefix command at the suffix; its consumers still see its fence."""
        self.demands.pop(job["id"])
        name = job.get("certain_read")
        if name not in self.spans:
            return job
        span = self.spans[name]
        offset = job["read_offset"]
        count, extra = divmod(job["bytes"], self.sector)
        sector = job.get("sector", job.get("card_sector"))
        if (extra or not 0 <= offset < offset+count <= span["bytes"] // self.sector
                or job.get("cart_address") != span["destination"] + offset*self.sector
                or sector != span["source"] // self.sector + offset):
            raise ValueError(f"invalid certain-use demand {job['id']}")
        if offset > self.prefix[name] and offset < self.policy.prefix_limit(name):
            raise ValueError(f"noncontiguous certain-use demand {job['id']}")
        keep = max(0, min(offset+count, self.policy.prefix_limit(name))-offset)
        self.prefix[name] = max(self.prefix[name], offset+keep)
        self.receipt["demand_sectors_saved"] += count-keep
        return dict(job, bytes=keep*self.sector)


def run_options(description, override=None):
    if override is None:
        override = description.get("read_ahead", False)
    if not override:
        return None
    options = prompt_read_options(description)
    if not options["certain_reads"]:
        return None
    if override is not True:
        by_id = {row["id"]: row for row in options["certain_reads"]}
        if not set(override) <= set(by_id) or len(override) != len(set(override)):
            raise ValueError("read-ahead order must name distinct linked spans")
        options["certain_reads"] = [by_id[name] for name in override]
    return options
