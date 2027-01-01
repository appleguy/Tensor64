"""First-token replay adapter for the spare-card admission rule."""

from math import isfinite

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


def place_visits(jobs, options):
    """Turn described guest visits into CPU jobs and attach launch dependencies."""
    positions = {job["id"]: (i, job["resource"]) for i, job in enumerate(jobs)}
    before = {}
    under = {}
    inherited = {}
    launches = [job for job in jobs if job["resource"] == "RSP"]
    next_launch = {a["id"]: b["id"] for a, b in zip(launches, launches[1:])}
    former_launch = {b["id"]: a["id"] for a, b in zip(launches, launches[1:])}
    for i, job in enumerate(jobs):
        visit = job.get("read_ahead_visit")
        if visit is None:
            continue
        name = job["id"]
        if job["resource"] != "fence" or "work_us" in job:
            raise ValueError(f"read-ahead visit {name} must be an unpriced fence")
        lane_price = options.get("visit_prices_us", {}).get(visit.get("price"))
        if lane_price is None or any(type(lane_price.get(state)) not in (int, float)
                                     or not isfinite(lane_price[state]) or lane_price[state] < 0
                                     for state in ("idle", "busy")):
            raise ValueError(f"read-ahead visit {name} lacks valid idle/busy prices")
        launch = visit.get("before_launch")
        running = visit.get("under_job")
        if (launch is None) == (running is None):
            raise ValueError(f"read-ahead visit {name} needs one launch placement")
        if launch is not None:
            if launch not in positions or positions[launch][1] != "RSP" or positions[launch][0] <= i:
                raise ValueError(f"read-ahead visit {name} must precede RSP launch {launch}")
            before.setdefault(launch, []).append(name)
            inherited[name] = jobs[positions[launch][0]]
            previous = former_launch.get(launch)
            if previous is not None and positions[previous][0] >= i:
                raise ValueError(f"read-ahead visit {name} precedes the previous RSP job")
        else:
            if running not in positions or positions[running][1] != "RSP" or positions[running][0] >= i:
                raise ValueError(f"read-ahead visit {name} must follow RSP launch {running}")
            under[name] = running
            following = next_launch.get(running)
            if following is not None:
                if positions[following][0] <= i:
                    raise ValueError(f"read-ahead visit {name} follows the next RSP launch")
                before.setdefault(following, []).append(name)
    placed = []
    for job in jobs:
        name = job["id"]
        if name in before:
            job = dict(job, after=(*job.get("after", ()), *before[name]))
        if "read_ahead_visit" in job:
            job = dict(job, resource="CPU", work_us=0)
            if name in inherited:
                launch = inherited[name]
                for field in ("after", "post_after", "after_start"):
                    depends = (*job.get(field, ()), *(key for key in launch.get(field, ()) if key != name))
                    if any(positions[key][0] >= positions[name][0] for key in depends):
                        raise ValueError(f"read-ahead visit {name} precedes a launch prerequisite")
                    job[field] = tuple(dict.fromkeys(depends))
                for field in ("after_delay", "after_start_delay"):
                    delayed = {key: delay for key, delay in launch.get(field, {}).items() if key != name}
                    for key, delay in job.get(field, {}).items():
                        delayed[key] = max(delay, delayed.get(key, 0))
                    if any(positions[key][0] >= positions[name][0] for key in delayed):
                        raise ValueError(f"read-ahead visit {name} precedes a launch prerequisite")
                    job[field] = delayed
                prior = former_launch.get(launch["id"])
                if prior is not None and prior not in job["after"]:
                    job["after"] += (prior,)
                job["ready_us"] = max(job.get("ready_us", 0), launch.get("ready_us", 0))
            if name in under:
                job["after_start"] = (*job.get("after_start", ()), under[name])
        placed.append(job)
    return placed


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
        self.visit_prices = options.get("visit_prices_us", {})
        self.visits = {row["id"] for row in jobs if "read_ahead_visit" in row}
        if self.visits:
            self.receipt["visits"] = []
        self.posted_until = float("-inf")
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

    def visit(self, job, now, card_free, begun, end, origin):
        """Charge the call at the guest CPU site, whether or not it posts."""
        spec = job["read_ahead_visit"]
        price = self.visit_prices[spec["price"]]
        state = "busy" if now < card_free else "idle"
        checked = now + price[state]
        observed = {key: hi for key, hi in end.items() if hi <= checked}
        started = {key: lo for key, lo in begun.items() if lo <= checked}
        deadline = spec.get("deadline")
        read = None
        if (deadline is not None and checked >= card_free
                and all(at <= checked for at in self.prefix_at.values())):
            demand = self.pending_demand(observed, started, checked, origin)
            read = self.policy.choose(deadline=deadline, started=started, observed=observed,
                                      prefix=self.prefix, card_idle=True, demand_pending=demand,
                                      free_credits=self.credits, cold_first=True, shorten=self.shorten)
        finish = checked
        if read is not None:
            finish = checked + self.policy.prices["post_ns"] / 1000
            done = checked + read["service_ns"] / 1000
            self.policy.posted(read)
            self.policy.completed()  # availability remains fenced by the actual service end
            self.suffix_at[read["id"]] = done
            self.posted_until = done + self.policy.prices["restart_ns"] / 1000
            self.receipt["commands"].append(dict(read, offer_us=checked, start_us=finish, end_us=done,
                                                 following=deadline, demand_delay_us=0.))
        self.receipt["visits"].append(dict(id=job["id"], state=state, start_us=now,
                                           end_us=finish, posted=read is not None))
        return finish, read

    def offer(self, job, posted, card_free, begun, end, origin):
        """Use only named live polls before this demand's post."""
        polls = sorted((end[key], key) for key in job.get("read_ahead_polls", ())
                       if key not in self.visits)
        idle_poll = job.get("read_ahead_on_idle")
        if idle_poll is not None and idle_poll not in self.visits:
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
