"""Replay a fixed program whose callers supply resource and data dependencies."""


from pi_overlap import finish_transfer


def run_program(jobs, pi_price, *, origin=0, pi_free=0, sd_price=None, sd_free=0,
                intervals=None, pi_probe=None, copying=()):
    """Run an already ordered graph in microseconds, with one lane per resource.

    Consecutive polled PI commands may be counted in a single job when no
    downstream consumer can observe their intermediate completions.
    Their byte counts and command starts remain distinct in the ledger.
    An optional probe returns (idle, copying) service per command. Copy
    intervals are absolute, sorted, nonoverlapping and known to the caller.
    """
    end, begun = {}, {}
    free = dict(CPU=origin, RSP=origin, PI=max(origin, pi_free), SD=max(origin, sd_free), fence=origin)
    work = dict(CPU=0., RSP=0., PI=0., SD=0.)
    transfers = []
    for job in jobs:
        name, lane = job["id"], job["resource"]
        if name in end:
            raise ValueError(f"duplicate program job {name}")
        ready = max((end[key] for key in job.get("after", ())), default=origin)
        issued = max((begun[key] for key in job.get("after_start", ())), default=origin)
        start = begun[name] = max(free[lane], ready, issued, origin + job.get("ready_us", 0))
        if lane == "PI":
            count, size = job["starts"], job["bytes"]
            if type(count) is not int or count < 1 or size <= 0 or size % count:
                raise ValueError(f"invalid PI command counts for {name}")
            price = pi_price(job["pi_class"])
            duration = size / price.rate_MBps + count * price.fixed_us
            measured = pi_probe(job, size // count) if pi_probe else None
            if measured is None:
                work[lane] += duration
                finish = start + duration + (count - 1) * price.handover_us
                occupancy = duration / count
                for command in range(count):
                    lo = start + command * (occupancy + price.handover_us)
                    hi = lo + occupancy
                    transfers.append((lo, hi, hi + price.handover_us))
            else:
                lo = start
                for _ in range(count):
                    finish = finish_transfer(lo, *measured, copying)
                    work[lane] += finish-lo
                    transfers.append((lo, finish, finish + price.handover_us))
                    lo = finish + price.handover_us
            free[lane] = finish + price.handover_us
        elif lane == "SD":
            price = sd_price(job["sd_class"])
            starts = job["starts"]
            if "join_after" in job:
                previous = end[job["join_after"]]
                posted = end[job["posted"]]
                if start == previous and posted < previous - job["join_lead_us"]:
                    starts = 0
            duration = job["bytes"] / price.rate_MBps + starts * price.fixed_us
            duration += job.get("jumps", 0) * price.jump_us
            work[lane] += duration
            finish = free[lane] = start + duration
        elif lane == "fence":
            finish = start
        else:
            duration = job["work_us"]
            if duration < 0:
                raise ValueError(f"negative program work for {name}")
            work[lane] += duration
            finish = free[lane] = start + duration
        if intervals is not None and lane != "fence":
            intervals.append((lane, start, free[lane]))
        end[name] = finish
    return max(end.values(), default=origin), work, transfers
