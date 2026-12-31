"""Replay a fixed program whose callers supply resource and data dependencies."""


from pi_overlap import finish_transfer, probe_times
from stream import joins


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
    previous_sd = None
    copy_windows = {}
    pi_windows = {}
    for job in jobs:
        name, lane = job["id"], job["resource"]
        if name in end:
            raise ValueError(f"duplicate program job {name}")
        ready = max((end[key] for key in job.get("after", ())), default=origin)
        issued = max((begun[key] for key in job.get("after_start", ())), default=origin)
        posted = max(ready, issued, origin + job.get("ready_us", 0),
                     *(end[key] for key in job.get("post_after", ())))
        start = begun[name] = max(free[lane], posted)
        if lane == "PI":
            count, size = job["starts"], job["bytes"]
            if type(count) is not int or count < 1 or size <= 0 or size % count:
                raise ValueError(f"invalid PI command counts for {name}")
            price = pi_price(job["pi_class"])
            duration = size / price.rate_MBps + count * price.fixed_us
            measured = pi_probe(job, size // count) if pi_probe else None
            active_copying = copying
            if "overlap_samples" in job:
                if pi_probe is not None:
                    raise ValueError("PI job has two contention adapters")
                measured = probe_times(job["overlap_samples"], size // count)
                windows = sorted(span for source in job["copying_from"] for span in copy_windows[source])
                active_copying = []
                for lo, hi in windows:
                    if active_copying and lo <= active_copying[-1][1]:
                        active_copying[-1] = active_copying[-1][0], max(hi,active_copying[-1][1])
                    else:
                        active_copying.append((lo,hi))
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
                    finish = finish_transfer(lo, *measured, active_copying)
                    work[lane] += finish-lo
                    transfers.append((lo, finish, finish + price.handover_us))
                    lo = finish + price.handover_us
            free[lane] = finish + price.handover_us
            if "cart_address" in job:
                pi_windows[name] = (job["cart_address"], size, transfers[-count:])
        elif lane == "SD":
            price = sd_price(job["sd_class"])
            if "sd_policy" in job:
                duration = job["bytes"] / price.rate_MBps
                sector, count = job["sector"], job["bytes"] // 512
                if type(sector) is not int or sector < 0 or not count or job["bytes"] % 512:
                    raise ValueError("card job requires a nonnegative sector and full sectors")
                policy = job["sd_policy"]
                if not previous_sd:
                    duration += price.fixed_us
                else:
                    expected, previous_count, can_join = previous_sd
                    if not (can_join and joins(expected, previous_count, sector, count, posted,
                                               start, policy["join_lead_us"])):
                        gap = abs(sector - expected)
                        duration += price.fixed_us
                        if gap:
                            duration += (policy["short_skip_us"] if gap <= policy["short_skip_sectors"]
                                         else price.jump_us)
                previous_sd = sector+count, count, job.get("can_join_next", True)
            else:
                previous_sd = None
                starts = job["starts"]
                if "join_after" in job:
                    previous = end[job["join_after"]]
                    posted = end[job["posted"]]
                    if start == previous and posted < previous - job["join_lead_us"]:
                        starts = 0
                duration = job["bytes"] / price.rate_MBps + starts * price.fixed_us
                duration += job.get("jumps", 0) * price.jump_us
            if "bank_samples" in job:
                payload_start = start + duration - job["bytes"] / price.rate_MBps
                finish = complete_payload(job, payload_start, pi_windows)
            else:
                finish = start + duration
            free[lane] = finish
            work[lane] += finish - start
        elif lane == "fence":
            finish = start
        else:
            duration = job["work_us"]
            if duration < 0:
                raise ValueError(f"negative program work for {name}")
            work[lane] += duration
            finish = free[lane] = start + duration
        if "copy_spans" in job:
            spans = job["copy_spans"]
            if lane != "RSP" or any(not 0 <= lo < hi <= job["work_us"] for lo,hi in spans):
                raise ValueError(f"invalid RSP copy spans for {name}")
            copy_windows[name] = [(start+lo,start+hi) for lo,hi in spans]
        if intervals is not None and lane != "fence":
            intervals.append((lane, start, free[lane]))
        end[name] = finish
    return max(end.values(), default=origin), work, transfers


def complete_payload(job, start, pi_windows):
    """Use the paired sector periods during PI payloads, excluding SD setup."""
    idle, same, other = job["bank_samples"]
    mask = job["bank_mask"]
    address = job["cart_address"]
    bank = address & mask
    if bank != ((address + job["bytes"] - 1) & mask):
        raise ValueError("split SD payloads at cartridge bank boundaries")
    spans = []
    for name in job["bank_pi_from"]:
        source, size, transfers = pi_windows[name]
        if (source & mask) != ((source + size - 1) & mask):
            raise ValueError("split PI payloads at cartridge bank boundaries")
        if len(transfers) != 1:
            raise ValueError("bank contention needs an address per PI command")
        spans.extend((lo, hi, same if (source & mask) == bank else other)
                     for lo, hi, _ in transfers)
    remaining = job["bytes"] / 512
    cursor = start
    for lo, hi, period in sorted(spans):
        if hi <= cursor:
            continue
        gap = max(0., lo - cursor)
        if gap / idle >= remaining:
            return cursor + remaining * idle
        remaining -= gap / idle
        cursor += gap
        active = hi - cursor
        if active / period >= remaining:
            return cursor + remaining * period
        remaining -= active / period
        cursor = hi
    return cursor + remaining * idle
