"""Replay a fixed program whose callers supply resource and data dependencies."""


from math import isfinite

from geometry import PlacementError

from pi_overlap import finish_transfer, probe_times
from prices import card_jump_us
from stream import joins


def job_work_us(job):
    return job["work_us"] + job.get("layout_service_us", 0)


def run_program(jobs, pi_price, *, origin=0, pi_free=0, sd_price=None, sd_free=0,
                intervals=None, pi_probe=None, copying=(), edges=None,
                read_ahead=None, read_receipt=None):
    """Run an already ordered graph in microseconds, with one lane per resource.

    Consecutive polled PI commands may be counted in a single job when no
    downstream consumer can observe their intermediate completions.
    Their byte counts and command starts remain distinct in the ledger.
    An optional probe returns (idle, copying) service per command. Copy
    intervals are absolute, sorted, nonoverlapping and known to the caller.
    """
    end, begun = {}, {}
    free = dict(CPU=origin, RSP=origin, PI=max(origin, pi_free), SD=max(origin, sd_free), SP=origin, fence=origin)
    work = dict(CPU=0., RSP=0., PI=0., SD=0.)
    transfers = []
    previous_sd = None
    copy_windows = {}
    pi_windows = {}
    prefetch = None
    if read_ahead is not None:
        from prompt_reads import PromptReads, place_visits
        if read_receipt is None:
            read_receipt = {}
        read_receipt.update(commands=[], demand_sectors_saved=0)
        jobs = place_visits(jobs, read_ahead)
        prefetch = PromptReads(jobs, read_ahead, read_receipt)
    for job in jobs:
        name, lane = job["id"], job["resource"]
        if name in end:
            raise ValueError(f"duplicate program job {name}")
        ready = max((end[key] for key in job.get("after", ())), default=origin)
        issued = max((begun[key] for key in job.get("after_start", ())), default=origin)
        for field, clock in (("after_delay", end), ("after_start_delay", begun)):
            for predecessor, delay in job.get(field, {}).items():
                if type(delay) not in (int, float) or not isfinite(delay) or delay < 0:
                    raise ValueError(f"invalid observation delay for {name}")
                ready = max(ready, clock[predecessor] + delay)
        posted = max(ready, issued, origin + job.get("ready_us", 0),
                     *(end[key] for key in job.get("post_after", ())))
        if lane == "SD" and prefetch is not None:
            if posted < prefetch.posted_until - 1e-6:
                raise PlacementError(f"read-ahead visit exceeded the demand window of {name}")
            extra_reads = prefetch.offer(job, posted, free[lane], begun, end, origin)
            for lo, hi, _, _ in extra_reads:
                work[lane] += hi-lo
                if intervals is not None:
                    intervals.append((lane, lo, hi))
            if extra_reads:
                _, free[lane], sector, count = extra_reads[-1]
                previous_sd = (sector+count, count, False)
            job = prefetch.demand(job)
            if job["bytes"] == 0:
                available = prefetch.suffix_at[job["certain_read"]]
                end[name] = begun[name] = max(ready, issued, available)
                if edges is not None:
                    edges[name] = (end[name], end[name])
                continue
        start = max(free[lane], posted)
        if lane == "CPU" and prefetch is not None:
            start = prefetch.cpu_start(start, job_work_us(job))
        begun[name] = start
        if lane == "PI":
            count, size = job["starts"], job["bytes"]
            if type(count) is not int or count < 1 or size <= 0 or size % count:
                raise ValueError(f"invalid PI command counts for {name}")
            price = pi_price(job["pi_class"])
            extra = job.get("pi_extra_us", 0)
            if type(extra) not in (int, float) or not isfinite(extra) or extra < 0:
                raise ValueError(f"invalid PI overlap service for {name}")
            if extra and (count != 1 or pi_probe is not None or "overlap_samples" in job):
                raise ValueError(f"PI overlap charge must apply to one priced command for {name}")
            layout_service = job.get("layout_service_us", 0)
            duration = size / price.rate_MBps + count * price.fixed_us + extra + layout_service
            if duration < 0:
                raise ValueError(f"layout credit exceeds PI service for {name}")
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
                idle, concurrent = (cost + layout_service / count for cost in measured)
                for _ in range(count):
                    finish = finish_transfer(lo, idle, concurrent, active_copying)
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
                            short = policy["short_skip_us"] if gap <= policy["short_skip_sectors"] else None
                            duration += card_jump_us(price, 1, override=short)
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
                duration += card_jump_us(price, job.get("jumps", 0))
            if "bank_samples" in job:
                payload_start = start + duration - job["bytes"] / price.rate_MBps
                finish = complete_payload(job, payload_start, pi_windows)
            else:
                finish = start + duration
            free[lane] = finish
            work[lane] += finish - start
        elif prefetch is not None and "read_ahead_visit" in job:
            finish, extra = prefetch.visit(job, start, free["SD"], begun, end, origin)
            free[lane] = finish
            work[lane] += finish-start
            if extra is not None:
                done = prefetch.suffix_at[extra["id"]]
                work["SD"] += done-finish
                free["SD"] = done
                previous_sd = (extra["source"]//prefetch.sector+extra["sectors"], extra["sectors"], False)
                if intervals is not None:
                    intervals.append(("SD", finish, done))
        elif lane == "fence":
            finish = start
        else:
            duration = job_work_us(job)
            if duration < 0:
                raise ValueError(f"negative program work for {name}")
            work[lane] = work.get(lane, 0.) + duration
            finish = free[lane] = start + duration
        if "copy_spans" in job:
            spans = job["copy_spans"]
            if lane != "RSP" or any(not 0 <= lo < hi <= duration for lo,hi in spans):
                raise ValueError(f"invalid RSP copy spans for {name}")
            copy_windows[name] = [(start+lo,start+hi) for lo,hi in spans]
        if intervals is not None and lane != "fence":
            intervals.append((lane, start, free[lane]))
        end[name] = finish
        if prefetch is not None:
            if lane == "CPU":
                prefetch.cpu_windows.append((start, finish))
            if lane == "SD" and job.get("certain_read") in prefetch.spans:
                prefetch.prefix_at[job["certain_read"]] = finish
        if edges is not None:
            edges[name] = start, finish
    if prefetch is not None:
        legacy_cpu = sum(hi-lo for lo, hi in prefetch.charged_cpu)
        read_receipt["cpu_us"] = legacy_cpu + sum(
            row["end_us"]-row["start_us"] for row in read_receipt.get("visits", ()))
        work["CPU"] += legacy_cpu
        if intervals is not None:
            intervals.extend(("CPU", lo, hi) for lo, hi in prefetch.charged_cpu)
    return max(end.values(), default=origin), work, transfers


def bank_chunks(address, size, mask):
    """Yield byte extents split at the boundaries selected by the bank bits."""
    stride = mask & -mask
    if not stride:
        raise ValueError("cartridge bank mask cannot be zero")
    while size:
        length = min(size, stride - address % stride)
        yield address & mask, length
        address += length
        size -= length


def complete_payload(job, start, pi_windows):
    """Integrate sector service across concurrent PI payload and bank changes."""
    idle, same, other = job["bank_samples"]
    mask = job["bank_mask"]
    small = job.get("bank_small")
    spans = []
    for name in job["bank_pi_from"]:
        source, size, transfers = pi_windows[name]
        if len(transfers) != 1:
            raise ValueError("bank contention needs an address per PI command")
        lo, hi, _ = transfers[0]
        cursor = lo
        same_period = small["us_per_sector"] if small and size <= small["max_pi_bytes"] else same
        for bank, count in bank_chunks(source, size, mask):
            stop = cursor + (hi-lo) * count / size
            spans.append((cursor, stop, bank, same_period))
            cursor = stop
    spans.sort()
    cursor = start
    for bank, count in bank_chunks(job["cart_address"], job["bytes"], mask):
        remaining = count / 512
        for lo, hi, source, same_period in spans:
            if hi <= cursor:
                continue
            gap = max(0., lo - cursor)
            if gap / idle >= remaining:
                break
            remaining -= gap / idle
            cursor += gap
            period = same_period if source == bank else other
            active = hi - cursor
            if active / period >= remaining:
                cursor += remaining * period
                remaining = 0
                break
            remaining -= active / period
            cursor = hi
        cursor += remaining * idle
    return cursor
