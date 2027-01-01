"""Launches of a recorded run replayed one by one, with some CPU work moved ahead of the halt before it.

One CPU, one RSP, recorded order. Each launch is a dict, times in microseconds:
    rsp     run time of the launch
    free    preparing it, work the recording did while the launch before was running
    wait    preparing it, work that stays after the halt of the launch before
    beside  results of earlier launches, taken while the launch before was running (needs the halt two back)
    after   results of the launch before, taken after its halt
    rooms   return buffers: it may start once the results of the launch that many back are in
To model a change, move time from wait to free where its inputs are known; the CPU total stays.
start = "cpu": the program starts the next launch when it is free to look.
start = "alone": an interrupt or the running kernel starts it; cost is CPU time for each start.
depth is how many launches may be prepared and not yet started.
Nothing here knows a model or a kernel. Measured shares from this replay feed "prepare_ahead" in whole_reply.py.
"""


def replay(rows, depth=1, start="cpu", gap=0.9, cost=0.):
    """dict(end, cpu, idle, late): microseconds, and launches that were not ready at the halt before them.

    gap is the least time from a halt to the next start. "idle_before" lists the RSP pause before each launch.
    """
    if start not in ("cpu", "alone") or depth < 1:
        raise ValueError("start is cpu or alone, and depth at least 1")
    count = len(rows)
    halt, ready, pause = [0.] * count, [0.] * count, [0.] * count
    rsp = halt[0] = rows[0]["rsp"]
    cpu = busy = 0.
    started = prepared = 1
    freed = -1
    late = 0
    results = [(k, max(0, k-back), rows[k][key]) for k in range(1, count)
               for key, back in (("beside", 2), ("after", 1)) if rows[k][key] > 0]
    taken, taken_at = 0, []
    last_use, last_row = {}, {}
    for index, (k, needs, _) in enumerate(results):
        last_use[needs] = last_row[k] = index

    def done(table, k):
        """When all results filed under k or earlier were in, or None."""
        while k >= 0 and k not in table:
            k -= 1
        return 0. if k < 0 else taken_at[table[k]] if taken > table[k] else None

    def work(us):
        nonlocal cpu, busy
        cpu += us
        busy += us

    while started < count or taken < len(results):
        k = started
        room = done(last_use, k - rows[k]["rooms"]) if k < prepared else None
        if room is not None and (start == "alone" or cpu >= rsp):
            at = max(rsp + gap, *((ready[k], room) if start == "alone" else (cpu,)))
            if start == "cpu":
                cpu = at
            late += ready[k] > rsp
            pause[k] = at - rsp
            work(cost)
            halt[k] = rsp = at + rows[k]["rsp"]
            started += 1
            continue
        if prepared < count and prepared - started < depth:
            k = prepared
            if freed < k:
                work(rows[k]["free"])
                freed = k
                continue
            if rows[k]["wait"] <= 0 or (started == k and cpu >= halt[k-1] and done(last_row, k) is not None):
                work(rows[k]["wait"])
                ready[k] = cpu
                prepared += 1
                continue
        if taken < len(results):
            _, needs, us = results[taken]
            if needs < started and halt[needs] <= cpu:
                work(us)
                taken += 1
                taken_at.append(cpu)
                continue
        later = [rsp] + ([halt[results[taken][1]]] if taken < len(results) and results[taken][1] < started else [])
        later = [at for at in later if at > cpu]
        if not later:
            raise ValueError(f"launch {started} can never start: its return buffers stay full")
        cpu = min(later)
    return dict(end=max(cpu, rsp), cpu=busy, idle=sum(pause), late=late, idle_before=pause)
