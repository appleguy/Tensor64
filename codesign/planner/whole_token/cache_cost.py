"""CPU cache refills in every plan: charged to CPU work, never to waits, and listed as missing if unknown.

A description may carry "cpu_refills": {"source": text, "pass_ms": [[low, middle, high], ...],
"base_pass_ms": [[low, middle, high], ...]}. Rows are passes over the model in order, the last one repeating.
They come from simulate/line_tape.py, which replays a recording of the real program at any addresses.
Measured CPU prices already hold the refills of the build they were measured on, so base_pass_ms is that
build's and only the difference is charged. Without base_pass_ms the prices must be free of refills.
A pass's difference is spread over its CPU work in proportion, so what reaches the reply is the schedule's answer.
"""

WORK = "pre_cpu", "cpu", "parallel_cpu_us", "alone_cpu_us"


def _passes(stages):
    rows = []
    for stage in stages:
        if stage.get("token_start") or not rows:
            rows.append([])
        rows[-1].append(stage)
    return rows


def _items(stage):
    for item in (stage, *stage.get("blocks", ())):
        for key in WORK:
            if item.get(key):
                yield item, key
    for job in stage.get("program", ()):
        if job.get("resource") == "CPU" and job.get("work_us"):
            yield job, "work_us"


def charge(description):
    """(description with refills in its CPU work, report). The report is never empty."""
    given = description.get("cpu_refills")
    if not given:
        if "layout_memory" in description:
            return description, dict(standing="priced", source=description["layout_memory"]["source"])
        return description, dict(standing="missing", why="no line tape of this program")
    if not given.get("source") or not given.get("pass_ms"):
        raise ValueError("cpu_refills needs its source and a row for each pass")
    if "layout_memory" in description:
        raise ValueError("give cpu_refills or layout_memory, not both: they price the same refills")
    now, base = given["pass_ms"], given.get("base_pass_ms")
    row = lambda rows, k: rows[min(k, len(rows) - 1)]
    stages = [dict(stage, **{key: [dict(item) for item in stage[key]] for key in ("blocks", "program") if key in stage})
              for stage in description["stages"]]
    report = []
    for k, part in enumerate(_passes(stages)):
        change = [a - b for a, b in zip(row(now, k), row(base, k) if base else (0., 0., 0.))]
        fields = [found for stage in part for found in _items(stage)]
        work = sum(item[key] for item, key in fields)
        if not work and change[1]:
            raise ValueError(f"pass {k} has refills but no CPU work to hold them")
        share = 1 + change[1] * 1000 / work if work else 1.
        if share < 0:
            raise ValueError(f"pass {k}: fewer refills would save more than all its CPU work")
        for item, key in fields:
            item[key] *= share
        report.append(dict(ms=row(now, k)[1], change_ms=change[1], range_ms=sorted((change[0], change[2])), cpu_ms=work / 1000))
    return dict(description, stages=stages), dict(standing="priced", source=given["source"], passes=report)
