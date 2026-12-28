"""Keep one visit's Q-through-O projections in the ring across prompt rows.

There is still one RSP command per slab and input. No extra post-prefill
work. The PI issue order, source cuts and last-reader fences stay fixed.
"""
from dataclasses import replace
from math import ceil


def visit_nodes(graph):
    """Only Q..O changes. Norm, residual and FFN are batch barriers."""
    groups = {}
    for node, info in graph.nodes(data=True):
        name = info.get("name") or ""
        group, _, op = name.partition(".")
        if not group.startswith("visit") or op in {"norm1", "norm2", "attn_add", "ffn_add"}:
            continue
        if op.startswith("ffn.") or not node.startswith("op:"):
            continue
        groups[node] = group
    return groups


def key(job):
    """A pending wire or PI action wins before a ready RSP dispatch."""
    if job.resources == ("rsp",):
        return 0
    if "pi" in job.resources:
        return 1
    if "rsp" in job.resources:
        return 2
    return 3


def reserve_cpu(jobs, readout, denominator):
    """Reserve the host for all or the first half of each W4 service.

    The timed RSP slice is split in place, ahead of every new dispatch.
    The original completion name keeps all downstream reader fences.
    Tied W8 and explicit launch costs are unchanged.
    """
    if denominator not in (1, 2):
        raise ValueError("unsupported wait fraction")
    for job in jobs:
        if job.resources != ("rsp",) or job.name.startswith(tuple(readout)):
            yield job
            continue
        assert job.name.split("@")[0].endswith(".rsp")
        if denominator == 1:
            yield replace(job, resources=("cpu", "rsp"))
        else:
            hold = replace(job, name=job.name+".hold", ticks=job.ticks//2,
                           resources=("cpu", "rsp"))
            yield hold
            yield replace(job, depends_on=(hold.name,), ticks=job.ticks-hold.ticks)


def cut_mixer(task, profile, parts, check):
    """Split only independent heads or columns, never a live erase reduction."""
    if parts == 1:
        yield task
        return
    if parts not in (8,64):
        raise ValueError("checks are at head or eight-value stripe boundaries")
    per_ms = task.ticks / profile["total_ms"]
    core = round((profile["matrix_ms"]+profile["io_ms"])*per_ms)
    # The common nonlinear budget includes preprocessing and output gate.
    # Reserve one eighth after all reads. Both outside blocks stay indivisible.
    post = round(profile["common_ms"]*per_ms/8)
    deps = task.depends_on
    for i in range(parts):
        ticks = (i+1)*core//parts - i*core//parts
        if not i:
            ticks += task.ticks-core-post
        if i == parts-1:
            ticks += post
        else:
            ticks += check
        name = task.name if i == parts-1 else f"{task.name}.stripe{i}"
        yield replace(task, name=name, depends_on=deps, ticks=ticks)
        deps = (name,)


def overlap_jobs(jobs, case, src, first, width, label, packet, parts, check, slow, *, spill=None):
    """Per-row copies of visit work. Shared PI completion stays unindexed.

    Each final row keeps the original name. In particular, every overwritten
    slab must wait for the last row's .finish, which also fences prior rows.
    """
    if width == 1:
        return jobs
    scopes = src["visits"]
    def in_stage(name):
        return name.split(".",1)[0] in scopes and ".pi" not in name
    staged = [t for t in case["tasks"] if in_stage(t.name)]
    used = {t.name for t in staged}
    unchanged = [t for t in jobs if not in_stage(t.name)]
    attention_end = {scopes[node]:node+".av" for node in case["attention"]}
    def renamed(name, row):
        if name in used and row != first+width-1:
            return f"{name}@{row}"
        return name

    for row in range(first,first+width):
        for t in staged:
            name = t.name
            deps = [renamed(d,row) for d in t.depends_on]
            if row != first:
                prev = row-1
                if name.endswith(".rsp.dispatch"):
                    finish = name.removesuffix(".rsp.dispatch")+".finish"
                    deps.append(renamed(finish,prev))
                if name.endswith((".projected",".CausalProjection",".mixer")):
                    deps.append(renamed(name,prev))
                if name.endswith(".KVAppend"):
                    deps.append(renamed(attention_end[scopes[name.split(".")[0]]],prev))
            ticks = case["varying"][name][row-1] if name in case["varying"] else t.ticks
            # These jobs replace the slab-major visit, including its spill.
            # Each additional row pays exactly one round trip per projection.
            if spill and row != first:
                ticks += spill.get(name,0)
            # Treat the entire candidate phase as slower, even intervals
            # without simultaneous work. This is a conservative stress.
            if slow and (t.resources == ("rsp",) or name.endswith(".mixer")):
                ticks = ceil(ticks*1.1)
            task = replace(t, name=renamed(name,row), depends_on=tuple(deps), ticks=ticks)
            if name.endswith(".mixer"):
                unchanged.extend(cut_mixer(task, packet["profiles"][label], parts, check))
            else:
                unchanged.append(task)
    return sorted(unchanged, key=key)


def simultaneous(spans, visits):
    """Count active CPU visits concurrent with actual RSP service."""
    def series(condition):
        return sorted((s.start,s.end) for s in spans if s.end>s.start and condition(s))
    left = series(lambda s:s.resources == ("rsp",))
    def common(right):
        i = j = total = 0
        while i < len(left) and j < len(right):
            a,b = left[i]
            c,d = right[j]
            total += max(0,min(b,d)-max(a,c))
            if b <= d:
                i += 1
            else:
                j += 1
        return total
    return dict(mixer_overlap=common(series(lambda s:".mixer" in s.name)),
                cpu_visit_overlap=common(series(lambda s:s.resources == ("cpu",) and
                                                 s.name.split(".",1)[0] in visits)))
