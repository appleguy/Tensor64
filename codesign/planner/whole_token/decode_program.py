"""Attach an address- and order-bound decode program to a replay description."""

from graphlib import TopologicalSorter


def ordered(jobs, inputs=()):
    """Keep the recorded submit order on each exclusive lane."""
    deps, previous, source = {}, {}, {}
    producers = dict.fromkeys(inputs)
    for row in jobs:
        name, lane = row["id"], row["resource"]
        if name in deps:
            raise ValueError(f"duplicate decode job {name}")
        keys = set()
        for value in row.get("reads", ()):
            if value not in producers:
                raise ValueError(f"{name}: program input {value!r} has no earlier producer")
            if producers[value] is not None:
                keys.add(producers[value])
        for value in row.get("produces", ()):
            if value in producers:
                raise ValueError(f"{name}: program value {value!r} is already defined")
            producers[value] = name
        for field in ("after", "after_start", "post_after", "after_delay",
                      "after_start_delay", "copying_from", "bank_pi_from"):
            keys.update(row.get(field, ()))
        keys.update(row[field] for field in ("join_after", "posted") if field in row)
        if lane != "fence":
            if lane in previous:
                keys.add(previous[lane])
            previous[lane] = name
        deps[name] = tuple(sorted(keys))
        source[name] = row
    missing = {dep for keys in deps.values() for dep in keys if dep not in source}
    if missing:
        raise ValueError(f"unknown decode dependencies: {sorted(missing)}")
    return [source[name] for name in TopologicalSorter(deps).static_order()]


def expand_decode(description):
    """Use a linked program for one decode call when the description has one."""
    if "decode_program" not in description:
        return description
    program = description["decode_program"]
    inputs = program.get("inputs", ())
    jobs = ordered(program["jobs"], inputs)
    if not jobs or not program.get("source"):
        raise ValueError("a decode program needs jobs and a source")
    ids = {row["id"] for row in jobs}
    marks = program.get("phase_marks", ())
    if any(row["end"] not in ids for row in marks):
        raise ValueError("decode phase marks must name a program job")
    result = {key: value for key, value in description.items()
              if key not in ("decode_program", "output")}
    result["stages"] = [dict(op=program.get("op", "decode"), phase="other",
                             pre_cpu=0, pre_rsp=0, blocks=[], program=jobs,
                             program_marks=marks, program_inputs=inputs)]
    if "memory_trace" in program:
        result["stages"][0]["memory_trace"] = program["memory_trace"]
    comparison = result.get("layout_memory")
    if comparison and bool(comparison.get("base_excludes_memory")) != (
            program.get("work_excludes_memory") is True):
        raise ValueError("recorded program and layout memory disagree on base work pricing")
    result["score_once"] = True
    result["work_source"] = program["source"]
    return result
