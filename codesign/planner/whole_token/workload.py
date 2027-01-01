"""Turn optional workload descriptions into the planner's packet stages."""

from decode_program import expand_decode
from route_workload import expand_routes


ONCE = ("output", "routes", "route_layers", "small_read")


def expand_small_reads(description):
    """Turn rows looked up on the card into ordinary packets.

    Each row names the stage that needs it. Its address is known when the
    token starts, or after the stage in known_after. The row's only home is the
    card, so page lease, landing and use are checked like any other packet.
    """
    rows = description["small_read"]
    rows = [rows] if isinstance(rows, dict) else list(rows or ())
    result = {key: value for key, value in description.items() if key != "small_read"}
    stages = [dict(stage) for stage in result["stages"]]
    at = {stage["op"]: index for index, stage in enumerate(stages)}
    pool, added = list(result.get("pool", ())), {}
    for row in rows:
        name, size, need = row["name"], row["bytes"], row["needed_before"]
        if type(size) is not int or size < 1:
            raise ValueError(f"{name}: a small read needs a positive byte count")
        if need not in at:
            raise ValueError(f"{name}: no stage is called {need!r}")
        block = dict(name=name, bytes=size, rsp=row.get("rsp_us", 0.), cpu=row.get("cpu_us", 0.),
                     home="card", joins=False, lookup=True)
        for key in ("sd_sector", "pi_class"):
            if key in row:
                block[key] = row[key]
        source = row.get("known_after")
        if source is None:
            block["known_at"] = 0.
        elif at.get(source, len(stages)) < at[need]:
            block["known_after"] = source
        else:
            raise ValueError(f"{name}: {source!r} does not finish before {need!r}")
        if pool:
            block["pool"] = name
            pool.append(dict(name=name, bytes=size, uses=1, home="card"))
        added.setdefault(at[need], []).append(block)
    for index, blocks in added.items():
        stages[index]["blocks"] = [*blocks, *stages[index]["blocks"]]
    result["stages"] = stages
    if pool:
        result["pool"] = pool
    return result


def expand(description):
    """Append an always-read scan and a causally selected row batch.

    Scan and selection use normal stage fields, including explicit sized
    packets and pre-work. The selected batch describes a recorded outcome,
    with physical rows per packet. Pool entries and linked homes use the
    existing description fields.
    """
    if "small_read" in description:
        description = expand_small_reads(description)
    if "decode_program" in description:
        return expand_decode(description)
    description = expand_routes(description)
    if "output" not in description:
        return description
    result = dict(description)
    output = result.pop("output")
    if "program" in output:
        name = output["op"]
        if any(stage["op"] == name for stage in result["stages"]):
            raise ValueError("output stage names must be unique")
        stage = dict(op=name, phase="head", pre_cpu=0, pre_rsp=0, blocks=[],
                     program=output["program"], program_inputs=output.get("program_inputs", ()))
        return dict(result, stages=[*result["stages"], stage])
    scan = dict(output["scan"], phase="head")
    selection = dict(output["selection"], phase="head")
    names = {stage["op"] for stage in result["stages"]}
    if scan["op"] in names or selection["op"] in names | {scan["op"]}:
        raise ValueError("output stage names must be unique")
    if not scan["blocks"]:
        raise ValueError("output scan needs an object")
    blocks = []
    for source in selection["blocks"]:
        row = dict(source, known_after=scan["op"])
        if type(row.get("rows")) is not int or row["rows"] < 1:
            raise ValueError("selected packets must declare a positive row count")
        if "known_at" in row or source.get("known_after", scan["op"]) != scan["op"]:
            raise ValueError("selected rows must depend on the scan")
        blocks.append(row)
    if sum(row["rows"] for row in blocks) != selection.pop("row_count"):
        raise ValueError("selected row count does not match the packets")
    selection.update(known_after=scan["op"], blocks=blocks)
    result["stages"] = [*result["stages"], scan, selection]
    return result


def expand_packets(description, machine):
    """Resolve counted packet work before placement and timing."""
    if "packet_kinds" not in description:
        return description
    kinds = description["packet_kinds"]
    clock = machine["rsp"]["clock_mhz"]
    if clock <= 0:
        raise ValueError("RSP clock must be positive")
    stages = []
    for stage in description["stages"]:
        blocks = []
        for block in stage["blocks"]:
            if "kind" not in block:
                if "count" in block:
                    raise ValueError("packet count requires a kind")
                blocks.append(block)
                continue
            packet = dict(block)
            kind = kinds[packet.pop("kind")]
            count = packet.pop("count", 1)
            if type(count) is not int or count <= 0:
                raise ValueError("packet count must be a positive integer")
            if {"bytes", "cpu", "rsp", "parallel_cpu_us", "handover"}.intersection(packet):
                raise ValueError("packet kind already specifies bytes and work")
            size, cpu, cycles = (kind[key] for key in ("bytes", "cpu_us", "rsp_cycles"))
            parallel = kind.get("parallel_cpu_us", 0)
            if (type(size) is not int or type(cycles) is not int
                    or min(size, cpu, cycles, parallel) < 0):
                raise ValueError("packet kind requires nonnegative work and integral bytes and cycles")
            packet.update(bytes=count * size, cpu=count * cpu, rsp=count * cycles / clock)
            handover = kind.get("handover")
            if "handover_class" in kind:
                if handover is not None:
                    raise ValueError("use either inline or machine packet handover")
                table = machine.get("packet_handover", {})
                if not table.get("source"):
                    raise ValueError("machine packet handover requires a source")
                handover = table["classes"][kind["handover_class"]]
                packet["handover_source"] = table["source"]
            if handover is not None:
                if cpu or parallel:
                    raise ValueError("handover prices replace inline packet CPU work")
                from prices import number
                stopped = number(handover, "stopped_us")
                beside = number(handover, "beside_us")
                packet["handover"] = (count * stopped, count * beside)
                packet["cpu"] = count * (stopped + beside)
            elif parallel:
                packet["parallel_cpu_us"] = count * parallel
            blocks.append(packet)
        stages.append(dict(stage, blocks=blocks))
    pool = {packet["name"]: packet["bytes"] for packet in description.get("pool", [])}
    for stage in stages:
        for packet in stage["blocks"]:
            name = packet.get("pool")
            if name in pool and pool[name] != packet["bytes"]:
                raise ValueError(f"packet size differs from pool entry {name}")
    return dict(description, stages=stages)


def expand_host_jobs(description, machine):
    """Resolve function-call prices and input producers for ordered programs."""
    from prices import number

    stages = []
    for stage in description["stages"]:
        program = stage.get("program")
        if not program or not any(any(key in job for key in
                ("host_cost", "rsp_cost", "rsp_fraction", "reads", "produces"))
                for job in program):
            stages.append(stage)
            continue
        producers = dict.fromkeys(stage.get("program_inputs", ()))
        cooked = []
        for spec in program:
            job = dict(spec)
            name = job["id"]
            if "host_cost" in job:
                cost = job["host_cost"]
                price = machine.get("host_costs", {}).get(cost)
                calls = job.get("calls", 1)
                if job["resource"] != "CPU" or "work_us" in job or type(calls) is not int or calls < 1:
                    raise ValueError(f"{name}: host_cost requires CPU, positive calls and no inline work_us")
                if price is None or not price.get("source"):
                    raise ValueError(f"{name}: host price {cost!r} needs a sourced price")
                job["work_us"] = number(price, "us_per_call") * calls
            if "rsp_cost" in job:
                cost = job["rsp_cost"]
                price = machine.get("rsp_launch_prices", {}).get(cost)
                if (job["resource"] != "RSP" or "work_us" in job or "host_cost" in job):
                    raise ValueError(f"{name}: rsp_cost requires RSP and no other price")
                if (not price or not price.get("source")
                        or price.get("timing") not in ("console", "emulator", "emulator-scaled")):
                    raise ValueError(f"{name}: RSP launch {cost!r} needs a sourced price")
                fraction = number({"fraction": job.get("rsp_fraction", 1)}, "fraction", positive=True)
                if fraction > 1:
                    raise ValueError(f"{name}: RSP launch fraction exceeds one")
                job["work_us"] = number(price, "us_per_launch", positive=True) * fraction
                job["price_timing"] = price["timing"]
                job["price_source"] = price["source"]
            elif "rsp_fraction" in job:
                raise ValueError(f"{name}: rsp_fraction requires rsp_cost")
            required = list(job.get("after", ()))
            for value in job.get("reads", ()):
                if value not in producers:
                    raise ValueError(f"{name}: program input {value!r} has no earlier producer")
                if producers[value] is not None:
                    required.append(producers[value])
            job["after"] = list(dict.fromkeys(required))
            for value in job.get("produces", ()):
                if value in producers:
                    raise ValueError(f"{name}: program value {value!r} is already defined")
                producers[value] = name
            cooked.append(job)
        stages.append(dict(stage, program=cooked))
    return dict(description, stages=stages)
