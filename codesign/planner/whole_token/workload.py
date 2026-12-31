"""Turn optional workload descriptions into the planner's packet stages."""


def expand(description):
    """Append an always-read scan and a causally selected row batch.

    Scan and selection use normal stage fields, including explicit sized
    packets and pre-work. The selected batch describes a recorded outcome,
    with physical rows per packet. Pool entries and linked homes use the
    existing description fields.
    """
    if "output" not in description:
        return description
    result = dict(description)
    output = result.pop("output")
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
            if {"bytes", "cpu", "rsp", "parallel_cpu_us"}.intersection(packet):
                raise ValueError("packet kind already specifies bytes and work")
            size, cpu, cycles = (kind[key] for key in ("bytes", "cpu_us", "rsp_cycles"))
            parallel = kind.get("parallel_cpu_us", 0)
            if (type(size) is not int or type(cycles) is not int
                    or min(size, cpu, cycles, parallel) < 0):
                raise ValueError("packet kind requires nonnegative work and integral bytes and cycles")
            packet.update(bytes=count * size, cpu=count * cpu, rsp=count * cycles / clock)
            if parallel:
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
