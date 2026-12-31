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
