"""Private KSEG0 landing footprints for the deployed, zero-offset V8 packets."""
from pathlib import Path
import json

# Name, format, input columns, rows, stride, CPU trailer size, allowed owners.
SHAPES = (
    ("q4", 1, 768, 64, 1184, 32, (3,5)),
    ("d4", 1, 512, 64, 1184, 32, (7,)),
    ("d6", 2, 512, 64, 1680, 16, (7,)),
    ("v",  3, 768, 64, 2176, 128, (3,)),
    ("h",  2, 768, 104, 1680, 16, (9,)),
    ("t",  2, 768, 72, 1680, 16, (9,)),
)
LINE = 16
INDEX_LINES = 512


def footprint(name, fmt, cols, rows, stride, trailer, owners):
    tiles = cols//256 * (rows//8)
    valid = tiles*stride
    cpu = [[end-trailer,end] for end in range(stride,valid+1,stride)]
    lines = [[lo//LINE*LINE,(hi+LINE-1)//LINE*LINE] for lo,hi in cpu]
    return dict(name=name,format=fmt,cols=cols,rows=rows,owners=list(owners),
                tiles=tiles,stride=stride,valid=valid,backing=(valid+511)//512*512,
                cpu_reads=cpu,cpu_writes=[],maintenance=lines,
                line_count=sum((b-a)//LINE for a,b in lines))


PACKETS = {s[0]: footprint(*s) for s in SHAPES}


def prepare(previous, *, native_write=False):
    """Apply to the destination's previous contents, even on a shorter refill."""
    if native_write or previous is None:
        return dict(method="index_wb_inv_all",lines=INDEX_LINES,intervals=[])
    p = PACKETS[previous]
    return dict(method="hit_wb_inv",lines=p["line_count"],intervals=p["maintenance"])


def planner():
    return dict(schema="v8-scale-cache-v1",line_bytes=LINE,index_lines=INDEX_LINES,
                address="byte offsets from aligned KSEG0 slot, half-open",
                packets=PACKETS,first=prepare(None),
                primary_after_scratch=prepare(None,native_write=True),
                previous={k:prepare(k) for k in PACKETS},
                scratch="full transfer range WB+invalidate",
                release="PI joined and restored, final SP DMA and CPU fold complete",
                scope="TBDE schedule, primary and secondary state independent across phases")


def implementation(header):
    from planned_resident_build import manifest_entries
    expected = {(p["valid"],p["backing"],p["cols"],p["rows"],p["format"])
                for p in PACKETS.values()}
    if {row[1:] for row in manifest_entries(header).values()} != expected:
        raise ValueError("scale policy does not cover exactly the deployed lookup")
    return emit_policy()


def emit_policy():
    table = ["    {0,0,0,0,0}"]
    for p in PACKETS.values():
        if p["cpu_reads"] != p["maintenance"]:
            raise ValueError("new packet format requires partial-line coverage review")
        table.append("    {%d,%d,%d,%d,%d}" % (p["backing"], p["stride"],
                     p["cpu_reads"][0][0],p["tiles"],sum(1<<o for o in p["owners"])))
    return Path(__file__).with_suffix(".inc").read_text().replace("SCALE_TABLE",",\n".join(table))


if __name__ == "__main__":
    print(json.dumps(planner(),indent=2))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
