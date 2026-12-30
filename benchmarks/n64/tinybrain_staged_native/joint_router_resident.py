"""Bind one solver layout to the independently recorded native V8 requests."""
import json
from pathlib import Path

from joint_warm_router import NATIVE_LBA
from joint_whole_schedule import uint
from planned_resident_build import CART, PACKED_HASH, PACKED_LBA, WINDOWS


def require(ok, name):
    if not ok:
        raise ValueError("native router: " + name)


def _layers(rows, count):
    result = {}
    for row in rows:
        if row["role"] != "router":
            continue
        layer = uint(row["layer"])
        require(layer < count and layer not in result and row["id"] == f"router.{layer}",
                "ambiguous layer")
        result[layer] = row
    require(len(result) == count, "missing router")
    return [result[i] for i in range(count)]


def _guard(row):
    p, size = uint(row["cart_base"]), uint(row["padded_bytes"])
    require(size and 4 <= p <= 0xffffffff-size-4 and
            row["guard_lo"] == p-4 and row["guard_hi"] == p+size and
            row.get("release") == "quiesced_handback", "guard span or lifetime")
    return p-4, p+size+4


def _exclusions(layout, layers, experts):
    """Treat a rank slot as an allocation even before its expert is known."""
    if layout["schema"] == "tinybrain-front-rank-slots-v1":
        table, key = "slots", "rank"
    elif layout["schema"] == "tinybrain-all-front-v1":
        table, key = "experts", "expert"
    else:
        raise ValueError("unknown native router placement")
    slots = layout[table]
    expected = {(i,j) for i in range(layers) for j in range(experts)}
    require(layout["experts_per_layer"] == experts and len(slots) == len(expected)
            and {(uint(s["layer"]),uint(s[key])) for s in slots} == expected,
            "missing or duplicate expert allocations")
    return ([_guard(s) for s in slots] +
            [_guard(r) for r in layout["native"] if r["role"] != "router"])


def emit(description, schedule, layout):
    """Return C declarations for one selected map, before v8_image_c_router.h."""
    # The packed image is not the router file. Use the deployed native
    # request ledger as a second source even if both solver inputs agree.
    ref = json.loads((Path(__file__).parent/"development/v6/whole_compact.json").read_text())
    n = uint(description["layers"])
    require(layout["address_space"] == "pi_bus"
            and description["image"] == schedule["image"] == layout["packed_image"] == PACKED_HASH
            and layout["packed_first_lba"] == PACKED_LBA and layout["expert_layers"] == n
            and layout["sector_bytes"] == description["sector_bytes"] == 512
            and schedule["native_capacity"] == ref["native_capacity"], "model or file binding")
    routers = _layers(layout["native"], n)
    groups = _layers(schedule["groups"], n)
    native = _layers(ref["groups"], n)
    excluded = _exclusions(layout, n, uint(description["experts"]))
    if "rolling_pages" in schedule:
        pages = {lo+4 for lo,hi in layout["cart_exclusions"] if hi-lo == 0x7008}
        require(pages == set(schedule["rolling_pages"]), "rolling pages differ from guest")
    limits = [(uint(w["start"]), uint(w["end"])) for w in layout["cart_windows"]]
    require(all(any(CART+a <= lo < hi <= CART+b for a,b in WINDOWS) for lo,hi in limits),
            "non-expert aperture")
    declarations, sizes, bases, spans = [], set(), [], []
    for row, group, fixed in zip(routers, groups, native):
        base = row["cart_base"]
        lo, hi = _guard(row)
        require(base % 2048 == 0 and any(a <= lo < hi <= b for a,b in limits)
                and all(b <= lo or hi <= a for a,b in excluded + layout["cart_exclusions"] + spans),
                "unreserved or aliased window")
        spans.append((lo,hi))
        require(row["file_first_lba"] == NATIVE_LBA and group["kind"] == "native"
                and group["relocation"] == "fixed" and group["mode"] == "serial"
                and group["file_offset"] == fixed["file_offset"]
                and group["call_bytes"] == fixed["call_bytes"], "native identity")
        requests = fixed["requests"]
        require(len(requests) == len(group["requests"]) == len(row["fragments"]), "fragment count")
        offset, parts = 0, []
        for part, visit, expected in zip(row["fragments"], group["requests"], requests):
            require(all(visit[k] == expected[k] for k in
                        ("id", "role", "lba", "sectors", "offset", "skip", "pi_bytes", "valid_bytes"))
                    and all(part[k] == expected[k] for k in
                            ("id", "lba", "sectors", "skip", "valid_bytes"))
                    and part["cart_offset"] == offset and part["padded_bytes"] == expected["pi_bytes"]
                    and expected["lba"] == NATIVE_LBA+(fixed["file_offset"]+offset)//512
                    and expected["pi_bytes"] == expected["sectors"]*512, "native fragment")
            parts.append("{%du,%du,%du}" % (expected["lba"], expected["sectors"], offset))
            offset += expected["pi_bytes"]
        require(offset == row["padded_bytes"], "wrong window size")
        sizes.add((offset, len(parts)))
        declarations.append("{" + ",".join(parts) + "}")
        bases.append(base)
    require(len(sizes) == 1, "nonuniform router geometry")
    size, count = sizes.pop()
    return "\n".join([
        f'_Static_assert(V8C_FIRST=={NATIVE_LBA}u && V8C_MAX*512u=={ref["native_capacity"]}u, "native file");',
        f'enum {{ V8C_ROUTER_LAYERS={n}, V8C_ROUTER_BYTES={size}, V8C_ROUTER_PARTS={count} }};',
        'struct v8c_router_range { uint32_t lo,hi; };',
        'static const struct v8c_router_range v8c_router_excluded[]={' +
        ','.join("{%#xu,%#xu}" % pair for pair in excluded) + '};',
        'static const uint32_t v8c_router_bases[]={' + ','.join(f'{p:#x}u' for p in bases) + '};',
        'static const struct { uint32_t lba,sectors,offset; } v8c_router_parts[][V8C_ROUTER_PARTS]={' +
        ',\n'.join(declarations) + '};', ''])
