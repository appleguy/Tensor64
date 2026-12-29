"""Validate a Tick placement and adapt the existing ordinary joint guest."""

import json
from codesign.tick_e2e.window_pack import validate
from multi_resident_build import CART, EXCLUSIONS, HALF, PACKED_HASH, WINDOWS
from resident_frequency_build import edit

LAYERS = 12
EXPERTS = 24
TAG = "TBJP"
TARGET = "tinybrain_joint_placement"


def load(path, *, description=None):
    doc = json.loads(path.read_text())
    for key, expected in (("schema", "tick-placement-v1"),
                          ("address_space", "cart_pi_absolute"),
                          ("publication", "prefill_once_through_stop"),
                          ("packed_image", PACKED_HASH)):
        if doc.get(key) != expected:
            raise ValueError(f"placement {key} does not bind the deployed V8 image and policy")
    allowed = [(CART + lo, CART + hi) for lo, hi in WINDOWS]
    windows = []
    for lo, hi in doc["windows"]:
        if not any(a <= lo < hi <= b for a, b in allowed):
            raise ValueError("placement window exceeds the V8 expert aperture")
        windows.append(dict(id=f"w{len(windows)}", start=lo, end=hi))
    exclusions = [tuple(pair) for pair in doc["exclusions"]]
    if not set(EXCLUSIONS).issubset(exclusions):
        raise ValueError("placement omits a deployed range exclusion")
    slots = {row["id"]: row for row in doc["slots"]}
    if len(slots) != len(doc["slots"]):
        raise ValueError("duplicate placement slot ID")
    layers = {row["layer"]: row["slots"] for row in doc["layers"]}
    if len(doc["layers"]) != LAYERS or set(layers) != set(range(LAYERS)):
        raise ValueError("placement does not cover each V8 layer exactly once")
    geometry = {} if description is None else {
        layer["layer"]:(layer["group"],layer["payload_bytes"])
        for layer in description["expert_layers"]
    }
    ordered, objects, assignments, starts = [], [], {}, [0]
    for layer, ids in sorted(layers.items()):
        if len(ids) > EXPERTS:
            raise ValueError("more ranks than V8 experts")
        if description is None:
            group, size = ("HALF",784384) if layer in HALF else ("Q4",686080)
        else:
            group, size = geometry[layer]
        for slot in ids:
            row = slots[slot]
            lo, hi = row["payload"]
            if (row["group"], hi-lo, row["guard_before"], row["guard_after"]) != (
                group, size, lo-4, hi
            ):
                raise ValueError(f"slot {slot} has inconsistent payload shape or guards")
            ident = str(slot)
            objects.append(dict(id=ident, size=size, alignment=2048, guard_before=4, guard_after=4))
            assignments[ident] = lo
            ordered.append((lo, size))
        starts.append(len(ordered))
    if not ordered or len(ordered) != len(slots) or len(assignments) != len(ordered):
        raise ValueError("placement slots must have exactly one ranked owner")
    if len(ordered) > 255:
        raise ValueError("V8 adapter cannot index that many physical slots")
    validate(objects, windows, exclusions, assignments)
    return ordered, starts


def layout_c(placement):
    slots, starts = placement
    bases = ",".join(f"0x{base:08x}u" for base, _ in slots)
    sizes = ",".join(f"{size}u" for _, size in slots)
    indices = ",".join(map(str, starts))
    width = max(4, *(b-a for a, b in zip(starts, starts[1:])))
    return f"""enum {{ MR_COUNT={len(slots)}, MR_MAX_QUOTA={width} }};
static const unsigned mr_base[MR_COUNT]={{{bases}}};
static const unsigned mr_size[MR_COUNT]={{{sizes}}};
static const uint8_t mr_start[{len(starts)}]={{{indices}}};
"""


def apply(data, placement, selector, *, replay_phases=4):
    start = data.index("enum { MR_COUNT=")
    end = data.index("/* The layout has a contiguous slice", start)
    data = data[:start] + layout_c(placement) + data[end:]
    data = edit(data, "MR_EMPTY=24, MR_MAX_QUOTA=4,", "MR_EMPTY=24,")
    start = data.index("static inline void mr_choose(")
    end = data.index("#define MR_SP_JOINED", start)
    data = data[:start] + selector + "\n" + data[end:]
    data = edit(data, "char prior[5], next[5], fan[25];",
                "char prior[MR_MAX_QUOTA+1], next[MR_MAX_QUOTA+1], fan[25];")
    data = edit(data, "prior[4]=next[4]=fan[24]", "prior[MR_MAX_QUOTA]=next[MR_MAX_QUOTA]=fan[24]")
    marker = "    static const char digits[]="
    data = edit(data, marker, """    for (unsigned l=0;l<12;l++) {
        for (unsigned i=mr_start[l];i<mr_start[l+1];i++) {
            unsigned base=mr_base[i], size=mr_size[i], rank=i-mr_start[l];
            debugf(TAG ",PLACE,l=%u,s=%u,rank=%u,base=%08x,bytes=%u,lo=%08x,hi=%08x,ok=1\\n",
                   l,rank,rank,base,size,base-4,base+size);
        }
    }
""" + marker)
    if replay_phases != 4:
        data = edit(data, "mr_records[4][12]", f"mr_records[{replay_phases}][12]")
        data = edit(data, "rx_count[5]", f"rx_count[{replay_phases+1}]")
        data = edit(data, "jv_counts[5]", f"jv_counts[{replay_phases+1}]")
        data = data.replace("rh.phase>4", f"rh.phase>{replay_phases}")
    return (data.replace("TBJG,", TAG + ",").replace('"TBJG"', '"' + TAG + '"')
            .replace('"tbjg28"', '"tbjp29"').replace('"tinybrain_joint_guest"', '"' + TARGET + '"'))


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
