"""Validate a Tick placement and adapt the existing ordinary joint guest."""

import json
from joint_placement_reader import Placement, compile_placement, layout_c, span
from multi_resident_build import CART, EXCLUSIONS, HALF, PACKED_HASH, WINDOWS
from resident_frequency_build import edit

LAYERS = 12
EXPERTS = 24
TAG = "TBJP"
TARGET = "tinybrain_joint_placement"


class V6Placement(Placement):
    def __iter__(self):
        # Historical analysis helpers unpack this pair.
        yield [(slot.base, slot.size) for slot in self.slots]
        yield list(self.starts)


def _model(description):
    # Compatibility for the historic pre-description V6 kernel.
    if description is None:
        layers = [dict(layer=layer, group="HALF" if layer in HALF else "Q4",
                       payload_bytes=784384 if layer in HALF else 686080)
                  for layer in range(LAYERS)]
    else:
        layers = []
        for layer in description["expert_layers"]:
            packets = []
            for packet in layer["packets"]:
                role = layer["roles"][packet["role"]]
                packets.append(dict(role=packet["role"], row=packet["row"],
                                    offset=packet["offset"], valid_bytes=role["valid_bytes"],
                                    padded_bytes=role["padded_bytes"], pi_bytes=role["padded_bytes"]))
            layers.append(dict(layer=layer["layer"], group=layer["group"],
                               payload_bytes=layer["payload_bytes"], request_extents=packets))
    # The V6 controller peeks one word on either side and requires sector
    # sized transfers within a 2 KiB aligned expert lease.
    for layer in layers:
        layer.update(alignment=2048, guard_before=4, guard_after=4)
    return dict(schema="tick-model-v1", architecture="v8",
                image=PACKED_HASH if description is None else description["image"],
                layers=description["layers"] if description is not None else LAYERS,
                experts=description["experts"] if description is not None else EXPERTS,
                top_k=description["top_k"] if description is not None else 4,
                expert_layers=layers)


def load(path, *, description=None, grant_path=None, paired=False):
    doc = json.loads(path.read_text())
    if ("selection" in doc and "groups" in doc) or ("placement" in doc and "audit" in doc):
        # A whole policy carries the chosen slot layout. Never substitute
        # yesterday's standalone placement for a newly selected program.
        doc = doc["placement"]
    allowed = [(CART + lo, CART + hi) for lo, hi in WINDOWS]
    grant = dict(address_space="cart_pi_absolute", publication="prefill_once_through_stop",
                 windows=allowed, exclusions=EXCLUSIONS)
    if grant_path is not None:
        narrow = json.loads(grant_path.read_text())
        if (narrow["address_space"] != grant["address_space"] or
                narrow["publication"] != grant["publication"] or
                any(not any(a<=lo<hi<=b for a,b in allowed)
                    for lo,hi in map(span,narrow["windows"])) or
                not set(EXCLUSIONS).issubset(map(span,narrow["exclusions"]))):
            raise ValueError("placement grant exceeds the V6 expert aperture")
        grant = narrow
    plan = compile_placement(doc, _model(description), grant, prefix_cuts=(16,))
    if paired or any(s.resident_packets for s in plan.slots):
        if (description is None or len(plan.starts)!=LAYERS+1 or
                any(b-a>4 for a,b in zip(plan.starts,plan.starts[1:])) or
                any(len(layer["packets"])!=28 or
                    [p["role"] for p in layer["packets"]] != ["gate","up"]*8+["down"]*12
                    for layer in description["expert_layers"])):
            raise ValueError("V6 prefix-capable slots require gate/up then down and at most four ranks")
    if len(plan.slots) > 255:
        raise ValueError("V6 adapter cannot index that many physical slots")
    return V6Placement(plan.slots, plan.starts, plan.covered)


def apply(data, placement, selector, *, replay_phases=4, peer=None):
    start = data.index("enum { MR_COUNT=")
    end = data.index("/* The layout has a contiguous slice", start)
    data = data[:start] + layout_c(placement, quota_floor=4, peer=peer) + data[end:]
    data = edit(data, "MR_EMPTY=24, MR_MAX_QUOTA=4,", "MR_EMPTY=24,")
    start = data.index("static inline void mr_choose(")
    end = data.index("#define MR_SP_JOINED", start)
    data = data[:start] + selector + "\n" + data[end:]
    data = edit(data, "char prior[5], next[5], fan[25];",
                "char prior[MR_MAX_QUOTA+1], next[MR_MAX_QUOTA+1], fan[25];")
    data = edit(data, "prior[4]=next[4]=fan[24]", "prior[MR_MAX_QUOTA]=next[MR_MAX_QUOTA]=fan[24]")
    marker = "    static const char digits[]="
    data = edit(data, marker, """    for (unsigned l=0;l<MRP_LAYERS;l++) {
        for (unsigned i=mr_start[l];i<mr_start[l+1];i++) {
            unsigned base=mr_base[i], size=mr_size[i], rank=i-mr_start[l];
            unsigned lo,hi;
            if (!mrp_guard_span(i,&lo,&hi)) v8c_retain(&controller,177);
            debugf(TAG ",PLACE,l=%u,s=%u,rank=%u,base=%08x,bytes=%u,lo=%08x,hi=%08x,ok=1\\n",
                   l,rank,rank,base,size,lo,hi-(unsigned)sizeof(uint32_t));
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
