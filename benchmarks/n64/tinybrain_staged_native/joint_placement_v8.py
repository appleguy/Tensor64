"""Validate a Tick placement and adapt the existing ordinary joint guest."""

import json
from dataclasses import dataclass
from joint_placement_reader import Placement, compile_placement, layout_c, span, integer, Slot, validate
from multi_resident_build import CART, EXCLUSIONS, HALF, PACKED_HASH, WINDOWS
from resident_frequency_build import edit

LAYERS = 12
EXPERTS = 24
TAG = "TBJP"
TARGET = "tinybrain_joint_placement"


@dataclass(frozen=True)
class V6Placement(Placement):
    front: bool = False
    sidecars: tuple = ()
    bounded_tx: bool = False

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


FRONT = "tinybrain-front-rank-slots-v1"
USB_WINDOW = (0x13810000, 0x13fe0000)
ROM_APERTURE = (CART, CART+WINDOWS[0][0])
USB_FLANKS = ((0x13800000, USB_WINDOW[0]), (USB_WINDOW[1], 0x14000000))


TIGHT = {28672: 27648, 18944: 18432}


def tighten(description):
    """The description with an expert's bands as they stand in packed cartridge places (tight_bands.py)."""
    result = dict(description, expert_layers=[])
    for layer in description["expert_layers"]:
        roles = {}
        for name, role in layer["roles"].items():
            padded = TIGHT.get(role["padded_bytes"], role["padded_bytes"])
            roles[name] = dict(role, padded_bytes=padded, valid_bytes=min(role["valid_bytes"], padded))
        packets, offset = [], 0
        for packet in layer["packets"]:
            packets.append(dict(packet, offset=offset))
            offset += roles[packet["role"]]["padded_bytes"]
        result["expert_layers"].append(dict(layer, roles=roles, packets=packets, payload_bytes=offset))
    return result


def front_placement(cart, description, *, bounded_tx=None):
    """Lower the conditional geometry only. The guest binds all ranks at the router."""
    p = cart["expert_front_policy"]
    if cart.get("tight"):
        description = tighten(description)
    if (p["schema"] != FRONT or p["address_space"] != "pi_bus" or p["status"] != "conditional"
            or p["geometry"] != description["expert_layers"]
            or p["expert_layers"] != description["layers"] or p["experts_per_layer"] != description["experts"]
            or p["packed_image"] != description["image"] or p["packed_first_lba"] != description["image_lba"]
            or p["sector_bytes"] != description["sector_bytes"] or p["alignment_bytes"] != 512
            or p["selection"] != "descending current layer prefill fanout, ties by increasing expert ID"
            or p["binding_fence"] != "current layer prefill router completion"
            or p["cart_windows"] != cart["proposed_expert_windows"]):
        raise ValueError("different front image, packet catalog or ranked binding")
    layers = [dict(layer=i, slots=[]) for i in range(description["layers"])]
    slots = []
    for row in p["slots"]:
        layer = integer(row["layer"], 0, len(layers)-1)
        ids = layers[layer]["slots"]
        if integer(row["rank"]) != len(ids) or row["release"] != "quiesced_handback":
            raise ValueError("front rank order or lifetime")
        base = integer(row["cart_base"])
        ids.append(len(slots))
        slots.append(dict(id=ids[-1], rank=row["rank"], group=p["geometry"][layer]["group"],
                          resident_packets=row["prefix_packets"], guard_before=row["guard_lo"],
                          guard_after=row["guard_hi"], payload=[base, base+integer(row["padded_bytes"])]))
    sidecars = []
    for s in cart["down_sidecar"]:
        if (s["acquire"] != "first_natural_down_use_after_layer_prefill_rank"
                or s["ready"] != "ordinary_SD_PI_join_restore" or s["binding_fence"] != p["binding_fence"]
                or s["release"] != "quiesced_handback" or s["resident_release"] != s["release"]
                or s["on_ready_guarded_hit"] != dict(suppress_rolling_down_ordinals=[0],
                    actions=["PI_ISSUE","JOIN_RESTORE","USE","RELEASE_LANDING"])
                or s["on_miss"] != dict(suppress_rolling_down_ordinals=[], actions=["ORDINARY_ROLLING_DOWN"])):
            raise ValueError("unsupported sidecar lifetime or action order")
        sidecars.append({key:s[key] for key in ("layer","rank","cart_base","guard_lo","guard_hi",
                                                "down_ordinal","shape")})
    doc = dict(schema="tick-placement-v1", address_space="cart_pi_absolute", packed_image=p["packed_image"],
               publication="prefill_once_through_stop", layers=layers, slots=slots, front=FRONT,
               windows=[[w["start"], w["end"]] for w in p["cart_windows"]],
               exclusions=cart["exclusions"] + p["cart_exclusions"],
               released=cart["exclusive_rdram_cart_released"], down_sidecar=sidecars)
    if cart.get("tight"):
        doc["tight"] = True
    if bounded_tx is not None:
        bounds = cart["modeled_runtime_reserved_ranges"]
        if (span(bounded_tx) != USB_WINDOW or cart.get("conditional_usb_reclaim") != list(USB_WINDOW)
                or (span(bounds["usb_active"]),span(bounds["save"])) != USB_FLANKS):
            raise ValueError("bounded TX requires the exact conditional USB reservation")
        doc["bounded_tx"] = list(USB_WINDOW)
    _front(doc, description, bounded_tx=bounded_tx)
    return doc


def _front(doc, description, grant_path=None, *, bounded_tx=None):
    if (not description or doc["front"] != FRONT or description["sector_bytes"] != 512
            or (description["layers"],description["experts"]) != (LAYERS,EXPERTS)):
        raise ValueError("unsupported V6 front")
    if doc.get("tight"):
        description = tighten(description)
    model = _model(description)
    for layer in model["expert_layers"]:
        layer["alignment"] = 512
        if [p["role"] for p in layer["request_extents"]] != ["gate","up"]*8+["down"]*12:
            raise ValueError("unsupported front packet order")
    # Standalone V6 apertures plus the explicitly relocated QKVO fragments.
    # The trailing attention guard is still owned by the retained dense reader.
    allowed = [(CART+a,CART+b) for a,b in WINDOWS] + [(EXCLUSIONS[2][1],0x12e00000)]
    for a,b in map(span,doc["released"]):
        if not 0x12200800 <= a < b <= EXCLUSIONS[2][1]-4:
            raise ValueError("invalid released attention interval")
        allowed.append((a,b))
    windows = list(map(span,doc["windows"]))
    grant = dict(address_space="cart_pi_absolute", publication="prefill_once_through_stop",
                 windows=windows, exclusions=doc["exclusions"])
    if grant_path is not None:
        grant = json.loads(grant_path.read_text())
        if (grant["address_space"],grant["publication"]) != ("cart_pi_absolute","prefill_once_through_stop"):
            raise ValueError("different front grant")
        supplied = grant.get("bounded_tx")
        if bounded_tx is not None and (supplied is None or span(supplied)!=span(bounded_tx)):
            raise ValueError("external grant differs from bounded TX request")
        bounded_tx = supplied
    # A sized ROM hands the rest of its aperture to the experts. The final link
    # still has to show that the image fits the excluded part.
    allowed = [(a,b) for a,b in allowed if a != ROM_APERTURE[1]] + [
        (min([ROM_APERTURE[1]]+[hi for lo,hi in map(span,doc["exclusions"]) if lo == ROM_APERTURE[0]]),
         CART+WINDOWS[0][1])]
    if bounded_tx is not None:
        usb = [pair for pair in map(span, grant["windows"]) if
               pair[0] < USB_FLANKS[1][1] and USB_FLANKS[0][0] < pair[1]]
        if (span(bounded_tx)!=USB_WINDOW or doc.get("bounded_tx")!=list(USB_WINDOW)
                or windows.count(USB_WINDOW)!=1 or usb != [USB_WINDOW]
                or not set(USB_FLANKS).issubset(map(span,grant["exclusions"]))):
            raise ValueError("bounded TX requires an explicit USB span and reserved flanks")
        allowed.append(USB_WINDOW)
    elif "bounded_tx" in doc:
        raise ValueError("missing independent bounded TX request")
    if any(not any(a<=lo<hi<=b for a,b in allowed) for lo,hi in windows):
        raise ValueError("front exceeds conditional expert windows")
    rows = []
    for i,s in enumerate(doc["slots"]):
        layer, rank = divmod(i,EXPERTS)
        if (layer>=LAYERS or s["id"]!=i or s["rank"]!=rank or
                doc["layers"][layer]["slots"][rank]!=i):
            raise ValueError("front must cover ordered physical ranks")
        rows.append(dict(s,request_extents=model["expert_layers"][layer]["request_extents"]))
    if len(rows)!=LAYERS*EXPERTS or any(s["resident_packets"] not in range(2,17,2) for s in rows):
        raise ValueError("expected full coverage by nonempty gate/up pairs")
    plan = compile_placement(dict(doc,slots=rows), model, grant, prefix_cuts=range(2,17,2))
    sides = {}
    for s in doc["down_sidecar"]:
        layer = integer(s["layer"],0,LAYERS-1)
        slot = plan.starts[layer]+integer(s["rank"],0,EXPERTS-1)
        down = model["expert_layers"][layer]["request_extents"][16]
        size = down["padded_bytes"]
        base = integer(s["cart_base"])
        if (slot in sides or integer(s["down_ordinal"]) or
                s["shape"] != dict(role="down",ordinal=16,row=0,sectors=size//512,
                                   padded_bytes=size,valid_bytes=down["valid_bytes"])
                or (s["guard_lo"],s["guard_hi"]) != (base-4,base+size)):
            raise ValueError("invalid guarded first-down sidecar")
        side = Slot(base,size,4,4)
        if grant_path is not None:
            # Sidecars are not rows in compile_placement. Bind their full
            # guard-to-guard extent to the caller's independent grant too.
            lo,hi = side.allocation
            if (not any(a<=lo and hi<=b for a,b in map(span,grant["windows"])) or
                    any(a<hi and lo<b for a,b in map(span,grant["exclusions"]))):
                raise ValueError("sidecar outside external cart grant")
        sides[slot] = side
    validate([dict(id=str(i),size=s.size,alignment=512,guard_before=4,guard_after=4) for i,s in sides.items()],
             [dict(id=str(i),start=lo,end=hi) for i,(lo,hi) in enumerate(windows)],
             [*doc["exclusions"],*(s.allocation for s in plan.slots)],
             {str(i):s.base for i,s in sides.items()})
    return V6Placement(plan.slots, plan.starts, plan.covered, True, tuple(sides.items()), bounded_tx is not None)


def load(path, *, description=None, grant_path=None, paired=False, bounded_tx=None):
    doc = json.loads(path.read_text())
    if ("selection" in doc and "groups" in doc) or ("placement" in doc and "audit" in doc):
        # A whole policy carries the chosen slot layout. Never substitute
        # yesterday's standalone placement for a newly selected program.
        doc = doc["placement"]
    if "front" in doc:
        if paired:
            raise ValueError("full front requires a single checked placement")
        return _front(doc, description, grant_path, bounded_tx=bounded_tx)
    if bounded_tx is not None:
        raise ValueError("bounded TX applies only to full front")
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
    if getattr(placement, "front", False):
        from codesign.tick_e2e import whole_selection
        rule = dict(experts=EXPERTS, empty=EXPERTS, quotas=[EXPERTS]*LAYERS, metric="prefill_fanout",
                    tie="lower_id", lifetime="prefill_once_through_stop")
        if selector != whole_selection.emit(rule):
            raise ValueError("front requires current fanout and ascending ID ties")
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
