"""Bind a checked V8 model description to the existing ordinary reader."""

import json
from pathlib import Path

import expert_order
from description_v8 import load_description, project
from planned_resident_build import PACKED_HASH, manifest_entries
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
ROLES = ("gate", "up", "down")


def load(path, lookup, *, image=PACKED_HASH):
    desc = json.loads(Path(path).read_text())
    if "read_area" in desc:
        # A second card area must be exactly the reordered bound description.
        area = desc["read_area"]
        base = project(manifest_entries(lookup))
        if (base["image"] != image or
                desc != expert_order.reorder(base, area["first_lba"], area["fold"])):
            raise ValueError("read-order description differs from the bound lookup")
    else:
        desc = load_description(path, entries=manifest_entries(lookup), image=image)
    # The production executor currently admits this kernel and issue layout.
    # A resident offset may change without changing that issue sequence.
    if (desc["layers"], desc["experts"], desc["top_k"], desc["sector_bytes"]) != (12,24,4,512):
        raise ValueError("description exceeds the deployed V8 executor dimensions")
    for layer in desc["expert_layers"]:
        roles = layer["roles"]
        sizes = tuple(roles[role]["bands"] for role in ROLES)
        if sizes!=(8,8,12):
            raise ValueError("description differs from the V8 gate/down executor shape")
        wanted = [(role,i) for i in range(sizes[0]) for role in ROLES[:2]]
        wanted.extend(("down",i) for i in range(sizes[2]))
        if [(p["role"],p["index"]) for p in layer["packets"]]!=wanted:
            raise ValueError("description changes the V8 consumer issue order")
    return desc


def tables(desc):
    layers = desc["expert_layers"]
    roles = layers[0]["roles"]
    shape = f"""#define MRD_IMAGE_LBA {desc['image_lba']}u
enum {{ MRD_LAYERS={desc['layers']}, MRD_EXPERTS={desc['experts']},
       MRD_SECTOR_BYTES={desc['sector_bytes']}, MRD_PACKETS={len(layers[0]['packets'])},
       MRD_GATE_PACKETS={roles['gate']['bands']+roles['up']['bands']},
       MRD_DOWN_PACKETS={roles['down']['bands']} }};
_Static_assert(MRD_PACKETS>0 && MRD_PACKETS<=32, "expert join mask capacity");
_Static_assert(MRD_SECTOR_BYTES==512, "ordinary V8 sector size");
"""
    def steps(role):
        sectors = role["padded_bytes"]//desc["sector_bytes"]
        return role.get("expert_step", role["bands"]*sectors), role.get("band_step", sectors)
    role_rows = []
    packet_rows = []
    for layer in layers:
        role_rows.append("    {"+",".join("{"+",".join(str(layer["roles"][role][key])
            for key in ("first_lba","bands","rows","valid_bytes","padded_bytes"))
            +",%d,%d}" % steps(layer["roles"][role])
            for role in ROLES)+"}")
        packet_rows.append("    {"+",".join(
            f"{{{p['offset']},{p['row']},MRD_{p['role'].upper()},{p['index']}}}"
            for p in layer["packets"])+"}")
    return (shape+"static const struct mrd_role mrd_role_map[MRD_LAYERS][3]={\n"
            +",\n".join(role_rows)+"\n};\n"
            +"static const struct mrd_packet mrd_packet_map[MRD_LAYERS][MRD_PACKETS]={\n"
            +",\n".join(packet_rows)+"\n};")


def bind(source, description):
    body = (HERE/"joint_description_v8.inc").read_text()
    return edit(source, "/* MR_DESCRIPTION_BINDING */",
                edit(body,"/* MRD_TABLES */",tables(description)))


# Author · packed-lowering · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79
