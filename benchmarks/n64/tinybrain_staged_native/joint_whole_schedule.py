"""Check route-free producer groups and lower them to the existing guest adapters."""
from pathlib import Path

from build import HERE as GUEST
from resident_frequency_build import edit

HERE = Path(__file__).resolve().parent
SECTOR = 512
NATIVE_OPS = ("SD_ISSUE", "SD_READY", "PI_ISSUE", "PI_JOIN_RESTORE", "USE", "RELEASE")


def uint(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"expected uint32, got {value!r}")
    return value


def native_source(groups, capacity, cart):
    """Emit only relative fragments and authorized fixed file identities."""
    code = []
    names = []
    keys = set()
    scratch = set()
    for group in groups:
        base = uint(group["file_offset"])
        size = uint(group["call_bytes"])
        relocation = group["relocation"]
        rows = uint(group["rows"]) if relocation in ("embed", "window") else 0
        packets = group["requests"]
        key = (base, size, relocation)
        if (key in keys or not size or size > 2**32-SECTOR or relocation not in ("fixed", "embed", "window")
                or (relocation != "fixed" and (not rows or len(packets) != 1))
                or base + size * (rows or 1) > 2**32
                or not 0 < len(packets) < 65536 or group["mode"] != "serial"):
            raise ValueError(f"invalid native group {group['id']}")
        keys.add(key)
        expected = [[i, op, 0, 0] for i in range(len(packets)) for op in NATIVE_OPS]
        if group["actions"] != expected:
            raise ValueError(f"{group['id']}: compound native callback requires serialized SD/PI/copy")
        consumed = 0
        fragments = []
        for packet in packets:
            offset, valid = uint(packet["offset"]), uint(packet["valid_bytes"])
            if offset != consumed or not 0 < valid <= size-consumed:
                raise ValueError(f"{group['id']}: fragment hole, overlap or overflow")
            scratch.add(uint(packet["ram"]))
            if uint(packet["cart"]) != cart:
                raise ValueError(f"{group['id']}: native source differs from the controller")
            if rows:
                if any(packet[k] is not None for k in ("lba", "sectors", "pi_bytes", "skip")):
                    raise ValueError(f"{group['id']}: embedding must resolve the current offset")
                lba = sectors = skip = 0
                padded = (SECTOR-1+valid+SECTOR-1)//SECTOR * SECTOR
            else:
                lba, sectors, skip = map(uint, (packet["lba"], packet["sectors"], packet["skip"]))
                padded = sectors*SECTOR
                if (skip != (base+offset) % SECTOR or
                        sectors != (skip+valid+SECTOR-1)//SECTOR or
                        uint(packet["pi_bytes"]) != sectors*SECTOR):
                    raise ValueError(f"{group['id']}: wrong native padded extent")
            if padded > capacity:
                raise ValueError(f"{group['id']}: native fragment exceeds selected capacity")
            fragments.append(f"    {{{offset}u,{valid}u,{lba}u,{sectors}u,{skip}u}},")
            consumed += valid
        if consumed != size:
            raise ValueError(f"{group['id']}: missing native tail")
        name = f"jn_{len(names)}"
        actions = [f"    {{{i},JG_{op},{cart},{ram},0}}," for i, op, cart, ram in expected]
        code.extend([f"static const struct jn_fragment {name}_fragments[] = {{", *fragments, "};",
                     f"static const struct jg_action {name}_actions[] = {{", *actions, "};"])
        names.append(f"    {{{base}u,{size}u,{rows}u,{name}_fragments,{name}_actions,"
                     f"{len(fragments)},{len(actions)}}},")
    if not names:
        raise ValueError("missing native groups")
    if len(scratch) != 1:
        raise ValueError("native compound adapter requires one linked scratch")
    return scratch.pop(), "\n".join([*code, "static const struct jn_read jn_reads[] = {", *names, "};"])


def expert_document(doc, incumbent, description, pages):
    """Supply producer actions in the existing checked mixed issue envelope."""
    groups = {}
    for group in doc["groups"]:
        if group["kind"] != "expert":
            continue
        key = group["layer"], group["role"]
        if key in groups:
            raise ValueError(f"duplicate expert group {key}")
        groups[key] = group
    if doc["layout"] != incumbent["layout"]:
        raise ValueError("whole schedule and mixed linked landings differ")
    layers = []
    for layer in description["expert_layers"]:
        tables = {"group": layer["group"]}
        for role in ("gate", "down", "bypass"):
            group = groups.pop((layer["layer"], role))
            packets = [p for p in layer["packets"]
                       if role == "bypass" or (p["role"] == "down") == (role == "down")]
            if group["mode"] != ("miss" if role == "bypass" else "hit"):
                raise ValueError(f"incorrect live binding for {group['id']}")
            uses = [(req, cart, ram) for req, op, cart, ram in group["actions"] if op == "USE"]
            for i, (req, packet, use) in enumerate(zip(group["requests"], packets, uses, strict=True)):
                index, cart, ram = use
                if (index != i or not 0 <= ram < len(doc["layout"])
                        or req["ram"] != doc["layout"][ram][0]
                        or req["pi_bytes"] > doc["layout"][ram][1]-req["ram"]
                        or (role == "bypass" and (not 0 <= cart < len(pages)
                            or req["cart"] != pages[cart][0]+4
                            or req["pi_bytes"] > pages[cart][1]-4-req["cart"]))
                        or (role != "bypass" and req["cart"] is not None)):
                    raise ValueError(f"{group['id']}: physical placement differs from the declared slots")
                shape = layer["roles"][packet["role"]]
                geometry = (packet["role"], packet["row"], shape["padded_bytes"],
                            shape["valid_bytes"], shape["padded_bytes"]//SECTOR)
                if (tuple(req[k] for k in ("role", "row", "pi_bytes", "valid_bytes", "sectors")) != geometry
                        or req["lba"] is not None or (role != "bypass" and req["offset"] != packet["offset"])):
                    raise ValueError(f"{group['id']}: descriptor geometry or live LBA mismatch")
            tables[role] = {"selected": group["actions"], "control": group["actions"]}
        layers.append(tables)
    if groups:
        raise ValueError(f"unbound expert groups: {list(groups)}")
    if doc["image"] != incumbent["image"] or doc["image"] != description["image"]:
        raise ValueError("whole schedule image mismatch")
    # Layout, prices, and the Q4 program mask continue to be checked by the
    # linked mixed/IMEM adapter. No live route or expert is copied from JSON.
    return dict(incumbent, layers=layers)


def apply(unit, data, native):
    if unit.name != "v8_staged_file.c":
        return data
    consumer = (GUEST/"joint_guest_consumer.h").read_text()
    abi = (GUEST/"joint_guest.h").read_text()
    lowering = (HERE/"joint_native_schedule.inc").read_text()
    anchor = "static int read_file(const struct v8_staged_file *file,"
    declarations = consumer.replace('#include "joint_guest.h"', abi) + "\n" + lowering + "\n" + native
    data = edit(data, anchor, declarations + "\n\n" + anchor)
    return edit(data, "    reading = true;\n    uint8_t *out = dst;", """    reading = true;
    if (file == &native && !whole_direct) {
        for (size_t i=0;i<sizeof jn_reads/sizeof jn_reads[0];++i) {
            const struct jn_read *p=jn_reads+i;
            if (size!=p->bytes || offset<p->offset) continue;
            uint32_t delta=offset-p->offset;
            if (p->rows ? delta%p->bytes || delta/p->bytes>=p->rows : delta) continue;
            int rc=jn_execute(file,p,offset,dst);
            reading=false;
            if (rc) failed=true;
            return rc ? -1 : 0;
        }
        failed=true;
        reading=false;
        return -1;
    }
    uint8_t *out = dst;""")


def load(doc, mixed_doc, description, pages):
    if doc.get("schema") != "tick-whole-v1" or description["sector_bytes"] != SECTOR:
        raise ValueError("unsupported whole schedule schema or sector geometry")
    cart, end = mixed_doc["memory"]["native_cart"]
    cap = uint(doc["native_capacity"])
    if not 0 < cap <= end-cart or cap % SECTOR:
        raise ValueError("invalid selected native capacity")
    scratch, native = native_source((g for g in doc["groups"] if g["kind"] == "native"), cap, cart)
    return native, expert_document(doc, mixed_doc, description, pages), scratch, cap


# Author · packed-lowering · Codex GPT-6 · trial-r79.1

def verify_link(nm, scratch, capacity):
    for row in nm.splitlines():
        fields = row.split()
        if len(fields) == 4 and fields[-1] == "scratch":
            start, size = (int(x, 16) for x in fields[:2])
            guard = 64
            if start+guard != scratch or size < 2*guard+capacity:
                raise ValueError(f"native plan scratch {scratch:#x} differs from link {start+guard:#x}")
            return
    raise ValueError("missing sized native scratch symbol")
