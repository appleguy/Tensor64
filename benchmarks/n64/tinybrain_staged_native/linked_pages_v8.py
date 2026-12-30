"""Replay ordered project calls within the live reader's explicit SP drains.

One epoch is a matrix, a gate/up batch or the tied head. Expand fanout in
the order actually issued. A hit reuses code and constants, not live output.
The load ticks are diagnostic when the caller prices inclusive QSTRIP.
"""
from pathlib import Path
import subprocess

Q4_ROLES = ("q", "k", "o", "gate", "up", "down_q4")
FIXED = {"v": "q8", "down_q6": "q6"}
# Byte sizes and PC offsets of the existing linked images, in ABI order.
# Code tags 1..4 match upload_code. The upper selector has no low tag.
# q4s is CODE_Q8+4, not the next contiguous tag.
IMAGES = {
    "q4": (512, 0, 1, "v6-consumer-v1-20261227/obj/q4.bin"),
    "q6": (672, 0x20, 2, "v6-consumer-v1-20261227/obj/q6.bin"),
    "strip": (928, 0, 3, "v6-head-signed-stream-20261228/obj/strip.bin"),
    "q8": (352, 0, 4, "v6-value-a12-20261228/obj/value_ucode.bin"),
    "head": (536, 0x800, None, "tinybrain-packed-head-20261228/obj/head.bin"),
    "q4s": (832, 0, 8, "tinybrain-packed-q4-strip-20261229/obj/q4_strip.bin"),
}
V_STOCK = "v-a12-stock"
V_PAIRED = "v-a12-paired"
V_FOLD = "v-a12-paired-fold"
V_PAIR_BIN = "build/value_pair.bin"
V_PAIR_ZHASH = "4fdbd8f88bbff7afa9525eac2b8d0bfc5b3d8e6472ef502354ebb682a4ccabfc"


def value_choice(program):
    name = program.get("v_kernel", V_STOCK)
    if name not in (V_STOCK, V_PAIRED, V_FOLD):
        raise ValueError("unknown A12 V kernel")
    return name


CONSTANTS = {"q4": 16, "q4s": 16, "q6": 32, "strip": 32}


# Only the tied head owns this tag. Native Q6 down retains its own image.
SCHEDULED_STRIP = (1720, 0, 3, "build/q6_strip.bin")
STRIP_ZHASH = "cfa27de165f9d8853d069ed8ae3be020dafe2532e20e55b5023ae37711b402b1"


def images(strip="stock", q4s="q"):
    if strip not in ("stock", "stock-padded", "scheduled"):
        raise ValueError("unknown head strip")
    if q4s not in Q4S_ARTIFACTS:
        raise ValueError("unknown Q4S backing")
    return dict(IMAGES, strip=SCHEDULED_STRIP if strip == "scheduled" else IMAGES["strip"],
                q4s=(Q4S_SIZES[q4s], 0, 8, Q4S_ARTIFACTS[q4s][0]))


def strip_choice(program):
    strip = program.get("strip_backing", "stock")
    images(strip)
    if program.get("strip_zhash") != (STRIP_ZHASH if strip == "scheduled" else None):
        raise ValueError("head strip and digest disagree")
    return strip


def q6_down_choice(program, description=None):
    variant = program.get("q6_down_backing", "stock")
    if variant not in ("stock", "scheduled"):
        raise ValueError("unknown Q6 down backing")
    if variant == "scheduled":
        if strip_choice(program) != "scheduled":
            raise ValueError("Q6D requires the scheduled strip backing")
        if q4s_choice(program)[0] != "qw":
            raise ValueError("Q6D requires the Q4W backing")
        if description is not None:
            for layer in description["expert_layers"]:
                if layer["group"] == "Q4":
                    continue
                role = layer["roles"]["down"]
                layout = tuple(role[k] for k in ("lookup_role", "format", "rows", "cols", "valid_bytes"))
                if layer["group"] != "HALF" or layout != (7, 2, 64, 512, 26880):
                    raise ValueError("Q6D requires role 7 signed HALF 64x512 with 26880 valid bytes")
    return variant


Q4S_ARTIFACTS = {
    "q": (IMAGES["q4s"][3], "929282fec91d0be9bde4177e20d97d8c99c9eafdd797a388fc16afbc24151860"),
    "qi": ("tinybrain-q4-issue-20261229/obj/q4i.bin",
           "54fb37a6c9fa483e5139db6bf638974c54c4e39c89e6843e5e0354e8a107eaca"),
    "qw": ("tinybrain-q4-words-pn-20261230/obj/q4i.bin",
           "ac5c08eef49de826ea064dab1868962a9bcfa792302c2384346447715baaab14"),
}
Q4S_SIZES = {"q": IMAGES["q4s"][0], "qi": 832, "qw": 1376}


def q4s_choice(program):
    variant = program.get("q4s_backing", "q")
    if not isinstance(variant, str) or variant not in Q4S_ARTIFACTS:
        raise ValueError("unknown Q4S backing")
    digest = program.get("q4s_zhash")
    if (variant != "q" or "q4s_zhash" in program) and digest != Q4S_ARTIFACTS[variant][1]:
        raise ValueError("incorrect Q4S backing hash")
    return variant, digest


def linked_image(sections, symbols, name, *, strip="stock", q4s="q"):
    size, pc, tag, _ = images(strip, q4s)[name]
    prefix = "tb_pk_" + name
    start = symbols[prefix + "_start"][0]
    end = symbols[prefix + "_end"][0]
    if start & 7 or end-start != size or not 0x80000000 <= start < end <= 0x80800000:
        raise ValueError("invalid backing for " + name)
    blobs = [data[start-addr:end-addr] for addr, length, data in sections.values()
             if data is not None and addr <= start < end <= addr+length]
    if len(blobs) != 1 or len(blobs[0]) != size:
        raise ValueError("missing or ambiguous linked instructions for " + name)
    return dict(start=start, end=end, pc=pc, tag=tag), blobs[0]


def verify_q4s(sections, symbols, root, program):
    variant, digest = q4s_choice(program)
    found, embedded = linked_image(sections, symbols, "q4s", q4s=variant)
    donor = (Path(root) / Q4S_ARTIFACTS[variant][0]).read_bytes()
    if donor != embedded:
        raise ValueError("linked instructions differ for Q4S " + variant)
    if digest is not None:
        result = subprocess.check_output(["zhash", "-"], input=embedded).decode().split()
        if not result or result[0] != digest:
            raise ValueError("linked Q4S hash differs for " + variant)
    return found


def linked_fold(sections, symbols, expected=None):
    """The paired kernels share an RSP digest. Resolve the CPU call separately."""
    table = symbols.get("tb_pk_value_parts")
    folds = [a for label, (a, size) in symbols.items()
             if label.split(".")[0] == "tb_pk_value_fold" and size]
    if not table and not folds:
        return None
    if not table or table[0] % 16 or table[1] != 1024:
        raise ValueError("missing or unaligned V fold table")
    start, end = table[0], table[0] + table[1]
    if not 0x80000000 <= start < end <= 0x80800000:
        raise ValueError("V fold table outside RDRAM")
    if expected is not None and tuple(expected) != (start, end):
        raise ValueError("V fold table moved outside selected binding")
    if any(start < a+n and a < end for label, (a,n) in symbols.items()
           if n and label != "tb_pk_value_parts"):
        raise ValueError("V fold table overlaps another linked object")
    base, length, code = sections[".text"]
    addr, size = symbols["tb_pk_project"]
    if (len(folds) != 1 or not base <= folds[0] < base+length or
            not base <= addr < addr+size <= base+length):
        raise ValueError("missing executable V fold or project")
    jal = (0x0c000000 | ((folds[0] >> 2) & 0x03ffffff)).to_bytes(4, "big")
    if not any(code[i:i+4] == jal for i in range(addr-base, addr+size-base, 4)):
        raise ValueError("no V fold call in tb_pk_project")
    return start, end


def verify_value(sections, symbols, root, program):
    found, embedded = linked_image(sections, symbols, "q8")
    choice = value_choice(program)
    table = linked_fold(sections, symbols, program.get("v_fold_table"))
    if (choice == V_FOLD) != bool(table):
        raise ValueError("V fold dispatch differs from selected program")
    if choice == V_STOCK:
        donor = Path(root) / IMAGES["q8"][3]
        expected = "1588ad969b2b61a2a20d13ba2fbdae82b4a9078f7608d1a198d3908d7014c6e0"
    else:
        donor, expected = Path(V_PAIR_BIN), V_PAIR_ZHASH
    digest = subprocess.check_output(["zhash", "-"], input=embedded).decode().split()
    if not digest or digest[0] != expected or embedded != donor.read_bytes():
        raise ValueError("linked V kernel differs from plan")
    return found


def verify_link(sections, symbols, root, *, program=None):
    """Use joint_state_link.image on the SDK host. Compare embedded bytes in place."""
    result = {}
    strip = strip_choice(program or {})
    for name, (_, _, _, binary) in images(strip, q4s_choice(program or {})[0]).items():
        if name == "q8" and program and "v_kernel" in program:
            result[name] = verify_value(sections, symbols, root, program)
        elif name == "q4s":
            result[name] = verify_q4s(sections, symbols, root, program or {})
        else:
            result[name], embedded = linked_image(sections, symbols, name, strip=strip)
            if name == "strip" and strip == "scheduled":
                digest = subprocess.check_output(["zhash", "-"], input=embedded).decode().split()
                if not digest or digest[0] != STRIP_ZHASH:
                    raise ValueError("linked scheduled head strip hash differs")
            base = Path(".") if name == "strip" and strip == "scheduled" else Path(root)
            if embedded != (base / binary).read_bytes():
                raise ValueError("linked instructions differ for " + name)
    for name, size in (("q4_constants", 16), ("q6_constants", 32)):
        base, length = symbols[name]
        if base & 7 or length != size:
            raise ValueError("invalid constants for " + name)
    return result


def layout(strip="stock", q4s="q"):
    from codesign.tick_e2e.imem_paging import Window
    from codesign.tick_e2e.joint_homes import Page
    windows = (Window("low", 0, 2048), Window("upper", 2048, 2048))
    pages = tuple(Page(name, "tb_pk_"+name+"_start", size,
                       "upper" if name == "head" else "low", pc,
                       "head_begin" if name == "head" else "mismatch")
                  for name, (size, pc, _, _) in images(strip, q4s).items())
    return windows, pages


def dmem(page, width, *, q6_down=False):
    """Half-open byte ranges required by one invocation. Head width is capacity."""
    from joint_strip_v8 import footprint
    config = (0xfc0, 0xfd0)
    if page in ("q4", "q4s"):
        ranges = footprint("stock" if page == "q4" else "strip", width)["dmem"]
    elif ((page, width) in (("q6", 512), ("strip", 768))
          or (page, width) == ("strip", 512) and q6_down):
        ranges = dict(activation=(0, 0x120), weight=(0x240, 0x8c0),
                      raw=(0xf60, 0xf80), constants=(0xfa0, 0xfc0), config=config)
        if page == "strip":
            ranges.update(alternate_weight=(0x8c0, 0xf40), alternate_raw=(0xf40, 0xf60))
    elif (page, width) == ("q8", 768):
        ranges = dict(weight=(0, 0x800), activation=(0x800, 0xa00), raw=(0xa00, 0xb00))
    elif (page, width) == ("head", 832):
        ranges = dict(scores=(0, 0xd00), lookahead=(0xd00, 0xd20), partial=(0xd40, 0xd70),
                      preserved_q6=(0xfa0, 0xfc0), config=config)
    else:
        raise ValueError("unsupported linked DMEM shape")
    end = 0
    for lo, hi in sorted(ranges.values()):
        if not end <= lo < hi <= 4096:
            raise ValueError("DMEM collision or overflow")
        end = hi
    return ranges


def _requests(epoch, mask, *, q6_down="stock"):
    """One request per projection, including every consumer of a shared band."""
    if epoch == (("head", 308),):
        for i in range(308):
            # Begin always uploads the selector. Later visits execute it.
            seq = ("head", "strip") if i == 0 else ("strip",)
            if (i+1) % 8 == 0 or i == 307:
                seq += ("head",)
            yield "head", seq
        return
    roles = {role for role, _ in epoch}
    if not roles or (len(roles) > 1 and not roles <= {"gate", "up"}):
        raise ValueError("missing matrix drain or invalid epoch")
    for role, count in epoch:
        if type(count) is not int or count <= 0:
            raise ValueError("expected positive projection count")
        if role in Q4_ROLES:
            page = "q4s" if mask & (1 << Q4_ROLES.index(role)) else "q4"
        elif role == "down_q6" and q6_down == "scheduled":
            page = "strip"
        elif role in FIXED:
            page = FIXED[role]
        else:
            raise ValueError("unsupported role or head geometry")
        for _ in range(count):
            yield role, (page,)


def replay(epochs, q4s_mask, *, strip="stock", q4s="q", q6_down="stock"):
    """Return joint_homes catalog and visit order for a fixed role selection.

    Epochs are ordered sequences of (role, project calls). Each ends in a
    successful tb_pk_drain. Never seed the next wave with the previous tag.
    """
    from codesign.tick_e2e.joint_homes import catalog, page_actions
    from codesign.tick_e2e.joint_programs import choose_program
    if type(q4s_mask) is not int or not 0 <= q4s_mask < 1 << len(Q4_ROLES):
        raise ValueError("expected a six-bit Q4 strip role mask")
    if q4s == "qw" and q4s_mask != (1 << len(Q4_ROLES)) - 1:
        raise ValueError("Q4W requires all Q4 strip roles")
    if q6_down not in ("stock", "scheduled") or (q6_down == "scheduled" and strip != "scheduled"):
        raise ValueError("Q6D requires the scheduled strip backing")
    if q6_down == "scheduled" and q4s != "qw":
        raise ValueError("Q6D requires the Q4W backing")
    windows, pages = layout(strip, q4s)
    visits, drains = [], []
    offset = 0
    for index, epoch in enumerate(epochs):
        rows = list(_requests(tuple(epoch), q4s_mask, q6_down=q6_down))
        program = choose_program("v8", windows, pages, (((seq, None),) for _, seq in rows))
        for event in page_actions(program):
            i, name = event["request"], event["id"]
            role = rows[i][0]
            op = "head_begin" if name == "head" and i == 0 else (
                "scan" if name == "head" else "project")
            visits.append(dict(event, epoch=index, request=offset+i, role=role, op=op,
                               constants=CONSTANTS.get(name, 0) if event["load"] else 0))
        offset += len(rows)
        drains.append(dict(epoch=index, after=offset-1, invalidate="low"))
    if not drains:
        raise ValueError("empty SP schedule")
    return dict(q4s_mask=q4s_mask, pages=catalog(program), visits=visits, drains=drains)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
