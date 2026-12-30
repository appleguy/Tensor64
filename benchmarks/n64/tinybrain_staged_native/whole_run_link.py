"""Reproduce the measured executable, including its fixed linker slot."""
import json
import re
import shlex

STALE_WHOLE_LINK = 79


def recipe_flags(row):
    flags = ["--reference-rom", row["measured_reference"],
             "--whole-run-symbols", row["final_symbols"]]
    placement = row["text_placement"]
    if isinstance(placement, dict) and placement.get("schema") == "section-slot-v1":
        return flags + ["--section-slot", json.dumps(section_slot(placement))]
    if placement is not None:
        offset = placement.get("offset") if isinstance(placement, dict) else None
        if (type(offset) is not int or offset not in (0, 1024) or
                placement != dict(schema="b10-exec-down-v1", reservation=1024, offset=offset)):
            raise ValueError("unknown b10 exec_down placement")
        flags += ["--b10-exec-offset", str(offset)]
    return flags


def b10_link(args, sdk, *, offset):
    """Move only exec_down within a constant 0x680-byte slot on stock V."""
    from bank_link import redirect
    # Preserve the SDK's original order before and after exec_down. Both
    # variants put 1024 bytes of padding in the slot, split around the code.
    rows = f"""build/native.o(.text.*) build/v8_staged_file.o(.text.*)
        build/tinybrain.o(.text.v8_lookup .text.exec_lookup .text.exec_release
            .text.exec_drain .text.exec_project .text.route .text.exec_read
            .text.project_as.constprop.1 .text.jv_fetch_down .text.norm
            .text.fetch_projection .text.project_matrix)
        . = . + {offset:#x}; build/tinybrain.o(.text.exec_down)
        . = . + {1024-offset:#x}; *(.text.*)"""
    return _inject(redirect(args, sdk, [], before_ctors=True), rows)


def _inject(cmd, rows):
    i = cmd.index("staged") - 1
    marker = "awk -v insert="
    if cmd[i].count(marker) != 1 or cmd[i].count("{print insert}") != 1:
        raise ValueError("unexpected SDK linker stream")
    cmd[i] = cmd[i].replace(marker, "awk -v rows=" + shlex.quote(" ".join(rows.split())) +
                            " -v insert=").replace(
        "{print insert}", "{print insert} /^[[:space:]]*[*][(][.]text[.][*][)]/{print rows;next}")
    return cmd


def section_slot(spec):
    """An explicit input section within a constant capacity plus padding."""
    if not isinstance(spec, dict) or set(spec) != {
            "schema", "object", "prefix", "section", "alignment", "capacity",
            "reservation", "offset", "legal_offsets"} or spec["schema"] != "section-slot-v1":
        raise ValueError("unknown section slot")
    prefix = spec["prefix"]
    if (not isinstance(spec["object"], str) or not re.fullmatch(r"[A-Za-z0-9_]+[.]o", spec["object"])
            or not isinstance(prefix, list)
            or any(not isinstance(s, str) or not re.fullmatch(r"[.]text[.][A-Za-z_][.A-Za-z0-9_]*", s)
                   for s in [*prefix, spec["section"]])
            or len(set(prefix + [spec["section"]])) != len(prefix)+1):
        raise ValueError("invalid or duplicate input section")
    step, size, pad = spec["alignment"], spec["capacity"], spec["reservation"]
    legal = spec["legal_offsets"]
    if (not isinstance(legal, list) or any(type(x) is not int for x in
            [step, size, pad, spec["offset"], *legal]) or step < 4 or step & (step-1)
            or size <= 0 or size % step or pad < 0 or pad % step
            or any(x < 0 or x > pad or x % step for x in legal)
            or len(set(legal)) != len(legal) or spec["offset"] not in legal):
        raise ValueError("invalid section slot dimensions or offset")
    return spec


def _object_order(args, obj):
    rules = args[args.index("staged")+1]
    objects = re.search(r"^OBJECTS = [$][(]addprefix build/,([^)]+)[)]", rules, re.M)
    if not objects or obj not in objects[1].split():
        raise ValueError("slot object absent from SDK order")
    return objects[1].split()


def slot_link(args, sdk, *, spec, base=None):
    """Splice into the live SDK order, retaining an existing arena script."""
    from bank_link import redirect
    section_slot(spec)
    obj = spec["object"]
    order = _object_order(args, obj)
    before = " ".join("build/"+name+"(.text.*)" for name in order[:order.index(obj)])
    prefix = " ".join("build/"+obj+"("+name+")" for name in spec["prefix"])
    rows = f"""{before} {prefix}
        . = ALIGN({spec['alignment']}); __t64_slot_lo = .;
        . = . + {spec['offset']}; __t64_section_lo = .;
        KEEP(build/{obj}({spec['section']}))
        __t64_section_hi = .;
        . = __t64_slot_lo + {spec['capacity']+spec['reservation']};
        __t64_slot_hi = .; *(.text.*)"""
    cmd = base(args, sdk) if base else redirect(args, sdk, [], before_ctors=True)
    return _inject(list(cmd), rows)


def verify_slot(nm, spec):
    """Check linker boundaries against the actual function and its aligned slot."""
    section_slot(spec)
    name = spec["section"][6:]
    keys = ("__t64_slot_lo", "__t64_section_lo", "__t64_section_hi", "__t64_slot_hi", name)
    found = {}
    for line in nm.splitlines():
        fields = line.split()
        if fields and fields[-1] in keys:
            if fields[-1] in found:
                raise ValueError("ambiguous section slot symbol")
            found[fields[-1]] = fields
    if len(found) != len(keys) or len(found[name]) != 4 or found[name][2] not in ("T", "t"):
        raise ValueError("missing section slot symbol")
    if any(len(found[k]) != 3 or found[k][1] not in ("T", "t") for k in keys[:-1]):
        raise ValueError("expected unsized text markers for section slot")

    def address(key):
        value = int(found[key][0], 16)
        return value & 0xffffffff if value >> 32 == 0xffffffff else value

    lo, start, end, hi, actual = map(address, keys)
    size = int(found[name][1],16)
    if (not 0x80000000 <= lo <= start < end <= hi <= 0x80800000 or lo % spec["alignment"]
            or start != lo + spec["offset"] or hi-lo != spec["capacity"]+spec["reservation"]
            or actual != start or actual+size != end or size > spec["capacity"]):
        raise ValueError("linked symbol outside declared slot")
    indices = sorted({idx % 512 for idx in range(start//32, (end-1)//32+1)})
    return dict(section=spec["section"], slot=[hex(lo), hex(hi)],
                linked=[hex(start), hex(end)], indices=indices)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1


def data_slot(spec):
    """One unpriced CPU BSS object, within a fixed 2 KiB modeled row."""
    fields = {"schema", "object", "section", "symbol", "capacity", "alignment",
              "row_base", "reservation", "offset", "legal_offsets"}
    if (not isinstance(spec, dict) or set(spec) != fields or spec["schema"] != "data-slot-v1"
            or not isinstance(spec["object"], str) or not isinstance(spec["symbol"], str)
            or not re.fullmatch(r"[A-Za-z0-9_]+[.]o", spec["object"])
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", spec["symbol"])
            or spec["section"] != ".bss." + spec["symbol"]):
        raise ValueError("expected a named BSS data slot")
    row, step = spec["row_base"], spec["alignment"]
    size, pad, legal = spec["capacity"], spec["reservation"], spec["legal_offsets"]
    if (not isinstance(legal, list) or any(type(x) is not int for x in
            [row, step, size, pad, spec["offset"], *legal])
            or row % 2048 or not 0x80000000 <= row < 0x80800000
            or size <= 0 or size + pad != 2048 or step <= 0 or step & (step-1)
            or any(x < 0 or x > pad or (row+x) % step for x in legal)
            or len(set(legal)) != len(legal) or spec["offset"] not in legal):
        raise ValueError("invalid data slot geometry")
    return spec


def data_link(args, sdk, *, spec, base, inspect):
    """Replay object BSS order with the original hole, then append the row before __bss_end."""
    data_slot(spec)
    obj = spec["object"]
    order = _object_order(args, obj)
    name = spec["section"]
    sections = inspect(sdk + "/bin/mips64-elf-objdump", "-h", "build/" + obj)
    rows = ["build/" + x + "(.bss*)" for x in order[:order.index(obj)]]
    found = False
    for line in sections.splitlines():
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].startswith(".bss"):
            continue
        section = parts[1]
        # The SDK consumes plain .bss before the .bss* wildcard we replace.
        if section == ".bss":
            continue
        if not re.fullmatch(r"[.A-Za-z0-9_]+", section):
            raise ValueError("unexpected SDK BSS section name")
        if section != name:
            rows.append(f"build/{obj}({section})")
            continue
        align = 1 << int(parts[-1].removeprefix("2**"))
        if found or int(parts[2], 16) != spec["capacity"] or spec["alignment"] < align:
            raise ValueError("BSS input size or alignment mismatch")
        rows.append(f". = ALIGN({align}); . = . + {spec['capacity']};")
        found = True
    if not found:
        raise ValueError("missing BSS input section")
    rows.append(f"EXCLUDE_FILE (build/{obj}) *(.bss*)")
    tail = (f". = ABSOLUTE({spec['row_base']:#x}); __t64_data_lo = .; "
            f". = . + {spec['offset']}; KEEP(build/{obj}({name})) "
            f". = __t64_data_lo + 2048; __t64_data_hi = .;")
    cmd = list(base(args, sdk))
    i = cmd.index("staged") - 1
    if cmd[i].count("{print insert}") != 1:
        raise ValueError("unexpected SDK linker stream")
    rules = (' /^[[:space:]]*[*][(][.]bss[*][)]/{print "' + ' '.join(rows) + '";next}'
             ' /^[[:space:]]*__bss_end[[:space:]]*=/{print "' + tail + '"}')
    cmd[i] = cmd[i].replace("{print insert}", "{print insert}" + rules)
    return cmd


def verify_data_slot(nm, spec):
    data_slot(spec)
    row = spec["row_base"]
    symbol = spec["symbol"]
    wanted = {"__t64_data_lo": row, "__t64_data_hi": row+2048, "__bss_end": row+2048,
              symbol: row+spec["offset"]}
    missing = set(wanted)
    for line in nm.splitlines():
        f = line.split()
        if not f or f[-1] not in wanted:
            continue
        address = int(f[0], 16)
        if address >> 32 == 0xffffffff:
            address &= 0xffffffff
        if (f[-1] not in missing or len(f) not in (3, 4) or f[-2] not in ("b", "B")
                or address != wanted[f[-1]]
                or f[-1] == symbol and (len(f) != 4 or int(f[1], 16) != spec["capacity"])):
            raise ValueError("linked data slot mismatch")
        missing.remove(f[-1])
    if missing:
        raise ValueError("missing data slot symbols")
    return spec
