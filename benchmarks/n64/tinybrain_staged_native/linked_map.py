"""Export a V6 wave guest's linked allocation map, without changing guest code."""

import json
from pathlib import Path
import re
import struct
import subprocess

RAM = (0x80000400, 0x80800000)
CART = (0x10000000, 0x14000000)
STRIDE = 65536


def read_json(path):
    return json.loads(Path(path).read_text())


def option(flags, flag):
    return flags[flags.index(flag) + 1] if flag in flags else None


def nm_symbols(text):
    result = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) in (3, 4) and re.fullmatch(r"[0-9a-fA-F]+", fields[0]):
            addr = int(fields[0], 16) & 0xffffffff
            size = int(fields[1], 16) if len(fields) == 4 else 0
            result.setdefault(fields[-1], []).append((addr, size))
    return result


def dump_bytes(text):
    memory = {}
    for line in text.splitlines():
        # GNU objdump -s prints up to four groups before the ASCII column.
        match = re.match(r"^ ([0-9a-f]+) (.{35})", line)
        if match:
            start = int(match[1], 16) & 0xffffffff
            memory.update(enumerate(bytes.fromhex(match[2]), start))
    return memory


def remaining(bounds, spans):
    """Return the gaps, rejecting overlapping or out-of-window allocations."""
    lo, end = bounds
    for start, stop in sorted(spans):
        if not lo <= start < stop <= end:
            raise ValueError(f"overlap or out of bounds: {lo:#x}, {start:#x}..{stop:#x}")
        if lo < start:
            yield lo, start
        lo = stop
    if lo < end:
        yield lo, end


def export(nm, rodata, case, *, build, source, flags, revision, card, order,
           fit, page_count, stream=None, output_lba=None, water=None,
           reported_free=None, packet_bytes=None, row_sectors=None, rows_bytes=None,
           control=False):
    symbols = nm_symbols(nm)
    data = dump_bytes(rodata)

    def symbol(name):
        return next(iter(set(symbols[name]))) if len(set(symbols[name])) == 1 else ambiguous(name)

    def values(name, fmt):
        start, size = symbol(name)
        return list(struct.iter_unpack(">" + fmt, bytes(data[a] for a in range(start, start+size))))

    homes, fixed, leases, unknown = [], [], [], []

    def add(rows, name, space, address, size, **fields):
        if size:
            key = "object" if rows is homes else "name"
            rows.append({key: name, "space": space, "address": address, "bytes": size, **fields})

    def span(rows, name, space, bounds, **fields):
        a, b = bounds
        add(rows, name, space, a, b-a, **fields)

    def occupied(space):
        return [(r["address"], r["address"]+r["bytes"])
                for r in homes + fixed + leases if r["space"] == space]

    # The first two ring blocks are the packet buffer and the second precision
    # landing. The tail of each belongs to the encompassing linked allocation.
    blocks = [] if control else [symbol("buffer")[0], symbol("hp_second")[0]]
    if "vs_more" in symbols:
        base, size = symbol("vs_more")
        if size % fit:
            raise ValueError("vs_more does not contain a whole number of landing blocks")
        blocks.extend(range(base, base+size, fit))
    landing = (dict(blocks=blocks, stride=STRIDE, fit=fit, alignment=8, queue_depth=64)
               if blocks else None)
    if control:
        unknown.append("Control guest uses the legacy reader; its ring and page ABI are unresolved.")
    ram_ring = [(a, a+fit) for a in blocks]

    # vs_start initializes the first two page addresses from vs_guards. It
    # then uses the paired, now-empty resident slots in ascending slot order.
    guard = [] if control else [a for a, in values("vs_guards", "I")]
    pages = [[a+4, b-a-4] for a, b in zip(guard[::2], guard[1::2])]
    bases = [a for a, in values("mr_base", "I")]
    sizes = [a for a, in values("mr_size", "I")]
    counts = [a for a, in values("mf_length", "B")]
    starts = [a for a, in values("mr_start", "I")]
    down = values("mf_down", "II")
    b2 = "tb_prefix" in symbols
    if b2:
        from two_blocks import linked_experts
        linked_experts(values, lambda *args, **kwargs: add(homes,*args,**kwargs))
    for slot, (a, size, count) in enumerate(zip(bases, sizes, counts, strict=True)):
        if b2:
            continue
        if pages and size == 2*pages[0][1] and count == 0 and not down[slot][0]:
            pages.append([a, size])
        elif size and count:
            add(homes, f"expert_front.slot.{slot}", "cart", a, size,
                acquire="layer_prefill_rank", release="quiesced_handback")
        elif size:
            raise ValueError(f"unclassified cartridge slot {slot}")
    if not control and len(pages) != page_count + 2:
        raise ValueError("linked page count disagrees with the wave build")
    for slot, (a, size) in enumerate(down):
        add(homes, f"expert_down.slot.{slot}", "cart", a, size,
            acquire="first_natural_down_use_after_layer_prefill_rank", release="quiesced_handback")
    for slot, (a, size) in enumerate(zip(bases, sizes, strict=True)):
        if not b2 or a-4 not in guard:
            add(fixed, f"expert_slot.{slot}.guard.before", "cart", a-4, 4)
        if not b2 or a+size not in guard:
            add(fixed, f"expert_slot.{slot}.guard.after", "cart", a+size, 4)
    for slot, (a, size) in enumerate(down):
        if a:
            add(fixed, f"expert_down.{slot}.guard.before", "cart", a-4, 4)
            add(fixed, f"expert_down.{slot}.guard.after", "cart", a+size, 4)
    for i, a in enumerate(guard):
        add(fixed, f"page.guard.{i}", "cart", a, 4)

    packed_base, _ = symbol("jpk_store")
    attention_names = {tuple(row["original_cart_range"]): row["id"]
                       for row in case["rdram"]["allocations"]}
    attention_card_sizes = {
        row["first_lba"] + i * row["band_step"]: row.get("card_bytes", row["padded_bytes"])
        for layer in (order or {}).get("attention", [])
        for row in layer.values() if isinstance(row, dict) and "first_lba" in row
        for i in range(row["bands"])
    }
    for lba, cart, offset, size in values("jpk_bands", "IIII"):
        name = attention_names.get((cart, cart+size), f"attention.lba.{lba}")
        at = packed_base+offset
        original = name + ".card"
        card_copy = {}
        if lba in attention_card_sizes:
            add(homes, original, "card", lba*512, attention_card_sizes[lba])
            card_copy["copy_of"] = original
        add(homes, name, "ram", at, size, acquire="prefill.join_restore",
            release="quiesced_handback", **card_copy)
        add(fixed, name+".guard.before", "ram", at-4, 4)
        add(fixed, name+".guard.after", "ram", at+size, 4)

    dense_base, _ = symbol("jd_store")
    for offset, _, start, size in values("jd_extents", "IIII"):
        name = f"dense.file_offset.{offset}"
        at = dense_base+start
        add(homes, name, "ram", at, size, acquire="first_join_restore",
            release="quiesced_handback")
        add(fixed, name+".guard.before", "ram", at-4, 4)
        add(fixed, name+".guard.after", "ram", at+size, 4)

    for name in ("kv_rows", "pv_store", "pv_input", "vs_heads"):
        if name in symbols:
            add(fixed, name, "ram", *symbol(name))
    if output_lba is not None and rows_bytes is not None:
        add(homes, "output.rows", "card", output_lba*512, rows_bytes)
    else:
        unknown.append("Output rows on SD: no bound preview LBA.")
    if stream is not None:
        count, at, _ = stream
        add(homes, "output.stream", "cart", at, count*packet_bytes,
            acquire="first_output_load", release="quiesced_handback")
        add(homes, "output.stream.source", "card",
            (output_lba+row_sectors)*512, count*packet_bytes)
    cart_plan = case["cart"]
    for i, bounds in enumerate(cart_plan["fixed_dense_payload_ranges"]):
        span(homes, f"dense_cart.floorplan_extent.{i}", "cart", bounds)
    unknown.extend([
        "Individual attention and dense identities within coalesced cartridge floorplan extents.",
        "Layer/rank resident expert slots are linked; concrete expert assignment is determined by prefill.",
        "Packet order within and across dynamically routed waves; card_order gives the linked per-layer card groups.",
        "Exact phase boundaries for runtime fills and scratch aliases; acquire/release labels are guest milestones.",
    ])

    # Partition linked static storage at BSS boundaries and at extracted
    # subobjects. Unlabelled bytes are still charged to their linked section.
    bss_start, _ = symbol("__bss_start")
    bss_end, _ = symbol("__bss_end")
    ram_spans = occupied("ram") + ram_ring
    for section, bounds in (("linked.program_and_data", (RAM[0], bss_start)),
                            ("linked.bss", (bss_start, bss_end))):
        inside = [(max(a, bounds[0]), min(b, bounds[1])) for a, b in ram_spans
                  if a < bounds[1] and b > bounds[0]]
        for i, gap in enumerate(remaining(bounds, inside)):
            span(fixed, f"{section}.{i}", "ram", gap)
    if water is not None:
        if water["bss"] != bss_end:
            raise ValueError("WATER receipt and linked BSS end disagree")
        span(fixed, "heap.prefix_through_sampled_high_water", "ram", (bss_end, water["heap"]))
        span(fixed, "stack_and_sdk_top_reservation", "ram", (water["limit"], RAM[1]))
        ram_free = [(water["heap"], water["limit"])]
        unknown.append("Heap object boundaries and individual stack frames: WATER provides only arena bounds and sampled SP.")
    else:
        ram_free = []
        span(fixed, "runtime.heap_and_stack_unresolved", "ram", (bss_end, RAM[1]))
        unknown.append("Heap consumption, free RDRAM and stack bounds require a matched WATER receipt.")
    add(fixed, "low_memory_sdk_and_interrupt_vectors", "ram", 0x80000000, 0x400)

    cart_pages = [(a, a+z) for a, z in pages]
    cart_free = [(r["start"], r["end"]) for r in cart_plan["free_spans"]]
    if b2:
        for a,n in pages:
            if n*2 == 3*pages[0][1]:
                wide = 2*pages[0][1]
                cart_free.append((a+n+4,a+wide))
        cart_free.sort()
    removed_free = []
    if reported_free is not None and sum(b-a for a, b in cart_free) != reported_free["cart"]:
        unknown.append("Floorplan free spans do not resolve the runtime SDRAM free count.")
    # Some floorplan holes are claimed by generated code (e.g. a moved page).
    # Check those against the linked allocations before reporting them as free.
    for a, b in occupied("cart") + cart_pages:
        removed_free.extend((max(a, lo), min(b, hi)) for lo, hi in cart_free
                            if lo < b and hi > a)
        cart_free = [(max(a_free, lo), min(b_free, hi))
                     for a_free, b_free in cart_free
                     for lo, hi in ((CART[0], a), (b, CART[1]))
                     if max(a_free, lo) < min(b_free, hi)]
    named_cart = occupied("cart") + cart_pages + cart_free
    for name, bounds in cart_plan["modeled_runtime_reserved_ranges"].items():
        a, b = bounds
        covered = [(max(a, x), min(b, y)) for x, y in named_cart if x < b and y > a]
        for i, gap in enumerate(remaining((a, b), covered)):
            span(fixed, f"cart.{name}.{i}", "cart", gap)
        named_cart = occupied("cart") + cart_pages + cart_free
    for i, gap in enumerate(remaining(CART, named_cart)):
        span(fixed, f"cart.floorplan_unattributed.{i}", "cart", gap)
    unknown.append("Cart floorplan residual includes unattributed reservations, padding and unused bytes outside the floorplan's declared free spans.")

    free = {"ram": ram_free, "cart": cart_free}
    counted = {space: sum(b-a for a, b in ranges) for space, ranges in free.items()}
    if water is None:
        counted["ram"] = None
    for space, bounds, dedicated in (("ram", (0x80000000, RAM[1]), ram_ring),
                                     ("cart", CART, cart_pages)):
        if list(remaining(bounds, occupied(space) + dedicated + free[space])):
            raise ValueError(f"incomplete {space} accounting")
    if reported_free:
        for space in counted:
            if counted[space] != reported_free[space]:
                unknown.append(f"{space}: exported free spans disagree with TBDS,FREE.")

    return dict(schema="ground.layout.v1", build=build, source=source, revision=revision,
                flags=flags, card_description=card, windows=dict(ram=[RAM], cart=[CART]),
                homes=homes, fixed=fixed, landing=landing, pages=pages, leases=leases,
                card_order=(order or {}).get("expert_layers", []),
                groups=[dict(layer=i, slots=list(range(a, b)))
                        for i, (a, b) in enumerate(zip(starts, starts[1:]))],
                free=free, free_bytes=counted, reported_free_bytes=reported_free,
                cart_floorplan_free_claimed_by_link=sorted(removed_free), unknown=unknown)


def ambiguous(name):
    raise ValueError(f"ambiguous linked symbol {name}")


def revision_for(path):
    result = subprocess.run(
        ["git", "-C", str(path.parent), "log", "-1", "--format=%H", "--", path.name],
        capture_output=True, text=True, check=False)
    return result.stdout.strip() or None


def write_linked(build_api, flags, *, control, fit, page_count, stream, output_lba,
                 packet_bytes, row_sectors, rows_bytes):
    """Called after the guest builder returns, including its link checks."""
    bundle = Path(option(flags, "--bundle")).resolve()
    layout = Path(option(flags, "--layout")).resolve()
    output = Path(option(flags, "--output")).resolve()
    description = (bundle.parent / read_json(bundle)["inputs"]["model-description"]).resolve()
    card_order = option(flags, "--read-order")
    order = read_json(card_order) if card_order else None
    target = build_api.NAME
    elf = f"build/{target}.elf"
    plan = read_json(layout)
    remote = build_api.remote
    nm = remote("cat", f"build/{target}.nm", directory=output, capture=True)
    rodata = remote(f"{build_api.SDK}/bin/mips64-elf-objdump", "-s", "-j", ".rodata",
                    elf, directory=output, capture=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True,
                              capture_output=True).stdout.strip()
    document = export(
        nm, rodata, plan["cases"][plan["selected_case_id"]],
        build=output.name, source=dict(elf=str(output / elf), rebuilt=False),
        flags=flags, revision=revision,
        card=dict(path=str(description), commit=revision_for(description),
                  read_order=card_order),
        order=order, fit=fit, page_count=page_count, stream=stream,
        output_lba=output_lba, packet_bytes=packet_bytes,
        row_sectors=row_sectors, rows_bytes=rows_bytes, control=control)
    if card_order:
        commit = revision_for(Path(card_order).resolve())
        document["card_description"]["read_order_commit"] = commit
        if commit is None:
            document["unknown"].append("Read-order description has no recorded Git commit.")
    if document["card_description"]["commit"] is None:
        document["unknown"].append("Model description has no recorded Git commit.")
    name = target + ".linked-map.json"
    remote("tee", name + ".writing", data=json.dumps(document, indent=2)+"\n",
           directory=output, capture=True)
    remote("mv", "-f", name + ".writing", name, directory=output)
