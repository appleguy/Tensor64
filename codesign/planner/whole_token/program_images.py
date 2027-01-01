"""Where RSP programs sit in RDRAM: placement notes, and a price only where one was measured."""

ALIGN, ROW = 64, 2048


def from_transfers(transfers, symbols=None, later_tokens=1):
    """Images really sent to the RSP: recorded (RDRAM address, bytes, token) program loads.

    later is the mean per later token. Symbols only name an address; a linked image that was never sent does not appear.
    """
    names = {address: name for name, address in sorted((symbols or {}).items(), reverse=True)}
    counts = {}
    for address, size, token in transfers:
        row = counts.setdefault((address, size), [0, 0])
        row[token > 0] += 1
    return [dict(name=names.get(address, f"{address:#x}"), address=address, bytes=size,
                 first=first, later=later/later_tokens)
            for (address, size), (first, later) in sorted(counts.items())]


def faults(image):
    """A small table needs only its natural alignment; a program should touch no extra row."""
    address, size = image["address"], image["bytes"]
    if size < 1:
        raise ValueError(f"empty program image {image['name']}")
    need = min(ALIGN, 1 << (size-1).bit_length())
    found = []
    if address % need:
        found.append(f"starts {address % need} B past a {need} B boundary")
    rows = (address+size-1) // ROW - address // ROW + 1
    if rows > -(-size // ROW):
        found.append(f"touches {rows} RDRAM rows, {-(-size // ROW)} would do")
    return found


def reload_cost(layout, machine):
    """Return first and later token ms, and the loaded images whose placement has no price.

    An image is charged only under machine["program_reload"][name], in extra us a load.
    """
    first = later = 0.
    unpriced = []
    for image in layout.get("programs", ()):
        loads = image.get("first", 0), image.get("later", 0)
        if not any(loads) or not faults(image):
            continue
        price = machine.get("program_reload", {}).get(image["name"])
        if price is None:
            unpriced.append(image["name"])
        else:
            first += loads[0] * price["extra_us"] / 1000
            later += loads[1] * price["extra_us"] / 1000
    return first, later, unpriced
