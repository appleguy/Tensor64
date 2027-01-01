"""Where RSP programs sit in RDRAM: alignment rule for new plans, price for recorded builds."""

from geometry import PlacementError

ALIGN, ROW = 64, 2048


def from_symbols(symbols, loads=None):
    """Pair linked NAME_start / NAME_end symbols; loads maps NAME to (first, later) reload counts."""
    loads = loads or {}
    images = []
    for symbol, address in sorted(symbols.items(), key=lambda item: (item[1], item[0])):
        name = symbol.removesuffix("_start")
        end = symbols.get(name + "_end")
        if name != symbol and end is not None and end > address:
            first, later = loads.get(name, (0, 0))
            images.append(dict(name=name, address=address, bytes=end-address, first=first, later=later))
    return images


def faults(image):
    """A small table needs only its natural alignment; a program needs a full 64 B start."""
    address, size = image["address"], image["bytes"]
    if size < 1:
        raise PlacementError(f"empty program image {image['name']}")
    need = min(ALIGN, 1 << (size-1).bit_length())
    found = []
    if address % need:
        found.append(f"starts {address % need} B past a {need} B boundary")
    if size <= ROW and address // ROW != (address+size-1) // ROW:
        found.append("crosses an RDRAM row it could fit in")
    return found


def reload_cost(layout, machine):
    """Return first and later token ms, and the faults that have no price.

    New plans must have no fault. A recorded build replays with the measured cost.
    """
    first = later = 0.
    unpriced = []
    for image in layout.get("programs", ()):
        found = faults(image)
        if not found:
            continue
        if not layout.get("recorded"):
            raise PlacementError(f"program image {image['name']} " + " and ".join(found))
        price = machine.get("program_reload", {})
        if price and image["address"] % 32 == 16 and image["bytes"] >= price["min_bytes"]:
            first += image.get("first", 0) * price["extra_us"] / 1000
            later += image.get("later", 0) * price["extra_us"] / 1000
        else:
            unpriced.append(image["name"])
    return first, later, unpriced
