"""Physical byte ranges and allocation lifetimes for whole-token plans.

RDRAM uses canonical cached KSEG0 addresses. Cartridge addresses are PI bus
addresses. Static lease times are session milestones (integer ordinals):
0 = prefill, 1 = first decode, 2 = second decode and steady state.
An omitted endpoint means the lifetime is unbounded on that side.
"""
from dataclasses import dataclass
from math import inf
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
import homes


RDRAM = (0x80000400, 0x80800000)
CARTRIDGE = (0x10000000, 0x14000000)
CART_WINDOWS = ((0x10100000, 0x12000000), (0x12020000, 0x13FE0000))  # Free for data unless a description says otherwise.


class PlacementError(ValueError):
    """The requested placement cannot represent the guest's allocations."""


@dataclass(frozen=True)
class Lease:
    space: str
    address: int
    size: int
    name: str
    start: int = -inf
    end: int = inf

    @classmethod
    def from_dict(cls, row):
        return cls(row["space"], row["address"], row["bytes"], row["name"],
                   row.get("start", -inf), row.get("end", inf))


@dataclass(frozen=True)
class Landing:
    """Guest ring stride is logical; each block has its own physical address."""
    blocks: tuple
    stride: int
    fit: int
    alignment: int = 16
    queue_depth: int | None = None

    @property
    def ring_bytes(self):
        return len(self.blocks) * self.stride

    def reserve(self, cursor, size):
        padding = (-size) % self.alignment
        size += padding
        if size > self.fit:
            raise PlacementError(f"PI packet of {size} bytes exceeds landing fit {self.fit}")
        index, offset = divmod(cursor, self.stride)
        if offset + size > self.fit:
            index, offset = index + 1, 0
        return (index * self.stride + offset + size,
                self.blocks[index % len(self.blocks)] + offset, size)


def _inside(windows, address, size):
    return size > 0 and any(lo <= address and address + size <= hi for lo, hi in windows)


# Ledger window boundaries use the same reply milestones as linked leases.
EPOCH = {"prefill": 0, "first decode": 1, "second decode": 2}


def reservation_rows(fixed):
    """Recognize reservations among ordinary fixed allocations."""
    keys = {"windows", "cpu_ms", "rsp_ms", "max_delay_ms"}
    return [row for row in fixed if keys.intersection(row)]


def reservations(fixed):
    """Validate the ledger rows and normalize their half-open reply windows."""
    result, names = [], set()

    def endpoint(value, default):
        if value is None:
            return default
        if type(value) is int and value in EPOCH.values():
            return value
        if isinstance(value, str) and value in EPOCH:
            return EPOCH[value]
        raise PlacementError(f"unknown reservation window endpoint {value!r}")

    for row in reservation_rows(fixed):
        name = row.get("name")
        space, size = row.get("space"), row.get("bytes")
        if (not isinstance(name, str) or not name or name in names or space not in ("ram", "cart")
                or type(size) is not int or size <= 0
                or "address" in row and type(row["address"]) is not int):
            raise PlacementError(f"invalid or duplicate reservation {name!r}")
        names.add(name)
        for field in ("cpu_ms", "rsp_ms", "max_delay_ms"):
            value = row.get(field, 0)
            if type(value) not in (int, float) or not 0 <= value < inf:
                raise PlacementError(f"reservation {name}: invalid {field}")
        windows = row.get("windows")
        if not isinstance(windows, (tuple, list)) or not windows:
            raise PlacementError(f"reservation {name}: missing windows")
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in windows):
            raise PlacementError(f"reservation {name}: expected [start, end] windows")
        spans = sorted((endpoint(lo, -inf), endpoint(hi, inf)) for lo, hi in windows)
        if any(lo >= hi for lo, hi in spans) or any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise PlacementError(f"reservation {name}: empty or overlapping windows")
        result.append((row, spans))
    return result


def unoccupied(windows, leases):
    """Subtract address extents, preserving each original address window."""
    free = list(windows)
    for lease in leases:
        start, end = lease.address, lease.address + lease.size
        free = [(a, b) for lo, hi in free for a, b in
                ((lo, min(hi, start)), (max(lo, end), hi)) if a < b]
    return free


def reserve(windows, requested, occupied=()):
    """Choose addresses around live leases. Disjoint lifetimes may share bytes."""
    result = []
    for row, spans in sorted(requested, key=lambda request: (
            "address" not in request[0], -request[0]["bytes"])):
        space, size, name = row["space"], row["bytes"], row["name"]
        conflicts = [lease for lease in (*occupied, *result) if lease.space == space and
                     any(lo < lease.end and lease.start < hi for lo, hi in spans)]
        free = unoccupied(windows[space], conflicts)
        if "address" in row:
            address = row["address"]
        else:
            align = 16 if space == "ram" else 512
            address = max(((hi-size)//align*align for lo, hi in free
                           if (hi-size)//align*align >= lo), default=-1)
        if not _inside(free, address, size):
            raise PlacementError(f"reservation {name}: {size} bytes do not fit in {space}")
        result.extend(Lease(space, address, size, name, lo, hi) for lo, hi in spans)
    return result


@dataclass(frozen=True)
class Geometry:
    windows: dict
    landing: Landing
    pages: tuple
    leases: tuple

    def validate(self):
        for space, bounds in (("ram", RDRAM), ("cart", CARTRIDGE)):
            if any(not _inside([bounds], lo, hi-lo) for lo, hi in self.windows[space]):
                raise PlacementError(f"{space} window outside physical address space")

        ring = self.landing
        if (not ring.blocks or ring.alignment <= 0 or
                ring.alignment & (ring.alignment - 1) or
                not 0 < ring.fit <= ring.stride or
                ring.stride % ring.alignment or
                any(a % ring.alignment for a in ring.blocks) or
                (ring.queue_depth is not None and ring.queue_depth <= 0)):
            raise PlacementError("invalid landing stride, fit, alignment or queue depth")
        rows = list(self.leases)
        rows.extend(Lease("ram", a, ring.fit, f"landing {i+1}")
                    for i, a in enumerate(ring.blocks))
        rows.extend(Lease("cart", a, z, f"page {i+1}")
                    for i, (a, z) in enumerate(self.pages))
        for lease in rows:
            if (lease.space not in self.windows or lease.start >= lease.end or
                    not _inside(self.windows[lease.space], lease.address, lease.size)):
                raise PlacementError(f"{lease.name} outside usable {lease.space} or has empty lease")
        for space in self.windows:
            occupied = [(r.address, r.address+r.size, r.start, r.end, r.name)
                        for r in rows if r.space == space]
            bad = homes._disjoint(occupied, space)
            if bad:
                raise PlacementError(bad[0])

    def check_schedule(self, plan):
        """Use the same physical allocations when scoring and when exporting."""
        for transfer in (*plan["transfers"], *plan.get("initial_landings", ())):
            if not _inside([(a, a+self.landing.fit) for a in self.landing.blocks],
                           transfer["to"], transfer["bytes"]):
                raise PlacementError("PI destination crosses its landing block")
        for transfer in plan["transfers"]:
            if not _inside(self.windows["cart"], transfer["source"], transfer["bytes"]):
                raise PlacementError("PI source outside the cartridge")
        for read in plan["reads"]:
            a, z = self.pages[read["page"]]
            if not _inside([(a, a+z)], read["to"], read["bytes"]):
                raise PlacementError("SD read crosses its page")
        errors = homes.check(dict(plan, memory={
            space: [(*w, "") for w in windows] for space, windows in self.windows.items()
        }))
        if errors:
            raise PlacementError(f"{len(errors)} violations: {errors[:2]}")
