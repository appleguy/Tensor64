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
