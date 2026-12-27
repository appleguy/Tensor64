"""Optional, frozen VI transport sensitivity for two v6 PI destinations."""
from dataclasses import dataclass

from .sc64_tail.window_pi import FIELD, HALF, MIB, transfer
from .v6_window import BAND

PERIOD = FIELD*HALF
# The matched experiment exchanged four 52,224 B bands in each region.
QUARTETS = tuple(tuple(base + i*0xe000 for i in range(4)) for base in (MIB,2*MIB))
ORIGINS = (0x244080,0x344080)


@dataclass(frozen=True)
class Placement:
    """Physical offsets in RDRAM. The caller supplies unoccupied arena ranges.

    By default only the matched .13.3 destinations and origins qualify.
    An explicit prior extends the same one-MiB rule to unsupported regions.
    """
    fit: dict
    origin: int
    slots: tuple
    arenas: tuple
    prior: bool = False
    guard: int = 16
    frame_bytes: int = 320*256*2

    def __post_init__(self):
        if (len(self.slots)!=2 or type(self.guard) is not int or self.guard < 0 or
                type(self.origin) is not int or self.origin < 0 or self.frame_bytes <= 0 or
                self.origin+self.frame_bytes > 8*MIB):
            raise ValueError("invalid VI placement")
        if not self.matched and not self.prior:
            raise ValueError("unseen destination or origin needs explicit prior")
        if any(not 0 <= lo < hi <= 8*MIB for lo,hi in self.arenas):
            raise ValueError("invalid free arena")
        reserved = [(self.origin,self.origin+self.frame_bytes)]
        for addr in self.slots:
            lo,hi = addr-self.guard,addr+BAND+self.guard
            if type(addr) is not int or addr%8 or not any(a<=lo and hi<=b for a,b in self.arenas):
                raise ValueError("guarded PI destination outside free arena or unaligned")
            if any(a < hi and lo < b for a,b in reserved):
                raise ValueError("PI destination overlaps framebuffer or other slot")
            reserved.append((lo,hi))

    @property
    def matched(self):
        return self.origin in ORIGINS and all(any(a in q for q in QUARTETS) for a in self.slots)

    @property
    def reserved(self):
        # The base budget already includes both staging bands.
        return self.frame_bytes+4*self.guard

    def surcharge(self, at, ram, size):
        """Use the frozen excess term only. Keep .11 base PI, launch and join."""
        low = self.origin//MIB*MIB
        if ram+size <= low or ram >= low+MIB:
            return 0
        total = transfer(self.fit,0,at%PERIOD,ram,size,"placed",region=(low,low+MIB))
        return max(0, total-self.fit["intercept"]-size*self.fit["slope"])


def choices(fit, origin, candidates, arenas, *, prior=False, guard=16):
    """Enumerate ordered pairs. Even and odd bands need not cost the same."""
    for a in candidates:
        for b in candidates:
            if a == b:
                continue
            try:
                yield Placement(fit, origin, (a,b), arenas, prior=prior, guard=guard)
            except ValueError:
                continue
