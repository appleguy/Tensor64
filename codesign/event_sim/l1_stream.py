"""Lossless PI scheduling using the R1 LUV image and explicit buffer lifetimes.

Simulation only. A panel can be re-cut at any complete 32-channel stripe in LUV v2.
A retained panel is fetched directly into its own slot. No through-copy and no bank
credit for a cache hit. Cross-token state contains one ID, invalid at discontinuities.
"""
from dataclasses import dataclass
from functools import partial
from . import l1_tick as T
from .l1_r1 import TILE
from .l1_rsp import PhysicalPanels


@dataclass(frozen=True)
class BufferPlan:
    banks: int = 2
    letter: str = ""
    matrix: str = "gate"
    parts: tuple = ()
    lookup_ticks: int = 144
    policy: str = "first"

    def __post_init__(self):
        if type(self.banks) is not int or not 2 <= self.banks <= 10:
            raise ValueError("invalid PI bank count")
        if self.letter not in ("", "A", "B", "C", "D", "E") or bool(self.letter) != bool(self.parts):
            raise ValueError("one expert letter must own all retained panels")
        if (self.matrix not in ("gate", "up", "down") or self.policy not in ("first", "sticky")
                or type(self.lookup_ticks) is not int or self.lookup_ticks < 0):
            raise ValueError("unsupported routing cache")
        if (type(self.parts) is not tuple or any(type(v) is not int or v < 0 for v in self.parts)
                or tuple(sorted(set(self.parts))) != self.parts):
            raise ValueError("retain unique, increasing panel indices")

    def replay(self, visits, previous=None):
        """Three current top-2 pairs for one letter. 0 fills, 1/2 hit, -1 bypasses.

        'first' always retains p0's first choice. 'sticky' keeps the actual hit
        (including second choice), replaces with first choice on each miss and
        carries the ID to the next token. Neither policy looks ahead.
        """
        if not self.parts or len(visits) != 3:
            raise ValueError("expected three visits to the selected letter")
        if previous is not None and (type(previous) is not int or not 0 <= previous < 29):
            raise ValueError("invalid incoming slot")
        keep = previous if self.policy == "sticky" else None
        events = []
        for p, pair in enumerate(visits):
            if len(pair) != 2 or any(isinstance(i, bool) or int(i) != i for i in pair):
                raise ValueError("top two IDs required")
            a,b = map(int, pair)
            if min(a,b) < 0 or max(a,b) >= 29 or a == b:
                raise ValueError("expected distinct expert IDs in range")
            if keep in (a,b):
                events.append(1 if keep == a else 2)
            elif p == 0 or self.policy == "sticky":
                events.append(0)
                keep = a
            else:
                events.append(-1)
        return tuple(events), keep


class Streaming(PhysicalPanels):
    def __init__(self, config, *, buffers, events, **kwargs):
        super().__init__(config, **kwargs)
        self.buffers, self.events = buffers, events
        if ((not buffers.parts and events) or (buffers.parts and len(events) != 3)
                or any(type(h) is not int or h not in (-1, 0, 1, 2) for h in events)):
            raise ValueError("unpriced or invalid cache events")
        if events and ((buffers.policy == "sticky" and -1 in events) or
                       (buffers.policy == "first" and (events[0] != 0 or 0 in events[1:]))):
            raise ValueError("events conflict with replacement policy")
        spans = self.mem["spans"]
        end = self.mem["rdram_high"]

        def reserve(name, size, alignment):
            nonlocal end
            start = (end+alignment-1)//alignment*alignment
            end = start+size
            if end > 7_597_480:
                raise ValueError("buffer plan exceeds RDRAM")
            spans[name] = (start, end)

        for i in range(2, buffers.banks):
            reserve(f"bank{i}", config.panel_tiles*TILE, 2048)
        width = (config.panel_tiles//8)*8
        if buffers.parts:
            reserve("cache_tag",64,16)
        for part in buffers.parts:
            tiles = min(width,128-part*width)
            if tiles <= 0:
                raise ValueError("projection has no such panel")
            reserve(f"keep{part}", tiles*TILE, 16)
        self.mem.update(rdram_high=end, rdram_margin=7_597_480-end)
        self.owners, self.held = {}, {}
        self.turn = 0

    def route(self, tag, x, experts):
        routed = super().route(tag, x, experts)
        if tag[-1] == self.buffers.letter:
            routed = self.cpu(tag+".tag", self.buffers.lookup_ticks, [routed], "cache_lookup")
        return routed

    def fetch(self, name, size, route):
        b, event, bank = self.buffers, None, None
        words = name.split(".")
        if (b.letter and len(words)==5 and words[1]==b.letter and words[2] in ("e0","e1")
                and words[3]==b.matrix and int(words[4]) in b.parts):
            event = self.events[int(words[0][1])]
            hit = event == 1+int(words[2][1])
            fill = event == 0 and words[2] == "e0"
            if hit or fill:
                bank = "keep"+words[4]
                start,stop = self.mem["spans"][bank]
                if stop-start != size or route is None:
                    raise ValueError("panel destination mismatch")
                if hit:
                    source = self.held.get(bank)
                    self.counts["retained_bytes"] += size
                    self.counts["retained_requests"] += 1
                    self.owners[bank] = name+".done"
                    return self.add(name+".reuse",0,(),[source,route],"retained",
                                    bank=bank, addr=start, bytes=size, route=route,
                                    incoming=source is None)
        if bank is None:
            bank = f"bank{self.turn % b.banks}"
            self.turn += 1
        start,stop = self.mem["spans"][bank]
        if not 0 < size <= stop-start:
            raise ValueError("panel overflows its buffer")
        # Consumer releases only when both compute and DMA finish. Distinct
        # ordinary banks rotate on misses only. The cartridge always serializes.
        source = self.issue_to(name, size, route, bank, self.owners.get(bank), addr=start)
        self.owners[bank] = name+".done"
        if bank.startswith("keep"):
            self.held[bank] = source
        return source


def simulate(config, *, buffers=BufferPlan(), events=(), refinement=128,
             path="fused", math="exact", extra_prep=False):
    factory = partial(Streaming, buffers=buffers, events=events, refinement=refinement,
                      path=path, math=math, extra_prep=extra_prep)
    result,schedule,graph = T.simulate(config, decoder=factory)
    removed = result["removal_delta_ms"]
    removed["cpu_only"] = removed.pop("cpu")
    removed["gemv_transaction"] = removed.pop("gemv")
    result["buffer_plan"] = dict(vars(buffers),events=events,path=path,math=math,
                                 extra_prep=extra_prep, layout="r1-luv-v2")
    return result,schedule,graph
