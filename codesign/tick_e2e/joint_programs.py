"""Resolve safe-point implementations before Tick prices the complete guest.

An option is a sequence of linked pages and its compute cost in CP0 ticks.
The adapter supplies only equivalent implementations. A page can implement
several operations. Only already-linked groupings are executable. Windows
are independent, and every program starts cold as in joint_homes.page_actions.
"""
from dataclasses import dataclass, replace
from .joint_homes import Program, page_actions
from . import placement
from .event_ir import Event, Graph


def legal_dmem(ranges, live=()):
    """A kernel owns the listed bytes through its halt and final DMA join."""
    live = tuple(live)
    if not ranges or any(not 0 <= a < b <= 4096 for a, b in live):
        raise ValueError("invalid live DMEM span or empty kernel view")
    event = Event("call", "rsp_command_opaque", (), ("rsp",), "linked SP footprint", "rsp.serial")
    # Status and command fields need not be as wide as a DMA unit.
    buffers = [placement.Buffer(key, b-a, 1, "call", "call", fixed_address=a)
               for key, (a, b) in ranges.items()]
    placement.verify(Graph((event,)), ["call"], buffers, 4096,
                     {b.name: b.fixed_address for b in buffers})
    return not any(a < y and x < b for a, b in ranges.values() for x, y in live)


@dataclass(frozen=True)
class Invocation:
    """One serialized call. Inputs are (physical RDRAM, DMEM, bytes) descriptors.

    External live intervals are half open through the final DMA join. List
    command and payload transfers here, excluding code-miss-only initializers.
    """
    page: str
    dmem: dict
    live: tuple = ()
    inputs: tuple = ()

    def __post_init__(self):
        # A reused option may have been constructed from one-shot iterators.
        object.__setattr__(self, "live", tuple(self.live))
        object.__setattr__(self, "inputs", tuple(tuple(t) for t in self.inputs))

    def bind(self):
        spans = tuple((key, (a, b)) for key, (a, b) in self.dmem.items())
        for src, dst, size in self.inputs:
            if (any(type(v) is not int or v % 8 for v in (src, dst, size))
                    or size <= 0 or not 0 <= src <= 0x800000-size
                    or not any(a <= dst and dst+size <= b for _, (a,b) in spans)):
                raise ValueError("invalid invocation input DMA")
        if legal_dmem(dict(spans), self.live):
            return self.page, spans, self.inputs
        return None


def choose_program(name, windows, pages, requests, *, prepaid=False):
    """Minimize serialized loads + compute exactly for this linked layout.

    No transport overlap credit here. Pass the resulting Program for each
    link to joint_homes.select to compare full timed schedules. None means
    the wave already supplies the same compute price for every option.
    Replace page IDs with Invocation objects for payload-aware alternatives.
    Each element owns its own DMEM view, including repeats of the same page.
    """
    # Inclusive per-call calibration already contains the page loads.
    base = Program(name, tuple(windows), tuple(pages), ())
    slots = {w.name: i for i, w in enumerate(base.windows)}
    slot = {p.name: slots[p.window] for p in base.pages}
    # Use the same measured halted-load calibration as the guest planner.
    cold = replace(base, uses=(tuple(slot),))
    price = {r["id"]: 0 if prepaid else r["ticks"] for r in page_actions(cold)}
    frontier = {(None,) * len(slots): (0, 0)}
    history = []
    explicit = None
    for choices in requests:
        edges = {}
        for sequence, ticks in choices:
            calls = tuple(sequence)
            sequence = tuple(c.page if isinstance(c, Invocation) else c for c in calls)
            if any(p not in slot for p in sequence):
                raise ValueError("unlinked implementation")
            if ticks is not None and (type(ticks) is not int or ticks <= 0):
                raise ValueError("invalid compute ticks")
            payload = tuple(c.bind() if isinstance(c, Invocation) else None for c in calls)
            if any(isinstance(c, Invocation) and p is None for c,p in zip(calls,payload)):
                continue
            if explicit is None:
                explicit = ticks is not None
            if explicit != (ticks is not None):
                raise ValueError("mixed base and replacement prices")
            for before, (cost, loads) in frontier.items():
                after = list(before)
                total, count = cost + (ticks or 0), loads
                for p in sequence:
                    index = slot[p]
                    if after[index] != p:
                        total += price[p]
                        count += 1
                        after[index] = p
                key = tuple(after)
                score = total, count
                if key not in edges or score < edges[key][0]:
                    edges[key] = score, before, sequence, ticks, payload
        if not edges:
            raise ValueError("no linked implementation for request")
        history.append(edges)
        frontier = {state: edge[0] for state, edge in edges.items()}

    state = min(frontier, key=frontier.get)
    expected = frontier[state]
    uses, compute, payloads = [], [], []
    for edges in reversed(history):
        _, state, sequence, ticks, payload = edges[state]
        payloads.append(payload)
        uses.append(sequence)
        if explicit:
            compute.append(ticks)
    chosen = replace(base, uses=tuple(reversed(uses)), compute=tuple(reversed(compute)),
                     payloads=tuple(reversed(payloads)) if any(map(any, payloads)) else ())
    events = page_actions(chosen)
    actual = sum(chosen.compute) + (0 if prepaid else sum(e["ticks"] for e in events)), sum(e["load"] for e in events)
    if expected != actual:
        raise ValueError("IMEM action replay mismatch")
    return chosen


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
