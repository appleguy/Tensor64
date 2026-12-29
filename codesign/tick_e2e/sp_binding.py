"""Bind instruction and per-invocation local data slots at serialized SP safe points."""
from . import joint_programs, joint_homes, placement
from .event_ir import Event, Graph


def legal(ranges, live=()):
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


def code_layout(windows, pages):
    """Shared symbolic code DMA descriptors for assembly and host replay."""
    program = joint_homes.Program("linked", tuple(windows), tuple(pages), ())
    return {row["id"]: dict(row, destination=0x1000 + row["address"])
            for row in joint_homes.catalog(program)}


def bind(name, windows, pages, sources, calls, *, prepaid=False):
    """Pick one equivalent implementation per call, retaining code across calls.

    A call supplies live DMEM intervals and a menu of page -> (ranges, Count
    ticks or None). Sources are half-open KSEG0 intervals by backing symbol.
    """
    windows, pages = tuple(windows), tuple(pages)
    descriptors = code_layout(windows, pages)
    transfers = {}
    for key, row in descriptors.items():
        a, b = sources[row["backing"]]
        if not 0x80000000 <= a < b <= 0x80800000 or a % 8 or b-a != row["size"]:
            raise ValueError("linked source does not match " + key)
        transfers[key] = a-0x80000000, row["destination"], b-a
    calls = list(calls)
    menus = []
    for live, options in calls:
        live = tuple(live)
        menu = []
        for key, (ranges, cost) in options.items():
            if key not in descriptors:
                raise ValueError("missing linked image")
            if legal(ranges, live):
                menu.append(((key,), cost))
        menus.append(menu)
    program = joint_programs.choose_program(name, windows, pages, menus, prepaid=prepaid)
    for event in joint_homes.page_actions(program):
        key = event["id"]
        row = descriptors[key]
        yield dict(event, pc=row["pc"], imem=row["address"],
                   code_dma=transfers[key] if event["load"] else None,
                   dmem=calls[event["request"]][1][key][0])


# program_generalization and tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
