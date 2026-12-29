"""Bind instruction and per-invocation local data slots at serialized SP safe points."""
from . import joint_programs, joint_homes
from .joint_programs import legal_dmem as legal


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
    menus = []
    for live, options in calls:
        live = tuple(live)
        menus.append([((joint_programs.Invocation(key, ranges, live),), cost)
                      for key, (ranges, cost) in options.items()])
    program = joint_programs.choose_program(name, windows, pages, menus, prepaid=prepaid)
    for event in joint_homes.page_actions(program):
        key = event["id"]
        row = descriptors[key]
        yield dict(event, pc=row["pc"], imem=row["address"],
                   code_dma=transfers[key] if event["load"] else None)


# program_generalization and tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
