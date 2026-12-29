"""Compare one saved Ares decision with the linked V8 program visit order.

Feed actual dma_start/dma_complete and rsp_enter rows, in file order. This
checks code and constant uploads and entry PCs, not numerical outputs or
timing. No console or new instrumentation is required.
"""
from collections import Counter
from linked_pages_v8 import replay


def decode_epochs():
    """Deployed b18, paired order, four actual expert batches per layer."""
    for layer in range(12):
        for role, count in (("q", 12), ("k", 4), ("v", 4), ("o", 12)):
            yield [(role, count)]
        down = "down_q6" if layer in (0, 3, 6, 9, 10, 11) else "down_q4"
        for _ in range(4):
            yield [("gate", 1), ("up", 1)] * 8
            yield [(down, 12)]
    yield [("head", 308)]


def expected(doc, symbols):
    pages = {row["id"]: row for row in doc["pages"]}
    for visit in doc["visits"]:
        name = visit["id"]
        page = pages[name]
        if visit["load"]:
            base = page["backing"]
            src = symbols[base][0]
            if symbols[base[:-5]+"end"][0] - src != page["size"]:
                raise ValueError("wrong linked page size for " + name)
            yield ("upload", 0x1000 + page["address"], src & 0x1fffffff, page["size"])
            if visit["constants"]:
                key = "q4_constants" if name in ("q4", "q4s") else "q6_constants"
                addr, size = symbols[key]
                if size != visit["constants"]:
                    raise ValueError("wrong constants size for " + name)
                yield ("upload", 0xfa0, addr & 0x1fffffff, size)
        if visit["op"] == "head_begin":
            continue  # Upload only. The first selector entry follows eight bands.
        count = {"q4": 16 if visit["role"] == "down_q4" else 24,
                 "q4s": 1, "q6": 16, "q8": 24, "strip": 3, "head": 1}[name]
        for _ in range(count):
            yield ("enter", page["pc"])


def observed(lines):
    pending = None
    for row in lines:
        if row.startswith("rsp_enter,"):
            if pending:
                raise ValueError("SP entry before program transfer completed")
            yield ("enter", int(row.split(",")[2], 16))
        elif row.startswith(("dma_start,", "dma_complete,")):
            event, _, _, a, b, n, d, _ = row.split(",")
            addr, src, size, direction = (int(x, 16) for x in (a, b, n, d))
            if pending:
                if event != "dma_complete" or (addr, src, size, direction) != pending:
                    raise ValueError("program transfer did not join")
                pending = None
            elif event == "dma_start" and (addr >= 0x1000 or addr == 0xfa0):
                if direction:
                    raise ValueError("unexpected program DMA direction")
                # Ares reports the advanced SP offset without the IMEM bit.
                pending = ((addr + size) & 0xfff, src + size, size, 0)
                yield ("upload", addr, src, size)
    if pending:
        raise ValueError("truncated program transfer")


def check(doc, symbols, lines):
    from itertools import zip_longest
    counts = Counter()
    for i, (want, actual) in enumerate(zip_longest(expected(doc, symbols), observed(lines))):
        if actual != want:
            raise ValueError(f"visit event {i} expected {want}, observed {actual}")
        counts["entry" if actual[0] == "enter" else
               "constants" if actual[1] == 0xfa0 else "imem"] += 1
    return dict(counts)


if __name__ == "__main__":
    # On the SDK host run against the original trace and ELF with the planner
    # available on PYTHONPATH. Also accepts a filtered trace on stdin.
    import sys
    from joint_state_link import image
    folder, stem, mask = sys.argv[1:]
    _, symbols = image(folder, stem)
    print(check(replay(decode_epochs(), int(mask, 0)), symbols, sys.stdin))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
