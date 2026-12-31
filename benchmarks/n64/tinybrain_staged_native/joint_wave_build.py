"""A runnable full-memory build, by default with one queued reader per wave.

Same arguments as packed_retention_build.py, which does everything else, plus
--control to leave the reader out and --read-order DESCRIPTION.json (written by
expert_order.py) to read experts from that card area, and --events to log one
decode token (queue_events.py). The scratch buffer is the only linked address
baked into the generated guest. The linker supplies it here, so one --scout link
with the stock USB module is a complete image whenever the layout leaves the USB
and save window alone, which packed_retention_build.py checks.
"""
import json
from pathlib import Path
import re
import sys

import queue_events
import joint_guest_build as guest
import joint_wave_v8
import packed_retention_build


def bind_scratch(unit, data):
    if unit.name != "native.c":
        return data
    data, n = re.subn(r"#define JL_SCRATCH_ADDRESS 0x80[0-9a-f]{6}u\n",
                      "#define JL_SCRATCH_ADDRESS ((uintptr_t)scratch.payload)\n", data)
    if n != 1 or re.search(r"\b0x80[0-7][0-9a-f]{5}u\b", data.replace("0x80000000u", "").replace(
            "0x80008000u", "").replace("0x80400000u,", "")):
        raise ValueError("the guest holds a linked address other than its scratch buffer")
    return data


def count_hits(unit, data, control):
    """The close check expects one controller call per SD read and per hit.

    A band served from the packed RDRAM store makes no call, and neither does a
    resident expert band in the queued reader, which moves it by PI alone.
    """
    if unit.name != "native.c":
        return data
    old = "c->stages+rh.hits+rq.hits+rx_hits"
    if data.count(old) != 1:
        raise ValueError("the close check moved")
    data = data.replace(old, (old if control else old.replace("+rx_hits", ""))+"-jpk_hits")
    at = "static inline int v8_image_c_finish("
    if data.count(at) != 1:
        raise ValueError("the close check moved")
    return data.replace(at, "static unsigned jpk_hits;\n"+at)


def main():
    original = guest.build.build
    control = "--control" in sys.argv
    if control:
        sys.argv.remove("--control")
    order = None
    if "--read-order" in sys.argv:
        at = sys.argv.index("--read-order")
        order = json.loads(Path(sys.argv[at+1]).read_text())
        del sys.argv[at:at+2]

    events = "--events" in sys.argv
    if events:
        sys.argv.remove("--events")

    def build(*, adapt, **kwargs):
        def source(unit, data):
            data = count_hits(unit, bind_scratch(unit, adapt(unit, data)), control)
            data = data if control else joint_wave_v8.apply(unit, data, order)
            return queue_events.apply(unit, data) if events else data
        return original(adapt=source, **kwargs)

    guest.build.build = build
    try:
        packed_retention_build.main()
    finally:
        guest.build.build = original


if __name__ == "__main__":
    main()

# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
