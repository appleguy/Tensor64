"""Source adapter for --event-ring TOKEN:FIRST:CAP in joint_wave_build."""
from pathlib import Path
import re

from mixed_direct_build import edit


def selection(argv):
    if "--event-ring" not in argv:
        if "--ring-cart-clock" in argv or "--ring-empty" in argv:
            raise ValueError("--ring-cart-clock and --ring-empty need --event-ring")
        return None
    at = argv.index("--event-ring")
    try:
        token, first, cap = (int(value) for value in argv[at + 1].split(":"))
    except (IndexError, ValueError):
        raise ValueError("--event-ring takes TOKEN:FIRST:CAP") from None
    if not (1 <= token <= 127 and 0 <= first < 2**30 and 1 <= cap <= 65536):
        raise ValueError("invalid --event-ring token, ordinal or capacity")
    del argv[at:at + 2]
    clock = "--ring-cart-clock" in argv
    if clock:
        argv.remove("--ring-cart-clock")
    record = "--ring-empty" not in argv
    if not record:
        argv.remove("--ring-empty")
    return token, first, cap, int(clock), int(record)


ABI = """
#include <stdint.h>
enum { ER_CLOCK, ER_CPU, ER_PI, ER_SD, ER_RSP, ER_SP_DMA, ER_RDRAM, ER_WALL };
enum { ER_INVALID, ER_MARK, ER_SWITCH, ER_BEGIN, ER_END, ER_ISSUE, ER_OBSERVED,
       ER_POST, ER_HEAD, ER_WAIT_BEGIN, ER_WAIT_END, ER_CONSUME,
       ER_RELEASE, ER_CAUSE, ER_ATTEND_BEGIN, ER_ATTEND_END, ER_FOLD_BEGIN, ER_FOLD_END };
void t64er_put(unsigned resource, unsigned kind, uint32_t id, uint32_t bytes);
void t64er_at(uint32_t tick, unsigned resource, unsigned kind, uint32_t id, uint32_t bytes);
"""


def native(data, plan):
    # The final source contains the PI queue with any joined-PI edits applied.
    backend = Path(__file__).with_name("event_ring.inc").read_text()
    prefixes = "".join(f"#define ER_{name} {value}u\n"
                       for name, value in zip(("TOKEN", "FIRST", "CAP", "CART", "RECORD"), plan))
    data = edit(data, "void tbmt_switch(unsigned op)\n{\n", prefixes + backend +
                "\nvoid tbmt_switch(unsigned op)\n{\n    t64er_put(ER_CPU, ER_SWITCH, op, 0);\n")
    data = edit(data, "    phase_index=i;\n    owner=0;\n",
                "    phase_index=i;\n    owner=0;\n    t64er_boundary(i,(uint32_t)tick);\n")
    data = edit(data, "        vs_report(end-1);\n",
                "        vs_report(end-1);\n        t64er_report();\n")

    size = "bytes" if "uint32_t issued=v8c_clock(),bytes;" in data else "p->bytes"
    data = edit(data, "    VQ_EVENT(VR_PI_START);\n    VQ_EVENT_CLEAR(vr_pi);\n    vq.idle",
                f"    t64er_at(issued, ER_PI, ER_ISSUE, p->source, {size});\n"
                "    VQ_EVENT(VR_PI_START);\n    VQ_EVENT_CLEAR(vr_pi);\n    vq.idle")
    for stamp in ("t", "end"):
        line = f"    vq.busy_ticks+={stamp}-vq.since;\n"
        data = edit(data, line, f"    t64er_at({stamp}, ER_PI, ER_OBSERVED, 0, 0);\n" + line)
    data = edit(data, "    vq_arm(start);\n",
                "    t64er_at(start, ER_PI, ER_ISSUE, vq_next.source, vq_next.last+1);\n    vq_arm(start);\n")
    data = edit(data, "        vq.sd_done=v8c_roll.head-vq.base;\n",
                "        if (v8c_roll.head != vq.base+vq.sd_done)\n"
                "            t64er_put(ER_SD, ER_HEAD, v8c_roll.head, 0);\n"
                "        vq.sd_done=v8c_roll.head-vq.base;\n")
    data = edit(data, "        VQ_EVENT(VR_CARD_POST);\n",
                "        t64er_put(ER_SD, ER_POST, s->lba, s->sectors*512u);\n"
                "        VQ_EVENT(VR_CARD_POST);\n")
    data = edit(data, "    VQ_EVENT(VR_WAIT);\n",
                "    t64er_at(t, ER_PI, ER_WAIT_BEGIN, i, 0);\n    VQ_EVENT(VR_WAIT);\n")
    data = edit(data, "    vq.wait_ticks+=v8c_clock()-t;\n",
                "    uint32_t observed=v8c_clock();\n"
                "    vq.wait_ticks+=observed-t;\n    t64er_at(observed, ER_PI, ER_WAIT_END, i, 0);\n")
    data = edit(data, "    vq.stall=stall;\n",
                "    if (vq.stall!=stall) t64er_at(t, ER_PI, ER_CAUSE, stall, 0);\n    vq.stall=stall;\n")
    for old, new in (("VR_TAKE", "ER_CONSUME"), ("VR_GIVE", "ER_RELEASE")):
        data, n = re.subn(rf"(?m)^( +)VQ_EVENT\({old}\);$", rf"\1t64er_put(ER_RDRAM, {new}, 0, 0);\n\g<0>", data)
        if not n:
            raise ValueError(f"queue event {old} moved")
    return data


def kernels(data):
    launch = "*SP_STATUS = SP_WSTATUS_CLEAR_HALT"
    if data.count(launch) != 3:
        raise ValueError("RSP launch sites moved")
    data = data.replace(launch, "t64er_put(ER_RSP, ER_ISSUE, 0, 0);\n    " + launch)
    folds = r"(?m)^( +)((?:reduce\(input, previous_slab|fold_q8\(|fold_strip\(|q4s_fold\(|Q6D_FOLD\(q6d_fold\()[^;]*;)$"
    data, count = re.subn(folds, lambda m: (m[1] + "t64er_put(ER_CPU, ER_FOLD_BEGIN, 0, 0);\n" +
                                             m[0] + "\n" + m[1] +
                                             "t64er_put(ER_CPU, ER_FOLD_END, 0, 0);"), data)
    if count != 10:
        raise ValueError(f"expected ten fold sites, got {count}")
    data = edit(data, "    const uint32_t start = pk_count();\n    while ((*SP_STATUS & mask) != target)",
                "    const uint32_t start = pk_count();\n"
                "    t64er_at(start, ER_RSP, ER_WAIT_BEGIN, target, 0);\n"
                "    while ((*SP_STATUS & mask) != target)")
    data = edit(data, "            return false;\n    }\n    return true;\n}\n\nstatic bool transfer(",
                "            return false;\n    }\n"
                "    t64er_put(ER_RSP, ER_WAIT_END, target, 0);\n"
                "    if (target & SP_STATUS_BROKE) t64er_put(ER_RSP, ER_OBSERVED, 0, 0);\n"
                "    return true;\n}\n\nstatic bool transfer(")
    data = edit(data, "    return wait_sp(DMA_MASK, 0);\n",
                "    t64er_put(ER_SP_DMA, ER_ISSUE, PhysicalAddr(ram), bytes);\n"
                "    bool done = wait_sp(DMA_MASK, 0);\n"
                "    if (done) t64er_put(ER_SP_DMA, ER_OBSERVED, PhysicalAddr(ram), bytes);\n"
                "    return done;\n")
    return data


def core(data):
    return edit(data, "        attend(layer, i);\n",
                "        t64er_put(ER_CPU, ER_ATTEND_BEGIN, 0, 0);\n"
                "        attend(layer, i);\n"
                "        t64er_put(ER_CPU, ER_ATTEND_END, 0, 0);\n")


def apply(unit, data, plan):
    if unit.name == "native.c":
        return ABI + native(data, plan)
    if unit.name == "packed_kernels.c":
        return ABI + kernels(data)
    if unit.name == "tinybrain.c":
        return ABI + core(data)
    return data
