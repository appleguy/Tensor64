"""Opt-in landing maintenance for the rolling reader, independent of issue order."""
from down_pages_build import scale_policy, strip_project, strip_unit
from joint_cache_build import DECL, cache_hooks
from resident_frequency_build import edit


def apply(unit, data, *, lookup, phases, scale, strip):
    """Apply after ring emission. The guest owns naming, AUX and its phase bound."""
    if unit.name != "native.c":
        return strip_unit(unit,data,"scale" if scale else "whole") if strip else data
    if phases < 2 or "QCHECK" in data:
        raise ValueError("rolling cache requires bounded phases and trailer-only CPU reads")

    # Separate the LIST split from the resident split. Both use the same SDK
    # calls but each must retire its own cache bracket exactly once at join.
    start = data.index("static inline void v8c_roll_start(")
    end = data.index("static inline void v8c_roll_finish(",start)
    rolling = data[start:end]
    rolling = edit(rolling,"    data_cache_hit_writeback_invalidate(ram,sectors*512u);",
                   "    unsigned roll_code=dc_prepare(ram,sectors*512u);")
    rolling = edit(rolling,"    c->cache_ticks+=clean-t;",
                   "    dc_roll_code=roll_code; dc_roll_ticks=clean-t;\n    c->cache_ticks+=clean-t;")
    rolling = edit(rolling,"    v8c_roll.ram=NULL;",
                   "    dc_account(dc_roll_code,sectors*512u,dc_roll_ticks);\n    v8c_roll.ram=NULL;")
    marker = "/* ROLL_CACHE_SPLIT */"
    data = cache_hooks(data[:start]+marker+data[end:],4 if scale else 3)
    data = scale_policy(data,lookup)
    data = edit(data,marker,"static unsigned dc_roll_code,dc_roll_ticks;\n"+rolling)
    # Forward declarations must precede the first split, independent of the
    # order in which the guest embeds its controller headers.
    data = edit(data,DECL,"")
    first = min(data.index("static inline int v8c_hp_start("),
                data.index("static inline void v8c_roll_start("))
    data = data[:first]+DECL+data[first:]
    data = edit(data,"dc_bins[5][3]",f"dc_bins[{phases}][3]")
    data = edit(data,"sc_uses[5][2][7]",f"sc_uses[{phases}][2][7]")
    reports = "        dc_report(end);\n        sc_report(end);"
    ring = "        jvr_report(end-1);"
    data = edit(data,reports+"\n"+ring,ring+"\n"+reports)
    return strip_project(data) if strip else data


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
