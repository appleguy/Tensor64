"""Compare emitted rolling schedules with a common eight-page reservation."""
from resident_frequency_build import edit


def envelope(schedule, full):
    """Reserve the full guarded table but bind only the selected prefix."""
    pages = full["rolling_pages"]
    active = schedule["rolling_pages"]
    if (len(pages) != 8 or len(active) not in (4, 8) or active != pages[:len(active)]
            or full["image"] != schedule["image"]
            or full["rolling_domain"] != schedule["rolling_domain"]):
        raise ValueError("queue comparison requires a shared eight-page envelope")
    return pages


def apply(unit, data, *, credits, prefix=True):
    if unit.name != "native.c":
        return data
    if credits not in (4, 8):
        raise ValueError("unsupported active rolling depth")
    # The page table, guard loops and both cart arrays retain eight entries.
    # Only the selected action stream and this linked data byte differ.
    anchor = "#define V8R_CREDITS 8u\n"
    data = edit(data, anchor, anchor + f"""static const volatile unsigned char v8r_active={credits}u;
static unsigned v8r_used, v8r_peak;
""")
    # The primary cart already has eight entries. Only suffixes add a second array.
    if prefix:
        data = edit(data, "    struct jg_cart cart[JVR_CREDIT];", "    struct jg_cart cart[8];")
    data = edit(data, "#define JVR_CREDIT 8u\n", "#define JVR_CREDIT v8r_active\n")
    data = edit(data, "    v8c_roll.pages[page]=(struct v8c_roll_page){key,lba,sectors,seq,false};",
                """    unsigned depth=seq-v8c_roll.joined+1u;
    if (page>=v8r_active || depth>v8r_active) v8c_retain(c,253);
    v8c_roll.pages[page]=(struct v8c_roll_page){key,lba,sectors,seq,false};""")
    post = "    v8c_roll_post(c,lba,sectors,v8c_roll_source(page),hint);"
    data = edit(data, post, post+"""
    v8r_used|=1u<<page;
    if (depth>v8r_peak) v8r_peak=depth;""")
    report = "static void jvs_report(unsigned end)\n{"
    return edit(data, report, report+r"""
    debugf(TAG ",QUEUE,active=%u,mask=%u,peak=%u\n",
           (unsigned)v8r_active,v8r_used,v8r_peak);""")

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
