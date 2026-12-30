"""Compare emitted rolling schedules with a common eight-page reservation."""
from resident_frequency_build import edit


def envelope(schedule, full):
    """Reserve the full guarded table but bind only the selected prefix."""
    pages = full["rolling_pages"]
    active = schedule["rolling_pages"]
    if "front" in full:
        from joint_placement_v8 import FRONT
        # External addresses may now belong to one of the additional
        # sidecars. Only reuse the native scratch aperture in this variant.
        from joint_ring_v8 import DEDICATED
        if (full["front"] != FRONT or len(pages) != 4 or
                any(not DEDICATED[0] <= p-4 < p+0x7004 <= DEDICATED[1] for p in pages)):
            raise ValueError("front reader requires exactly four active rolling pages")
    elif len(pages) != 8:
        raise ValueError("queue comparison requires a shared eight-page envelope")
    if (len(active) not in (4, 8) or active != pages[:len(active)]
            or full["image"] != schedule["image"]
            or full["rolling_domain"] != schedule["rolling_domain"]):
        raise ValueError("queue comparison requires the same active pages, image and domain")
    return pages


def apply(unit, data, *, credits, prefix=True):
    if unit.name != "native.c":
        return data
    if credits not in (4, 8):
        raise ValueError("unsupported active rolling depth")
    # The page table, guard loops and both cart arrays retain eight entries.
    # Only the selected action stream and this linked data byte differ.
    front = "#define MRP_FULL_FRONT 1\n" in data
    anchor = "#define V8R_CREDITS 4u\n" if front else "#define V8R_CREDITS 8u\n"
    data = edit(data, anchor, anchor + f"""static const volatile unsigned char v8r_active={credits}u;
static unsigned v8r_used, v8r_peak;
""")
    # The primary cart already has eight entries. Only suffixes add a second array.
    if front:
        if not prefix or credits != 4 or "#define JVR_CREDIT 4u\n" not in data:
            raise ValueError("front reader lost its complete four-credit cursor")
    elif prefix:
        data = edit(data, "    struct jg_cart cart[JVR_CREDIT];", "    struct jg_cart cart[8];")
    if not front:
        data = edit(data, "#define JVR_CREDIT 8u\n", "#define JVR_CREDIT v8r_active\n")
    data = edit(data, "    v8c_roll.pages[page]=(struct v8c_roll_page){key,lba,sectors,seq,false};",
                """    unsigned depth=seq-v8c_roll.joined+1u;
    if (page>=v8r_active || depth>v8r_active) v8c_retain(c,253);
    v8c_roll.pages[page]=(struct v8c_roll_page){key,lba,sectors,seq,false};""")
    post = "    v8c_roll_post(c,lba,sectors,v8c_roll_source(page),hint);"
    if front:
        post = post.replace("v8c_roll_source(page)", "mf_source(page)")
    data = edit(data, post, post+"""
    v8r_used|=1u<<page;
    if (depth>v8r_peak) v8r_peak=depth;""")
    report = "static void jvs_report(unsigned end)\n{"
    return edit(data, report, report+r"""
    debugf(TAG ",QUEUE,active=%u,mask=%u,peak=%u\n",
           (unsigned)v8r_active,v8r_used,v8r_peak);""")

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
