"""Lower a validated session's lifecycle around an existing model/transport guest."""
from dataclasses import dataclass
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent

# These hooks are ownership fences. Resource names describe where service
# is observed. They do not assign all elapsed time to any single resource.
EVENTS = (
    ("recovery_install", ("cpu",)),
    ("display_init", ("cpu", "vi")),
    ("ready_aux", ("cpu", "aux")),
    ("sp_halt", ("cpu", "sp")),
    ("show_workload", ("cpu", "vi")),
    ("validate_grants", ("cpu",)),
    ("sd_acquire", ("cpu", "cart", "sd")),
    ("reader_bind", ("cpu",)),
    ("model_configure", ("cpu",)),
    ("list_start", ("cpu", "cart")),
    ("decoder_init", ("cpu", "cart", "sd", "pi")),
    ("decoder_reset", ("cpu",)),
    ("final_use", ("cpu", "sp")),
    ("list_drain", ("cpu", "cart", "sd", "pi")),
    ("sd_release", ("cpu", "cart", "sd", "pi")),
    ("reader_unbind", ("cpu",)),
    ("check_guards", ("cpu",)),
)
PHASES = (("boot", 0, 5), ("open", 5, 10), ("init", 10, 12), ("close", 12, 17))


@dataclass(frozen=True)
class File:
    bytes: int
    extents: tuple

    @classmethod
    def load(cls, row, sectors):
        size = row["bytes"]
        if type(size) is not int or not 0 < size < 2**32:
            raise ValueError("invalid backing file size")
        total = (size + sectors - 1) // sectors
        position = 0
        extents = []
        for extent in row["extents"]:
            start, lba, count = extent
            if (any(type(n) is not int for n in extent) or start != position
                    or not 0 <= lba < lba + count <= 2**32 or position + count > total):
                raise ValueError("invalid or discontinuous backing extent")
            position += count
            extents.append(tuple(extent))
        if position != total:
            raise ValueError("backing extents do not cover the exact file")
        return cls(size, tuple(extents))


@dataclass(frozen=True)
class Lifecycle:
    model: str
    sector: int
    scratch: tuple
    files: dict
    display: dict

    @classmethod
    def load(cls, doc, identity, sector, scratch, blockers):
        if (doc["schema"] != "tick-lifecycle-v1" or not identity or doc["model"] != identity
                or type(sector) is not int or sector <= 0 or sector & (sector - 1)):
            raise ValueError("lifecycle and admitted model identity differ")
        base, size = scratch
        if (type(base) is not int or type(size) is not int or
                not 0 <= base < base + size <= 2**32 or base % 64 or size % sector):
            raise ValueError("scratch must be an aligned sector grant")
        if any(base < hi and lo < base + size for lo, hi in blockers):
            raise ValueError("scratch overlaps a live grant")
        files = {name: File.load(row, sector) for name, row in doc["files"].items()}
        spans = sorted((lba, lba+count) for file in files.values() for _, lba, count in file.extents)
        if not spans or any(hi > next_lo for (_, hi), (next_lo, _) in zip(spans, spans[1:])):
            raise ValueError("backing allocation overlap")
        return cls(identity, sector, scratch, files, doc["display"])

    def video_accounting(self):
        """Describe asynchronous scanout for this adapter's verified display mode."""
        mode = self.display
        frame_bytes = mode["width"] * mode["height"] * mode["bits"] // 8
        return dict(
            **mode,
            enabled=True,
            active_from="lifecycle.display_init",
            active_through="terminal",
            shared_resource="rdram",
            framebuffer_bytes=frame_bytes * mode["buffers"],
            nominal_scanout_bytes_per_frame=frame_bytes,
            scanout_origin=None,
            bus_bytes=None,
            service_ticks=None,
        )

    def events(self):
        from codesign.tick_e2e.model_description import GRAPH_BOUNDARY, GRAPH_ENTRY

        previous = None
        rows = []
        for name, resources in EVENTS:
            if name == "final_use":
                previous = GRAPH_BOUNDARY
            key = f"lifecycle.{name}"
            rows.append(dict(id=key, after=[previous] if previous else [], resources=list(resources)))
            previous = key
        return dict(model=self.model, events=rows,
                    entry_gate={"entry": GRAPH_ENTRY, "after": ["lifecycle.decoder_reset"]})

    def terms(self, name):
        file = self.files[name]
        return "\n".join(f"    {{{sector}u,{lba}u,{count}u}},"
                         for sector, lba, count in file.extents)

    def actions(self):
        return "\n".join(
            f"static const enum jl_action jl_{name}[]={{"
            + ",".join("JL_" + op.upper() for op, _ in EVENTS[start:end]) + "};"
            for name, start, end in PHASES)


def load(path, description, scratch, blockers):
    plan = Lifecycle.load(json.loads(path.read_text()), description["image"],
                          description["sector_bytes"], scratch, blockers)
    if plan.sector != 512 or set(plan.files) != {"native", "packed"}:
        raise ValueError("mixed adapter requires two verified 512-byte-sector backings")
    # This adapter's already-linked transport authorizes exactly one contiguous
    # extent per file. Other consumers may use the generic multi-run validator.
    if plan.files["packed"].extents != ((0, description["image_lba"],
                                        plan.files["packed"].bytes // plan.sector),):
        raise ValueError("packed media differs from the selected description")
    if len(plan.files["native"].extents) != 1:
        raise ValueError("mixed native allocation must match the controller aperture")
    if plan.display != {"mode": "workload_band", "width": 320, "height": 128,
                        "buffers": 1, "bits": 16, "font_source": "romfs"}:
        raise ValueError("display plan must match the linked mixed status path")
    return plan


def select(path, *, model_description, whole_schedule, mixed_issue_plan):
    """Bind to the same selected whole and mixed inputs the builder consumes."""
    from joint_whole_schedule import native_source, uint

    description, whole, mixed = (
        json.loads(file.read_text()) for file in (model_description, whole_schedule, mixed_issue_plan))
    if (whole["schema"] != "tick-whole-v1"
            or not whole["image"] == mixed["image"] == description["image"]):
        raise ValueError("lifecycle inputs do not refer to one selected model image")
    capacity = uint(whole["native_capacity"])
    cart, cart_end = mixed["memory"]["native_cart"]
    if not 0 < capacity <= cart_end-cart or capacity % description["sector_bytes"]:
        raise ValueError("lifecycle scratch exceeds the native transfer grant")
    groups = [g for g in whole["groups"] if g["kind"] == "native"]
    scratch, _ = native_source(groups, capacity, cart)
    plan = load(path, description, (scratch, capacity), mixed["layout"])
    backing = plan.files["native"]
    _, first, _ = backing.extents[0]
    for group in groups:
        start = group["file_offset"]
        rows = 1 if group["relocation"] == "fixed" else group["rows"]
        if start + rows * group["call_bytes"] > backing.bytes:
            raise ValueError(f"{group['id']}: native read exceeds the backing file")
        for packet in group["requests"]:
            if (packet["lba"] is not None and
                    packet["lba"] != first + (start + packet["offset"]) // plan.sector):
                raise ValueError(f"{group['id']}: native LBA differs from the backing file")
    return plan


def verify_link(nm, plan):
    from joint_whole_schedule import verify_link as verify_scratch

    verify_scratch(nm, *plan.scratch)


def apply(unit, source, plan):
    from resident_frequency_build import edit

    if unit.name == "t64_status.c":
        # Keep the linked workload VI configuration and reject a conflicting
        # compile option. No display call or terminal path is replaced here.
        height = plan.display["height"]
        return f"""#if defined(T64_STATUS_SMALL) || !defined(T64_STATUS_FONTS_ROMFS)
#error lifecycle status requires the linked workload VI and ROMFS fonts
#endif
#if defined(T64_STATUS_BAND_H) && T64_STATUS_BAND_H != {height}
#error lifecycle band height differs from the linked workload choice
#endif
#ifndef T64_STATUS_BAND_H
#define T64_STATUS_BAND_H {height}
#endif
""" + source
    if unit.name != "native.c":
        return source

    if "#define V8C_ROLL_PLANNED 1" not in source or "void jn_transport_grant(" not in source:
        raise ValueError("mixed lifecycle requires the strict whole handback adapter")
    native, packed = (plan.files[key] for key in ("native", "packed"))
    scratch, capacity = plan.scratch
    _, nlba, nsectors = native.extents[0]
    _, plba, psectors = packed.extents[0]
    defines = f"""#define JL_SCRATCH_ADDRESS {scratch:#x}u
#define JL_SCRATCH_BYTES {capacity}u
#define JL_SECTOR {plan.sector}u
_Static_assert(TB_GGUF_BYTES=={native.bytes}u, "lifecycle native byte identity");
_Static_assert(V8C_FIRST=={nlba}u && V8C_COUNT=={nsectors}u, "lifecycle native aperture");
_Static_assert(V8C_PACKED_FIRST=={plba}u && V8C_PACKED_COUNT=={psectors}u, "lifecycle packed aperture");
_Static_assert(JL_SCRATCH_BYTES<=sizeof scratch.payload, "lifecycle scratch exceeds its object");
static const struct v8_staged_extent allocation[]={{
{plan.terms("native")}
}};
"""
    source = edit(source, "static const struct v8_staged_extent allocation={0,15668224,467552};", defines)
    source = edit(source, ".extents=&allocation, .extent_count=1,", ".extents=allocation, .extent_count=1,")
    source = edit(source, ".scratch_bytes=sizeof scratch.payload, .max_sectors=V8C_MAX,",
                  ".scratch_bytes=JL_SCRATCH_BYTES, .max_sectors=JL_SCRATCH_BYTES/JL_SECTOR,")
    source = edit(source, "static const struct v8_staged_extent packed_span={0,16136448,480042};",
                  f"static const struct v8_staged_extent packed_span={{0u,{plba}u,{psectors}u}};")
    source = edit(source, "enum { PACKED_SIZE=245781504, PACKET=28672 };",
                  f"""enum {{ PACKED_SIZE={packed.bytes}u, PACKET=28672 }};
_Static_assert(PACKED_SIZE==245781504u, "lifecycle packed byte identity");""")
    runtime = (HERE/"joint_lifecycle.inc").read_text().replace("/* JL_ACTIONS */", plan.actions())
    adapter = (HERE/"joint_lifecycle_v6.inc").read_text()
    main = "int main(void)\n{\n"
    source = edit(source, main, runtime + "\n" + adapter + "\n" + main)
    boot = source.index("    t64_crash_recovery_install();", source.index(main))
    end_boot = source.index("    int first=", boot)
    old_boot = source[boot:end_boot]
    if ("    jvr_wait_start();" not in old_boot or "t64_status_init(TARGET,BUILD)" not in old_boot
            or "debug_init_isviewer" in old_boot):
        raise ValueError("mixed boot ownership sites changed")
    source = source[:boot] + """    struct jl_session life={0};
    jl_execute(&life,jl_boot,JL_LENGTH(jl_boot),JL_VALIDATE_GRANTS);
""" + source[end_boot:]
    begin = source.index("    bool bound=false;", boot)
    end_open = source.index("    sample(0);", begin)
    old_open = source[begin:end_open]
    if ("bound=bind_packets()==0" not in old_open or "if (!bad) jvs_begin();" not in old_open
            or "v8_image_c_begin(&controller)" not in old_open):
        raise ValueError("mixed SD and reader startup sites changed")
    source = source[:begin] + """    const uint64_t begin=get_ticks();
    jl_execute(&life,jl_open,JL_LENGTH(jl_open),JL_DECODER_INIT);
    bad=life.bad;
""" + source[end_open:]
    source = edit(source, """    sample(0);
    if (!bad && tb_init(v8_staged_read_at)) bad=3;
    if (!bad) tb_reset();
    sample(1);""", """    sample(0);
    jl_execute(&life,jl_init,JL_LENGTH(jl_init),JL_FINAL_USE);
    bad=life.bad;
    sample(1);""")
    begin_close = source.index("    if ((*SP_STATUS&", source.index("    unsigned end=2+steps"))
    end_close = source.index("    uint64_t finish=get_ticks();", begin_close)
    old_close = source[begin_close:end_close]
    if "jvs_finish();" not in old_close or "v8_staged_unbind(controller.quiesced)" not in old_close:
        raise ValueError("mixed teardown ownership sites changed")
    return source[:begin_close] + """    life.bad=bad;
    jl_execute(&life,jl_close,JL_LENGTH(jl_close),JL_DONE);
    bad=life.bad;
""" + source[end_close:]


# Author · v6-q8-host · Codex GPT-6 · 01a2c2ee-be82-79f0-8a3d-2d08f7258979 · trial-r79.1
