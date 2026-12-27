"""Overlay VI treatment on the accepted window compiler stream."""
from pathlib import Path
import subprocess
import sys

REV = "7c2b246d0e23b04d94d04797422efafa09bf8ad8"
HERE = Path(__file__).resolve().parent
WINDOW = "benchmarks/n64/q8_pi_sd_window/"


def accepted(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{REV}:{WINDOW}{name}"], cwd=HERE, text=True
    )


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"accepted input changed at {old!r}")
    return text.replace(old, new)


class StreamInputs:
    def __fspath__(self):
        return str(HERE)

    def __truediv__(self, name):
        return Input(name)


class Input:
    def __init__(self, name):
        self.name = name

    def read_text(self):
        name = self.name
        text = accepted(name)
        if name == "window.h":
            start = text.index("static const window_arm arms[]")
            end = text.index("static const window_page pages", start)
            text = text[:start] + (HERE / "placement.h").read_text() + "\n" + text[end:]
            text = replace(text, "c7_0/r7_1/j7_2/j8_3/r8_4/c8_5/c8_6/r8_7/j8_8/j7_9/r7_10/c7_11",
                           "low196_0/high196_1/high430_2/low430_3/low430_4/high430_5/high196_6/low196_7")
            return replace(text, "jobs=7/8,bands=32", "jobs=8,bands=32")
        if name == "run.inc":
            return run_overlay(text)
        if name == "host.inc":
            return (HERE / "host.inc").read_text() + "\n"
        return text


def run_overlay(text):
    changes = (
        ("} pi_fragment;", "    vi_stamp vi_start, vi_end;\n} pi_fragment;"),
        ("    unsigned used;", "    unsigned used;\n    bool high;"),
        ("static _Alignas(2048) uint8_t pi_arena[2048 + BANDS * PI_STRIDE];",
         "static _Alignas(2048) uint8_t pi_arena[ARENA_END - ARENA_PHYS]"
         " __attribute__((section(\".pi_arena\")));"),
        ("pi_target(unsigned band)", "pi_target(unsigned band, bool high)"),
        ("+ 2048 + band * PI_STRIDE", "+ (pi_phys(band, high) - ARENA_PHYS)"),
        ("unsigned offset, unsigned bytes)", "unsigned offset, unsigned bytes, bool high)"),
        ("pi_target(band) + offset", "pi_target(band, high) + offset"),
        ("""            if (schedule->used == PI_FRAGMENTS ||
                !pi_read_fragment(&schedule->fragment[schedule->used++], band, cart, off, bytes))
                return false;""", """            if (schedule->used == PI_FRAGMENTS)
                return false;
            pi_fragment *f = &schedule->fragment[schedule->used++];
            if (band < 4)
                f->vi_start = vi_sample();
            bool ok = pi_read_fragment(f, band, cart, off, bytes, schedule->high);
            if (band < 4)
                f->vi_end = vi_sample();
            if (!ok)
                return false;"""),
        ("        bad += crc32_bytes(pi_target(f->band) + off,", """        if (f->band < 4)
            vi_report_piece(name, i, f->band, f->vi_start, f->vi_end);
        bad += crc32_bytes(pi_target(f->band, p->high) + off,"""),
        ("const uint8_t *ram = pi_target(band);", "const uint8_t *ram = pi_target(band, p->high);"),
        ("    const window_arm *arm = &arms[pass];",
         "    const vi_arm *vi = &vi_arms[pass];\n    const window_arm *arm = &vi->sd;"),
        ("    for (unsigned i = 0; i < arm->jobs; ++i) {",
         """    REPORT("MIX,VI_ARM,case=%s,dram=%s,target=%u\\n", name, vi->high ? "high" : "low", vi->target);
    for (unsigned i = 0; i < arm->jobs; ++i) {"""),
        ("    pi_schedule schedule = {0};", """    vi_config arm_config = vi_capture();
    vi_stamp gate = {0};
    bool gate_ok = false;
    pi_schedule schedule = {.high = vi->high};"""),
        ("mixed_begin(&mixed, arm)", "mixed_begin(&mixed, arm, vi->target, &gate, &gate_ok)"),
        ("    set_PI_interrupt(pi_irq);", """    set_PI_interrupt(pi_irq);
    vi_config done_config = vi_capture();
    vi_report(name, "arm", &arm_config);
    vi_report(name, "done", &done_config);
    REPORT("MIX,VI_GATE,case=%s,target=%u,lo=%lu,current=0x%08lx,hi=%lu,ok=%d\\n",
           name, vi->target, (unsigned long)gate.lo, (unsigned long)gate.current,
           (unsigned long)gate.hi, gate_ok);"""),
        ('t64_status_init("q8_pi_sd_window"', 't64_status_init("q8_pi_sd_vi"'),
        ("    window_plan();", """    window_plan();
    if (!profile_supported) {
        vi_config boot_vi = vi_capture();
        vi_report("boot", "boot", &boot_vi);
    }"""),
        ("sizeof(arms) / sizeof(arms[0])", "sizeof(vi_arms) / sizeof(vi_arms[0])"),
    )
    for old, new in changes:
        text = replace(text, old, new)
    return text


def transport(text):
    text = original_transport(text)
    text = replace(text, "mixed_begin(mix_case *m, const window_arm *arm)",
                   "mixed_begin(mix_case *m, const window_arm *arm, unsigned line, vi_stamp *gate, bool *gate_ok)")
    return replace(text, "    m->vi_in = *(volatile uint32_t *)0xa4400010u & 1023u;",
                   """    *gate_ok = vi_gate(line, gate);
    if (!*gate_ok)
        return false;
    m->vi_in = gate->current & 1023u;""")


def makefile():
    text = accepted("Makefile").replace("q8_pi_sd_window", "q8_pi_sd_vi")
    text = text.replace("T64 Q8 PI SD Window", "T64 Q8 PI SD VI").replace("q8win27", "q8vi27")
    text = replace(text, "obj/q8_pi_sd_vi.elf: LDFLAGS", """obj/vi.ld: $(N64_LIBDIR)/n64.ld
	python3 -c 'import sys; s=open(sys.argv[1]).read(); k="         __bss_end = .;"; assert s.count(k)==1; print(s.replace(k, "    }\\n    .pi_arena 0x8007f800 (NOLOAD) : {\\n        KEEP(*(.pi_arena))\\n" + k))' $< >$@

q8_pi_sd_vi.z64: N64_LDFLAGS := $(subst -Tn64.ld,-Tobj/vi.ld,$(N64_LDFLAGS))
obj/q8_pi_sd_vi.elf: LDFLAGS""")
    return replace(text, "obj/t64_status_romfs_text.o\nq8_pi_sd_vi.z64:",
                   "obj/t64_status_romfs_text.o obj/vi.ld\nq8_pi_sd_vi.z64:")


base = {"__name__": "accepted_window", "__file__": str(HERE / "stream.py")}
exec(compile(accepted("stream.py"), "accepted/stream.py", "exec"), base)
base["HERE"] = StreamInputs()
original_transport = base["transport"]
base["transport"] = transport
original_source = base["source"]


def source(path):
    if path == base["GUEST"] + "q8_pi_sd_mixed.inc":
        return (HERE / "vi.inc").read_text() + "\n" + original_source(path)
    return original_source(path)


base["source"] = source


if __name__ == "__main__":
    target = sys.argv[1]
    if target == "guest":
        base["guest"]()
    elif target == "period":
        sys.stdout.buffer.write(base["fixture"]())
    elif target == "makefile":
        print(makefile(), end="")
    elif target == "verify":
        rom = Path(sys.argv[2]).read_bytes()
        assert len(rom) == 0x6e0000 and rom[0x80000:] == base["fixture"]()
        assert all(tag in rom for tag in (b"T64STATUS1", b"T64WORK1", b"q8vi27"))
        print("ROM period exact [0x80000,0x6e0000), status tags present")
    else:
        sys.stdout.write(source(target))
