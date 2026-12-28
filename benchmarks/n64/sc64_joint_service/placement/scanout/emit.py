"""Opt-in build variant. Expand the immutable placement inputs in memory."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = "8ddf1969cbce3595887a8d97eda12d6da764e450"
TARGET = "benchmarks/n64/sc64_joint_service/placement/"
# Pad the start of the stamp array. verify.py derives the ID from linked symbols.
STAMP_PAD = 3600


def pinned(path):
    text = subprocess.check_output(
        ["git", "cat-file", "blob", f"{BASE}:{TARGET}{path}"], cwd=ROOT, text=True)
    if (ROOT.parent / path).read_text() != text:
        raise ValueError(f"unexpected change to placement dependency {path}")
    return text


def change(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected exactly one {old!r}")
    return text.replace(old, new)


def expand(kind):
    if kind == "rules":
        text = pinned("Makefile")
        return text.replace("sc64_pi_placement", "sc64_pi_scanout").replace(
            "T64 PI Location", "T64 PI Scanout").replace("place27", "scan27")
    if kind == "verify":
        return pinned("verify.py").replace("sc64_pi_placement", "sc64_pi_scanout").replace(
            "place27", "scan27") + f"\nstamp_pad = {STAMP_PAD}\n" + (ROOT / "linked.py").read_text()
    pinned("stream.py")
    pinned(kind)
    pinned("placement.h")
    text = subprocess.check_output(
        [sys.executable, "-B", "stream.py", kind], cwd=ROOT.parent, text=True)
    frame = (ROOT / "frame.h").read_text()
    text = change(text, "EXTRA = 0x40000", "EXTRA = 0x80000")
    text = change(text, "static pi_stamp stamps[MAX_FRAGMENTS];", """
_Static_assert(sizeof(pi_stamp) == 44, "stamp layout");
static struct {
    uint8_t displacement[%d];
    pi_stamp rows[MAX_FRAGMENTS];
} stamp_block __attribute__((aligned(16)));
#define stamps stamp_block.rows
""" % STAMP_PAD)
    if kind == "host.c":
        # Exercise the same callback against fake VI registers. Registration
        # order and the actual VI latch remain hardware evidence questions.
        callback = frame[frame.index("static struct {"):frame.index("static bool switch_at_blank")]
        return change(text, "int main(void)\n{", frame + """
static uint32_t fake_vi[14];
#define READ_VI(i) fake_vi[i]
#define current_line() READ_VI(4)
""" + callback + """
#undef current_line
int main(void)
{
    READ_VI(4) = 2;
    scan.saved = READ_VI(1) = 0x32dc0;
    scan.request = 1;
    scan_vblank();
    assert(scan.installed && !scan.late && READ_VI(1) == SCAN_BASE);
    READ_VI(1) = scan.saved; /* stock display callback on the next blank */
    scan_vblank();
    assert(scan.installed && READ_VI(1) == SCAN_BASE);
    scan.request = 0;
    scan_vblank();
    assert(!scan.installed && !scan.late && READ_VI(1) == scan.saved);
    scan.request = 1;
    READ_VI(4) = ACTIVE_START;
    scan_vblank();
    assert(scan.late && !scan.installed && READ_VI(1) == scan.saved);
    puts("SCAN,MOCK,switch=ok,refresh=ok,restore=ok,late=ok");
    static uint8_t pixels[SCAN_BYTES], span[SCAN_BYTES + 2*PAD];
    uint8_t *high = span + PAD;
    assert(valid_arena(0x48000, 0x800000, 0x32dc0));
    assert(!valid_arena(0x58000, 0x800000, 0x32dc0));
    assert(!valid_arena(0x48000, 0x400000, 0x32dc0));
    assert(!valid_arena(0x48000, 0x800000, 0x40000));
    assert(!valid_arena(0x10000, 0x800000, 0x2000));
    for (unsigned i=0; i<SCAN_BYTES; ++i)
        pixels[i] = (uint8_t)(i ^ (i >> 8));
    init_screen(high, pixels);
    assert(!memcmp(high, pixels, SCAN_BYTES) && !screen_guards(high));
    high[-1] ^= 1;
    high[SCAN_BYTES] ^= 1;
    assert(screen_guards(high) == 2);
""")
    text = change(text, "static uint32_t destination, *target;",
                  "static uint32_t destination, *target;\n" + frame)
    text = change(text, "v->origin < destination - PAD && v->origin + v->width * rows2 <= destination - PAD",
                  "v->origin == SCAN_BASE && !scan.late")
    text = change(text, "check(target, a->mask, &bad, &guard);",
                  "check(target, a->mask, &bad, &guard);\n    guard += screen_guards(high);")
    text = change(text, "ok = ok && clean &&", "ok = ok && clean && !scan.late &&")
    text = change(text, "    return NULL;\n}\n\nint main(void)",
                  "    return scan_start(arena, base);\n}\n\nint main(void)")
    text = change(text, 't64_status_init("sc64_pi_placement", T64_BUILD_SHA);',
                  'register_VI_handler(scan_vblank);\n    t64_status_init("sc64_pi_scanout", T64_BUILD_SHA);')
    text = change(text, '    t64_status_update(&(t64_status_data){.phase="Done",',
                  '''    if (!scan_finish())
        ++errors;
    unregister_VI_handler(scan_vblank);
    if (!scan.saved || READ_VI(1) == scan.saved)
        t64_status_update(&(t64_status_data){.phase="Done",''')
    return text


if __name__ == "__main__":
    print(expand(sys.argv[1]))
