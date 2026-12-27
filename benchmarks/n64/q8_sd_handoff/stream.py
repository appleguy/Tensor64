"""Build from the accepted prefix and early-window Git objects."""
from pathlib import Path
import subprocess
import sys
import zlib

HERE = Path(__file__).resolve().parent
PREFIX = "a73d4d96d"
WINDOW = "7c2b246d0"
N64 = "benchmarks/n64/"
PREFIX_DIR = "q8_sd_chain_prefix/"
WINDOW_DIR = "q8_pi_sd_window/"


def blob(commit, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{commit}:{N64}{path}"], cwd=HERE, text=True
    )


def edit(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"expected {count} occurrences of {old!r}, found {text.count(old)}")
    return text.replace(old, new)


class GitInputs:
    def __init__(self, commit, directory, replacements=None):
        self.commit, self.directory, self.replacements = commit, directory, replacements or {}

    def __fspath__(self):
        return str(HERE)

    def __truediv__(self, name):
        if name in self.replacements:
            return HERE / self.replacements[name]
        return GitAsset(self.commit, self.directory + name)


class GitAsset:
    def __init__(self, commit, path):
        self.commit, self.path = commit, path

    def read_text(self):
        return blob(self.commit, self.path)


def load(commit, directory, inputs):
    ns = {"__name__": "accepted", "__file__": str(HERE / "stream.py")}
    exec(compile(blob(commit, directory + "stream.py"), directory + "stream.py", "exec"), ns)
    ns["HERE"] = inputs
    return ns


prefix = load(PREFIX, PREFIX_DIR, GitInputs(PREFIX, PREFIX_DIR, {"prefix.h": "handoff.h", "host.inc": "host.inc"}))
window = load(WINDOW, WINDOW_DIR, GitInputs(WINDOW, WINDOW_DIR))


def early_pi_code():
    text = blob(WINDOW, WINDOW_DIR + "run.inc")
    text = text[:text.index("static bool run_arm")]
    text = edit(text, "static _Alignas(16) uint8_t cart_guard[512];\n", "")
    start = text.index("static bool pi_report(")
    end = text.index("    unsigned bad", start)
    text = text[:start] + "static bool report_early_pi(const char *name, const pi_schedule *p)\n{\n" + text[end:]
    text = edit(text, "demand_ok && total", "p->used == PI_FRAGMENTS && total")
    text = text.replace("REPORT(", "debugf(").replace("MIX,PI", "SDOV,HANDOFF_PI")
    text = text.replace("count_read()", "stamp()")
    crc = []
    period = window["fixture"]()
    for band in range(32):
        cart = 0x87000 + band * 52224
        end = cart + 52224
        while cart < end:
            n = min(end - cart, 65536, 0x20000 - cart % 0x20000)
            crc.append(f"0x{zlib.crc32(period[cart-0x80000:cart+n-0x80000]):08x}u")
            cart += n
    assert len(crc) == 43
    enums = """enum { PI_START=0x87000, BAND_BYTES=52224, BANDS_EARLY=32,
        FIRST_BANDS=22, PI_STRIDE=0xd000, PI_FRAGMENTS=43,
        SECOND_COUNT=1610483, OBSERVE_COUNT=2252109, MIX_GUARD=16 };"""
    # Preserve the existing demand BANDS and PI_PAGE constants.
    text = text.replace("BANDS *", "BANDS_EARLY *").replace("FIRST_BANDS, BANDS)", "FIRST_BANDS, BANDS_EARLY)").replace(
        "band < BANDS;", "band < BANDS_EARLY;")
    geom = blob(WINDOW, WINDOW_DIR + "window.h")
    geom = geom[geom.index("static unsigned fragment_bytes"):geom.index("static void window_plan")]
    geom = geom.replace("PAGE_BYTES", "PI_PAGE")
    return enums + "\nstatic const uint32_t fragment_crc[] = {" + ",".join(crc) + "};\n" + geom + text


def main_overlay(text):
    text = edit(text, "CART_SCRATCH = 0x02000000", "CART_SCRATCH = 0x02d20000")
    text = edit(text, "DUO_B_CART = 0x02140000", "DUO_B_CART = 0x02e60000")
    text = edit(text, "scratch=0x02000000,sd_bytes=", "scratch=0x%08lx,sd_bytes=")
    text = edit(text, "rom_offset=0x00060000,vi=320x128x16\\n\");", "rom_offset=0x00060000,vi=320x128x16\\n\", (unsigned long)CART_SCRATCH);")
    text = edit(text, "cold0/pin1/pin2/cold3", "cold0/discard1/hit2/hit3/discard4/cold5")
    text = edit(text, "q8_sd_chain_prefix", "q8_sd_handoff")
    text = edit(text, "jobs=40/39/39/40", "jobs=40/40/36/36/40/40")
    start = text.index('    debugf("SDOV,CHAIN_PREFIX_PLAN')
    end = text.index(";", start)
    text = text[:start] + r'''    debugf("SDOV,HANDOFF_PLAN,arms=" CHAIN_ARMS
           ",fold=4,step=21,token=31920,code=8,mask=15,early_jobs=0/8/8/8/8/0,pi=43,second=1610483,router=2252109\n");''' + text[end+1:]
    before = "    MEMORY_BARRIER();\n    for (unsigned first = sent; first < sent + jobs;)"
    text = edit(text, before, "    const uint32_t encode_hi = stamp();\n" + before)
    text = edit(text, "    if (!cart_write(SL_TAIL, (sent + jobs) % RING_SLOTS))",
                "    const uint32_t stage_hi = stamp();\n    const uint32_t post_lo = stamp();\n"
                "    if (!cart_write(SL_TAIL, (sent + jobs) % RING_SLOTS))")
    text = edit(text, ".first = sent, .n = jobs, .kind = PUB});",
                ".first = sent, .n = jobs, .kind = PUB,\n"
                "                                .look_launch = { .start = encode_hi, .end = stage_hi },\n"
                "                                .look_join = { .start = post_lo }});")
    return text


def duo_overlay(text):
    text = edit(text, "const unsigned required = duo_window[1] + SD_BYTES;",
                "const unsigned required = EARLY_LAST * SECTOR_BYTES;")
    text = edit(text, "unsigned observed = 0;", "unsigned observed = early_jobs();", 1)
    text = edit(text, "    unsigned sent = job_base(1);",
                "    const unsigned first = early_jobs();\n    unsigned sent = job_base(1);")
    text = edit(text, "{0, sent, 0, 0, 0}", "{first, sent - first, 0, first, hot_sectors(0)}")
    return edit(text, "publish(r, run[0].lba, 0, sent, 0, CART_SCRATCH)",
                "publish(r, run[0].lba, first, sent - first, 0, CART_SCRATCH)")


def chain_overlay(text):
    start = text.index("static bool prefix_check")
    end = text.index("static bool chain_prefill(", start)
    text = text[:start] + early_pi_code() + "\n" + (HERE / "early.inc").read_text() + "\n" + text[end:]
    text = edit(text, "chain_prefill_slots(name, sector) && prefix_check(name, true)",
                "chain_prefill_slots(name, sector) && landing_check(name, true)")
    text = edit(text, "\n    disable_interrupts();", """
    handoff_receipt handoff = {0};
    data_cache_hit_writeback_invalidate(pi_arena, sizeof(pi_arena));
    memset(UncachedAddr(pi_arena), 0xa6, sizeof(pi_arena));
    disable_interrupts();""")
    text = edit(text, "    ok = ok && duo_run(&d, DUO_SINGLE, bundles, experts);",
                "    ok = ok && handoff_begin(&handoff) && duo_run(&d, DUO_SINGLE, bundles, experts);")
    text = edit(text, "    chain_check checks[DUO_BUNDLES]", """    const bool early_ok = handoff_report(name, &handoff, r, ok && clean);
    const bool page_ok = clean && landing_check(name, false);
    chain_check checks[DUO_BUNDLES]""")
    text = edit(text, "    bool page_ok = disarmed && prefix_check(name, false);\n", "")
    text = edit(text, "errors += !preload_ok + !page_ok;", "errors += !preload_ok + !page_ok + !early_ok;")
    text = edit(text, '"cold0", "pin1", "pin2", "cold3"',
                '"cold0", "discard1", "hit2", "hit3", "discard4", "cold5"')
    text = edit(text, "sizeof(chain_partition_arms) / sizeof(chain_partition_arms[0])",
                "sizeof(handoff_modes) / sizeof(handoff_modes[0])")
    text = edit(text, "const unsigned plan = chain_partition_arms[i];", "const unsigned plan = COMPACT_PLAN;")
    text = edit(text, "pinned = i == 1 || i == 2;", "handoff_mode = handoff_modes[i];\n        hot_ready = false;")
    text = edit(text, "    data_cache_hit_writeback_invalidate(ring, sizeof(ring));", r'''    for (unsigned i = 0; i < EARLY_JOBS; ++i)
        debugf("SDOV,HANDOFF_PAGE,slot=%u,file_sector=%u,lba=%lu,cart=0x%08x,sectors=256\n",
               i, early_offsets[i], (unsigned long)early_lba(i), early_cart(i));
    data_cache_hit_writeback_invalidate(ring, sizeof(ring));''')
    return text


original = prefix["overlay"]


def overlay(name, text):
    text = original(name, text)
    transform = {"q8_sd_overlap.c": main_overlay, "q8_sd_duo.inc": duo_overlay,
                 "q8_sd_chain.inc": chain_overlay}.get(name)
    return transform(text) if transform else text


prefix["overlay"] = overlay


def makefile():
    s = blob(PREFIX, PREFIX_DIR + "Makefile")
    s = s.replace("q8_sd_chain_prefix", "q8_sd_handoff").replace("T64 Q8 Chain Prefix", "T64 Q8 SD Handoff")
    s = s.replace("sdchainpin27", "sdhandoff27")
    s = edit(s, "obj/$(ROM).elf obj/payload.bin\n", "obj/$(ROM).elf obj/payload.bin obj/early-period.bin\n")
    s = edit(s, "--align 8 $<.sym --offset 389120 obj/payload.bin",
             "--offset 389120 obj/payload.bin --offset 520192 obj/early-period.bin --align 8 $<.sym")
    return s


if __name__ == "__main__":
    target = sys.argv[1]
    if target == "early-period":
        sys.stdout.buffer.write(window["fixture"]())
    elif target == "verify":
        rom = Path(sys.argv[2]).read_bytes()
        ns = {"__name__": "accepted_payload"}
        exec(prefix["source"]("q8_pi_capture/payload.py"), ns)
        base = bytes(ns["payload"]())
        assert rom[0x60000:0x60000+len(base)] == base
        assert len(rom) < 0x700000 and rom[0x80000:0x6e0000] == window["fixture"]()
        print("Both accepted payloads match byte-for-byte")
    elif target == "makefile":
        print(makefile(), end="")
    else:
        sys.stdout.write(prefix["source"](target))
