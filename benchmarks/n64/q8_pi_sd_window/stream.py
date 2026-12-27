"""Stream the stock .235 transport and generator inputs from immutable Git blobs."""
from functools import lru_cache
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import types
import zlib

BASE = "b0bfe570b6ec468a30a1aa97aa1a33159269a9ef"
HERE = Path(__file__).resolve().parent
GUEST = "rsp_weight_format_bench/"


@lru_cache(None)
def blob(path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{BASE}:benchmarks/n64/{path}"],
        cwd=HERE, text=True,
    )


def section(text, first, last, replacement=""):
    start = text.index(first)
    return text[:start] + replacement + text[text.index(last, start):]


def transport(text):
    text = section(text, "#include <fatfs/ff.h>", "enum {")
    text = text[text.index("enum {", text.index("static bool mixed_host_plan")):]
    text = text[:text.rindex("#endif")]
    text = text.replace("mix_span mark[2], post, head;", "mix_span mark[2], stage, post, head;")
    text = text.replace("unsigned observed,", "unsigned jobs, observed,")
    text = section(text, "    unsigned bytes_bad", "    mix_poll visits")
    text = section(text, "static uint8_t *mixed_oracle", "static bool mixed_list",
                   "static uint8_t *mixed_oracle[EXPERTS], *mixed_slab;\n"
                   "static uint32_t mixed_lba[EXPERTS];\nstatic unsigned mixed_poison;\n")
    text = text.replace("(mixed_offsets[1] + MIX_SECTORS)", "(mixed_offsets[5] + oracle_pages[5] * PAGE_SECTORS)")
    text = section(text, "    for (unsigned i = 0; i < 2; ++i)", "    reason = NULL;",
                   """    for (unsigned i = 0; i < EXPERTS; ++i) {
        UINT got;
        unsigned bytes = oracle_pages[i] * PAGE_BYTES;
        mixed_lba[i] = (uint32_t)(lba + mixed_offsets[i]);
        if (bytes && (f_lseek(&f, mixed_offsets[i] * MIX_SECTOR) != FR_OK ||
                      f_read(&f, mixed_oracle[i], bytes, &got) != FR_OK || got != bytes))
            goto done;
    }
""")
    text = section(text, "/* As in the extent fixture", "static bool mixed_stop",
                   (HERE / "readback.inc").read_text() + "\n")
    text = section(text, "    for (unsigned i = 0; i < 2; ++i)", "    mixed_slab += 2048;",
                   """    for (unsigned i = 0; i < EXPERTS; ++i) {
        if (oracle_pages[i] && !(mixed_oracle[i] = malloc(oracle_pages[i] * PAGE_BYTES)))
            return "rdram_allocation";
    }
    mixed_slab = malloc_uncached_aligned(2048, MIX_SLAB * MIX_SECTOR + 2048 + MIX_GUARD);
    if (!mixed_slab)
        return "rdram_allocation";
""")
    text = text.replace("!mixed_find_poison(0) || !mixed_find_poison(1)", "!mixed_find_poison()")
    text = section(text, "static bool mixed_prefill", "static bool mixed_mark")
    text = text.replace("m->observed < MIX_JOBS", "m->observed < m->jobs").replace(
        "(p.raw & 63) != MIX_JOBS || head < m->observed || head > MIX_JOBS",
        "(p.raw & 63) != m->jobs || head < m->observed || head > m->jobs"
    ).replace("head == MIX_JOBS", "head == m->jobs")
    text = text.replace("mixed_begin(mix_case *m, bool concurrent)", "mixed_begin(mix_case *m, const window_arm *arm)")
    text = text.replace("""    mixed_descriptors(mixed_ring, mixed_lba);
    data_cache_hit_writeback(mixed_ring, sizeof(mixed_ring));""", """    m->jobs = arm->jobs;
    const unsigned bytes = m->jobs * 4 * sizeof(*mixed_ring);
    window_descriptors(arm, mixed_ring, mixed_lba);
    data_cache_hit_writeback(mixed_ring, sizeof(mixed_ring));
    m->stage.lo = count_read();""").replace(
        "MIX_SL_RING, sizeof(mixed_ring), false", "MIX_SL_RING, bytes, false"
    ).replace("    mixed_record = true;", "    m->stage.hi = count_read();\n    mixed_record = true;")
    text = text.replace("MIX_SL_TAIL, MIX_JOBS", "MIX_SL_TAIL, m->jobs").replace(
        "posted && (concurrent || mixed_wait(m)) &&", "posted &&"
    ).replace("next > 0x1c00", "next >= 0x1c00")
    return text


@lru_cache(None)
def source(path):
    text = blob(path)
    if path.endswith(".py"):
        return text
    if path == GUEST + "q8_pi_sd_mixed.inc":
        text = transport(text)

    def include(match):
        child = posixpath.normpath(posixpath.join(posixpath.dirname(path), match[1]))
        return source(child) + f'\n#line {text.count(chr(10), 0, match.end()) + 2} "{path}"'

    return f'#line 1 "{path}"\n' + re.sub(r'^#include "([^"]+)"', include, text, flags=re.M)


def generator():
    band = types.ModuleType("export_q8_band")
    sys.modules[band.__name__] = band
    exec(blob(GUEST + "export_q8_band.py"), vars(band))
    pipe = types.ModuleType("pipe")
    exec(blob(GUEST + "export_q8_pi_pipe.py"), vars(pipe))
    return pipe


def fixture():
    pipe = generator()
    period = (pipe.packed_band(0) + pipe.packed_band(1)) * 32
    assert len(period) == 0x660000
    return period


def guest():
    print((HERE / "window.c").read_text())
    print((HERE / "window.h").read_text())
    print("#ifdef __mips__")
    for header in ("common/t64_status.h", "crash_recovery.h", "sc64aux.h"):
        print(source(header))
    count = blob(GUEST + "q8_block_test.c").split("static uint32_t count_read(void)\n", 1)[1]
    print("#define Q8_REDUCE_PADDED")
    print("static uint32_t count_read(void)\n" + count.split("\n}\n", 1)[0] + "\n}")
    print("#undef Q8_REDUCE_PADDED")
    print(source(GUEST + "q8_pi_pipe_mode6.inc"))
    print(source(GUEST + "q8_pi_sd_mixed.inc"))
    print("static const uint32_t fragment_crc[] = {")
    period = fixture()
    count = 0
    for band in range(32):
        start = 0x87000 + band * 52224
        stop = start + 52224
        boundaries = [start]
        if start // 131072 != (stop - 1) // 131072:
            boundaries.append((start | 131071) + 1)
        boundaries.append(stop)
        for a, b in zip(boundaries, boundaries[1:]):
            print(f"    0x{zlib.crc32(period[a-0x80000:b-0x80000]):08x}u,")
            count += 1
    assert count == 43
    print("};")
    print((HERE / "run.inc").read_text())
    print("#else")
    print((HERE / "host.inc").read_text())
    print("#endif")


if __name__ == "__main__":
    target = sys.argv[1]
    if target == "period":
        sys.stdout.buffer.write(fixture())
    elif target == "guest":
        guest()
    elif target == "verify":
        rom = Path(sys.argv[2]).read_bytes()
        assert len(rom) == 0x6e0000 and rom[0x80000:] == fixture()
        assert all(tag in rom for tag in (b"T64STATUS1", b"T64WORK1", b"q8win27"))
        print("ROM period exact [0x80000,0x6e0000), status tags present")
    else:
        sys.stdout.write(source(target))
