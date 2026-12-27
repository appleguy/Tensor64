#!/usr/bin/env python3
"""Stream the accepted projection and transport inputs into the new guest."""
import posixpath
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PROJECTION = "8a2e08bbbfd2fdbb0a4488c825c7a26c95250567"
TRANSPORT = "b0bfe570b6ec468a30a1aa97aa1a33159269a9ef"
CHOOSER = "41185b83eaef58794995383925015449395a07a1"
BASE = "benchmarks/n64/rsp_weight_format_bench"
CHOICE_PATH = "codesign/event_sim/projection_fixture"
INCLUDE = re.compile(r'^#include "([^"]+)"$', re.MULTILINE)


def git_source(revision, path):
    return subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{revision}:{path}"], text=True
    )


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one accepted source boundary: {old}")
    return source.replace(old, new)


def projection_head(source):
    mixed = git_source(TRANSPORT, f"{BASE}/q8_pi_sd_mixed.inc")
    helpers = mixed[mixed.index("static bool mixed_write("):mixed.index("static const char *mixed_read_oracles(")]
    chooser = expand(CHOOSER, f"{CHOICE_PATH}/projection_choice.h")
    plan = (HERE / "plan.inc").read_text().replace(
        '#include "expected.inc"', (HERE / "expected.inc").read_text()
    )
    injection = (chooser + plan + '\n#ifdef __mips__\n#include <fatfs/ff.h>\n' + helpers
                 + (HERE / "transport.inc").read_text() + "\n#endif\n")
    source = replace(source, '#ifdef Q8_PI_PIPE_SD_MIXED\n#include "q8_pi_sd_mixed.inc"\n#endif', injection)
    source = replace(source, '#define PIPE_HOST_ROM "obj/q8_pi_pipe_full_head.bin"',
                     "#define PIPE_HOST_ROM PROJECTION_CARRIER_BIN")
    source = replace(source, "order=retimed/adjusted/adjusted/retimed",
                     "order=adjusted/adjusted/adjusted/adjusted")
    # Keep accepted resident/nonresident branches linked so compiler specialization
    # does not silently change the adjusted sweep instruction mix.
    source = replace(source, "static const enum pipe_tile_arm order[]",
                     "static const volatile enum pipe_tile_arm order[]")
    source = replace(source, "PIPE_TILE_RETIMED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_RETIMED,",
                     "PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED, PIPE_TILE_ADJUSTED,")
    source = replace(source, "    check_pipe_slot(1, true);", """    check_pipe_slot(1, true);
    REPORT("PROJ,PLAN,arms=a0/b1/b2/a3,start_slot=19,jobs=63,stages=45/18,post=8\\n");
#ifdef __mips__
    const char *projection_reason = projection_init();
    if (projection_reason) {
        REPORT("PROJ,UNSUPPORTED,reason=%s\\n", projection_reason);
        mismatches += profile_supported;
    } else {
        REPORT("PROJ,EXTENT,file_lba=%lu,end_sector=18160,replace=0x02f20000,"
               "landing=0x03700000,limit=0x03800000\\n", (unsigned long)projection_lba);
    }
#else
    bool plan_ok = projection_host_plan();
    mismatches += !plan_ok;
    REPORT("PROJ,HOST_PLAN,prime=19,cross=63,post=8,ok=%d\\n", plan_ok);
    REPORT("PROJ,UNSUPPORTED,reason=host_fixture\\n");
#endif""")
    source = replace(source, "        bool pi_irq =", """        bool cross = pass == 1 || pass == 2;
        if ((profile_supported && !projection_usable) ||
            (projection_usable && !projection_prime(cross))) {
            if (!projection_stop())
                projection_recover();
            ++mismatches;
            if (projection_usable)
                projection_report(pass, cross, false);
            break;
        }
        bool pi_irq =""")
    source = replace(source, "        unsigned vi_in =", """        if (armed && projection_usable)
            armed = projection_before(cross, profile.data);
        unsigned vi_in =""")
    source = replace(source, "        uint32_t sp_status = *SP_STATUS;", """        if (projection_usable) {
            if (ok)
                ok = projection_after(cross, global, float_bits(global_value));
            if (!projection_stop()) {
                projection_recover();
                ok = false;
            }
        }
        uint32_t sp_status = *SP_STATUS;""")
    source = replace(source, "        REPORT(\"Q8PIPE,CASE,", """        if (projection_usable) {
            ok = projection_report(pass, cross, ok);
            projection_cases += ok;
        }
        REPORT("Q8PIPE,CASE,""")
    source = replace(source, '    REPORT("Q8PIPE,END,pass=%d,errors=%u\\n",', """#ifdef __mips__
    if (projection_mounted)
        debug_close_sdfs();
    if (projection_release && !mixed_fw_sd(0, NULL))
        ++mismatches;
    const char *mode = projection_usable ? "image_c" : profile_supported ? "unsupported" : "fallback";
    unsigned physical_cases = projection_cases;
#else
    const char *mode = "fallback";
    unsigned physical_cases = 0;
#endif
    REPORT("PROJ,END,mode=%s,cases=%u,errors=%u\\n", mode, physical_cases, mismatches);
    REPORT("Q8PIPE,END,pass=%d,errors=%u\\n",""")
    return source


def expand(revision, path):
    source = git_source(revision, path)
    if path == f"{BASE}/q8_block_test.c":
        source = replace(source, '"q8_pi_full_resident"', '"q8_pi_projection"')
    if path == f"{BASE}/q8_pi_pipe_bench.inc":
        # Expand accepted headers before inserting the new source.
        return projection_head(expand_headers(revision, path, source))
    return expand_headers(revision, path, source)


def expand_headers(revision, path, source):
    def include(match):
        name = match[1]
        if name in {"q8_band_generated.h", "q8_pi_sd_mixed.inc"}:
            return match[0]
        header = posixpath.normpath(posixpath.join(posixpath.dirname(path), name))
        if not (header.startswith("benchmarks/n64/") or header.startswith(f"{CHOICE_PATH}/")):
            raise ValueError(header)
        if "q8_sd_overlap" in header:
            raise ValueError(header)
        return expand(revision, header)

    return INCLUDE.sub(include, source)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(expand(PROJECTION, f"{BASE}/q8_block_test.c"))
    elif sys.argv[1] in {"q8_pi_tile_clear.ld", "export_q8_band.py"}:
        print(git_source(PROJECTION, f"{BASE}/{sys.argv[1]}"), end="")
    else:
        raise SystemExit("unknown immutable input")
