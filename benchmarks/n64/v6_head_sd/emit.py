"""Compose the accepted .101 and .22.6 sources in memory for this guest."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HEAD = HERE.parent / "v6_head_signed_stream"
JOINT = HERE.parent / "sc64_joint_service"
HEAD_PIN = "c2264244f92bbdf45da580a766841c02bd52984f"
JOINT_PIN = "fcd2a25d2b7501557378e71f675da6f94fb2c11e"


def read(name):
    return (HERE / name).read_text()


def pinned(folder, rev, file):
    original = subprocess.check_output(
        ["git", "cat-file", "blob", f"{rev}:benchmarks/n64/{folder.name}/{file}"],
        cwd=HERE, text=True,
    )
    if (folder / file).read_text() != original:
        raise ValueError(f"changed accepted source: {folder.name}/{file}")
    return original


def donor(target):
    for file in ("emit.py", "stream.inc", "guest.inc", "host.inc"):
        pinned(HEAD, HEAD_PIN, file)
    return subprocess.check_output([sys.executable, "-B", "emit.py", target], cwd=HEAD, text=True)


def between(text, first, stop):
    start = text.index(first)
    return text[start:text.index(stop, start)]


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one match for {old}")
    return text.replace(old, new)


def service():
    pinned(JOINT, JOINT_PIN, "stream.py")
    c = pinned(JOINT, JOINT_PIN, "guest.c")
    helpers = subprocess.check_output(
        [sys.executable, "-B", "stream.py", "joint/sd_transport.h"], cwd=JOINT, text=True,
    )
    return "\n".join((
        '#line 1 "plan.h"', read("plan.h"),
        '#line 1 "joint_transport.h"',
        between(helpers, "#include <fatfs/ff.h>", "static const char *mixed_read_oracles").replace(
            "static _Alignas(16) uint16_t mixed_trace[2 * MIX_TRACE_LIMIT];\n", ""),
        '#line 1 "sd.inc"', read("sd.inc"),
        '#line 1 "joint_transport_recover.h"',
        between(helpers, "static bool mixed_stop", "static bool mixed_mark"),
        between(c, "static bool fill_stripe", "static bool cart_check"),
        '#line 1 "list.inc"', read("list.inc"),
    ))


def guest():
    s = donor("guest")
    s = replace(s, "static void fail(const char *why)", "static void emergency_list_restore(void);\n\nstatic void fail(const char *why)")
    s = replace(s, '    close_profile();\n    debugf("V6HS,FAIL', '    close_profile();\n    emergency_list_restore();\n    debugf("V6HS,FAIL')
    s = replace(s, "static bool stream_case(unsigned id)", service() + """
/* Normal release comes only from drain_list(). This is failure recovery. */
static void emergency_list_restore(void)
{
    if (mixed_list)
        mixed_recover();
    if (mixed_mounted) {
        debug_close_sdfs();
        mixed_mounted = false;
    }
    if (mixed_release) {
        if (!mixed_fw_sd(0,NULL))
            all_restored = false;
        mixed_release = false;
    }
}
#line 1 "case.inc"
static bool stream_case(unsigned id, char sd_arm)""")
    s = replace(s, "    const char arm = stream_arms[id], impl = implementations[id];",
                "    const char arm = 'b', impl = 'p';\n    list_time sd = {.jobs = sd_arm == 's' ? MIX_JOBS : 0};")
    s = replace(s, "    open_profile();\n    const unsigned start = count();",
                '    if (profile_supported && !stage_list(&sd))\n        fail("sd_stage");\n'
                '    open_profile();\n    if (!post_list(&sd))\n        fail("sd_post");\n    const unsigned start = count();')
    s = replace(s, "    all_restored &= restored;\n    unsigned dmem",
                """    all_restored &= restored;
    bool sd_ok = !profile_supported;
    if (profile_supported) {
        if (!restored || !drain_list(&sd))
            fail("sd_head");
        if (!mixed_stop())
            fail("sd_stop");
        sd_ok = compare_window(false,&sd);
    }
    unsigned dmem""")
    s = replace(s, "    const bool ok = restored && !(dmem", "    const bool ok = restored && sd_ok && !(dmem")
    s = replace(s, "           id,arm,impl,p.rows*nb", "           id,sd_arm,impl,p.rows*nb")
    s = replace(s, '    debugf("V6HS,CHECK,id=', '    emit_sd(id,&sd,sd_ok);\n    debugf("V6HS,CHECK,id=')
    s = replace(s, '    t64_status_init("v6_head_signed_stream","v6hss28");',
                '    t64_status_init("v6_head_sd","v6hsd28");')
    s = replace(s, "    debugf(\"V6HS,BOOT,build=v6hss28,memory=%u,schema=1,cases=10\\n\",(unsigned)get_memory_size());",
                """    const char *arms = profile_supported ? physical_arms : "cc";
    const unsigned cases = strlen(arms);
    debugf("V6HS,BOOT,build=v6hsd28,memory=%u,schema=1,cases=%u\\n",
           (unsigned)get_memory_size(),cases);""")
    s = replace(s, '    debugf("V6HS,PLAN,impl=%s,arms=%s,rows=104,bands=16,bytes=1048320\\n",implementations,stream_arms);',
                """    debugf("V6HS,PLAN,impl=p,arms=%s,rows=104,bands=16,bytes=1048320,jobs=8,sectors=111,sd_bytes=454656\\n",arms);""")
    start = s.index("    unsigned errors = 0, id = 0;")
    end = s.index("    t64_status_update", start)
    s = s[:start] + """    if (profile_supported) {
        const char *reason = mixed_init();
        if (reason)
            fail(reason);
        debugf("V6HS,EXTENT,file_sector=%u,lba=%u,sectors=%u,cart=0x%08x,ok=1\\n",
               mixed_offsets[0],(unsigned)mixed_lba[0],MIX_SECTORS,(unsigned)mixed_cart[0]);
    }
    unsigned errors = 0, id = 0;
    for (; id < cases && !errors; ++id)
        errors += !stream_case(id,arms[id]);

    emergency_list_restore();
    if (!errors) {
        poison_parity();
        for (unsigned b = 0; b < STREAM_BANDS; ++b)
            errors += !transport(b,'b',b);
    }
""" + s[end:]
    return s.replace("V6HS,", "V6HD,")


name = sys.argv[1]
if name == "guest":
    out = guest()
elif name == "host":
    out = replace(donor("host"), "int main(int argc, char **argv)",
                  "static int prior_main(int argc, char **argv)")
    out += '\n#include <assert.h>\n' + read("plan.h") + read("host.inc")
elif name == "rules":
    out = donor(name).replace("v6_head_signed_stream", "v6_head_sd").replace(
        "T64 V6 Signed Stream", "T64 V6 Head SD")
else:
    out = donor(name)
print(out)
