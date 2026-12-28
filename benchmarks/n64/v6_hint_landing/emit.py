"""Use the pinned V6J workload and accepted V6Y PI timing window."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HINT = "e593b59faeec65d6a4982f6bc7a943dcb2e6ffe8"
PROFILE = "a86527f5264b6230365b334bf5a1942adcaf91af"


def blob(ref, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{ref}:benchmarks/n64/{path}"], cwd=HERE, text=True)


def donor(ref, name, kind):
    path = HERE.parent / name
    if (path / "emit.py").read_text() != blob(ref, name + "/emit.py"):
        raise ValueError(f"changed {name} emitter")
    if name == "v6_router_hint":
        for f in ("hint.inc", "host.inc", "guest.inc"):
            if (path / f).read_text() != blob(ref, name + "/" + f):
                raise ValueError(f"changed V6J input {f}")
    return subprocess.check_output([sys.executable, "-B", "emit.py", kind], cwd=path, text=True)


def slice_between(s, start, end):
    return s[s.index(start):s.index(end, s.index(start) + len(start))]


def local(name):
    return f'\n#line 1 "{name}"\n' + (HERE / name).read_text()


def emit(kind):
    if kind == "rules":
        return (donor(HINT, "v6_router_hint", kind)
                .replace("v6_router_hint", "v6_hint_landing")
                .replace("T64 V6 Router Hint", "T64 V6 Hint Landing")
                .replace("--align 8 $<.sym", "--align 8 $<.sym --align 524288 obj/carrier.bin"))
    if kind == "host":
        host = donor(HINT, "v6_router_hint", "host").replace("int main(void)", "static int hint_host(void)")
        return host + local("carrier.h") + local("host.inc")
    if kind == "guest":
        hint = donor(HINT, "v6_router_hint", "guest")
        kernel = hint[:hint.index("static void fail(const char *reason)")]
        old = ("static _Alignas(64) float residual[COLS], row_scale[ROWS];\n"
               "static _Alignas(64) int8_t weight[STRIPS][TILES][STRIP][LANES];")
        if kernel.count(old) != 1:
            raise ValueError("unexpected V6J buffer declarations")
        kernel = kernel.replace(old, """static _Alignas(64) float residual[COLS];
static float (*landing_scales)[ROWS];
static int8_t (*landing_weight)[STRIPS][TILES][STRIP][LANES];
#define row_scale (*landing_scales)
#define weight (*landing_weight)""")
        kernel += "static void fail(const char *) __attribute__((noreturn));\n"
        kernel += slice_between(hint, "static inline void wait_status(", "static void cal(")
        kernel += slice_between(hint, "static void reset_cold(void)", "int main(void)")
        pi = donor(PROFILE, "v6_value_ordered", "guest")
        profile = slice_between(pi, "#define count_read count", "/* Inserted before the .24.10 wrapper.")
        profile = profile.replace("#define count_read count", "#define count_read hint_count")
        profile += slice_between(pi, "static pipe_profile profile;", "static bool reserve_destination(")
        profile += slice_between(pi, "static void emit_profile(", "static void prepare_lookup(")
        profile = profile.replace("count()-window_start", "hint_count()-window_start")
        profile = profile.replace("window_start = count()", "window_start = hint_count()")
        profile = profile.replace("static void fail(const char *why)\n{", "static void fail(const char *why)\n{\n"
                                  "    *SP_STATUS = SP_WSTATUS_SET_HALT | SP_WSTATUS_CLEAR_INTR;")
        sdk = donor(HINT, "v6_router_hint", "sdk/sc64aux.h")
        return kernel + sdk + profile.replace("V6Y,", "V6HL,") + local("carrier.h") + local("guest.inc")
    return donor(HINT, "v6_router_hint", kind)


if __name__ == "__main__":
    print(emit(sys.argv[1]))
