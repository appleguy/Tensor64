"""Expand the accepted HVP source and the isolated HVS hooks to stdout."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HVP = HERE.parent / "haidass_vocab_pipeline"
PIN = "d144d0b9399ddc5624160faf1c2c6ccd614365fa"


def checked(name):
    source = (HVP / name).read_text()
    original = subprocess.check_output(["git", "cat-file", "blob",
        PIN + ":benchmarks/n64/haidass_vocab_pipeline/" + name], cwd=HERE, text=True)
    if source != original:
        raise ValueError("HVP changed: " + name)
    return source


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("ambiguous donor hook: " + old)
    return text.replace(old, new)


def bridge(stage):
    checked("generate.py")
    return subprocess.check_output([sys.executable, "-B", str(HVP / "generate.py"), stage],
                                   text=True, cwd=HERE)


def code(name):
    return (HERE / name).read_text()


def overlay():
    donor = bridge("w8")
    donor = once(donor, "\nRSPQ_EndOverlayHeader", """
    RSPQ_DefineCommand HVS_Raw, 16
    RSPQ_DefineCommand HVS_Total, 16
RSPQ_EndOverlayHeader""")
    donor = once(donor, ".ds.b 0x8C0", ".ds.b 0xAC0")
    return once(code("sum.S"), '#include "w8-control.S"', donor)


def emit(stage):
    if stage == "w8":
        return overlay()
    if stage == "Makefile":
        return bridge(stage).replace("haidass_vocab_pipeline", "haidass_vocab_sum")
    if stage == "carrier":
        checked("carrier.py")
        subprocess.run([sys.executable, "-B", str(HVP / "carrier.py")], check=True)
        return ""
    if stage not in ("guest", "host"):
        return bridge(stage)
    checked("schedule.h")
    checked(stage + ".c")
    src = bridge(stage)
    src = once(src, "PIPE_CASES = 8", "PIPE_CASES = 12")
    src = src.replace('"sppsspps"', '"prtptrtrprpt"')
    if stage == "host":
        src = once(src, "int main(void)", "static void check_donor(void)")
        return src + "\n" + code("edge.h") + "\n" + code("host.c")
    src = src.replace("HVP,", "HVS,")
    src = once(src, "static receipt sample;", "static receipt sample;\nstatic char arm;")
    src = once(src, "    for (unsigned g = 0; g < GROUPS; g++)\n        gemv_w8_submit",
               """    if (arm == 'p')
        for (unsigned g = 0; g < GROUPS; g++)
            gemv_w8_submit""")
    src = once(src, "out + g * ROWS, ROWS);", """out + g * ROWS, ROWS);
    else if (arm == 'r')
        rspq_write(gemv_w8_id, 1, PhysicalAddr(base), PhysicalAddr(act), PhysicalAddr(out), 0);
    else
        rspq_write(gemv_w8_id, 2, PhysicalAddr(base), PhysicalAddr(act), PhysicalAddr(out), 0);""")
    src = once(src, "cached(raw_addr(i)), RAW_BYTES);",
               "cached(raw_addr(i)), arm=='t' ? ROWS * 4 : RAW_BYTES);")
    src = once(src, "    int32_t sums[ROWS] = {0};\n    for (unsigned g = 0; g < GROUPS; g += 4) {",
               "    int32_t tmp[ROWS];\n    const int32_t *sums = raw;\n"
               "    if (arm != 't') {\n        memset(tmp, 0, sizeof(tmp));\n"
               "        for (unsigned g = 0; g < GROUPS; g += 4) {")
    src = once(src, "                sums[r] += raw[j * ROWS + r] >> 8;",
               "                tmp[r] += raw[j * ROWS + r] >> 8;")
    src = once(src, "    const float *scales = cached(landing[i] + CODES);",
               "        sums = tmp;\n    }\n    const float *scales = cached(landing[i] + CODES);")
    src = once(src, "            v->raw_bad += raw[g * ROWS + r]",
               "            if (arm != 't') v->raw_bad += raw[g * ROWS + r]")
    src = once(src, "        float want = (float)dot",
               "        if (arm == 't') v->raw_bad += raw[r] != dot;\n"
               "        float want = (float)dot")
    src = once(src, "    const volatile int16_t *act =", """    if (arm == 't')
        for (unsigned plane = 0; plane < 2; plane++)
            v->guard_bad += diff(raw_addr(plane) + ROWS*4, NULL, RAW_BYTES - ROWS*4);
    const volatile int16_t *act =""")
    src = once(src, "i < 2, v->wall0", "i < 3, v->wall0")
    src = once(src, "dots=4096,scores=256", "dots=%u,sums=%u,scores=256")
    src = once(src, "        i, c->raw_bad", "        i, arm=='t'?0:4096, arm=='t'?256:0, c->raw_bad")
    src = once(src, "int main(void)", code("edge.h") + "\n" + code("edge.inc") + "\nint main(void)")
    src = src.replace("hvp28r2", "hvs28r1").replace("haidass_vocab_pipeline", "haidass_vocab_sum")
    src = src.replace("schema=2,cases=8", "schema=1,cases=12").replace("cases=8,errors=", "cases=12,errors=")
    src = once(src, "        measure(&sample, pipe_arms[i] == 'p', expected_winner);",
               "        arm = pipe_arms[i];\n        measure(&sample, true, expected_winner);")
    src = once(src, "    boot_receipt handoff = {0};",
               "    for (unsigned i=0; i<3; i++) {\n    arm = pipe_arms[i];\n    boot_receipt handoff = {0};")
    src = once(src, "HVS,AUDIT_RESTORE,mode=boot", "HVS,AUDIT_RESTORE,arm=%c,mode=boot")
    src = once(src, "        (unsigned)handoff.tuple", "        arm, (unsigned)handoff.tuple")
    src = once(src, "HVS,AUDIT,bands=9,dots=18432", "HVS,AUDIT,arm=%c,bands=9,dots=%u,sums=%u")
    src = once(src, "        whole.raw_bad", "        arm, arm=='t'?0:18432, arm=='t'?1152:0, whole.raw_bad")
    src = once(src, "    t64_status_update(&(t64_status_data){.phase=\"Done\"",
               "    }\n    errors += !edge_audit();\n    t64_status_update(&(t64_status_data){.phase=\"Done\"")
    return src


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.259
