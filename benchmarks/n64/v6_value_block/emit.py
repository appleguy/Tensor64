"""Build a matched lossless layout comparison from accepted V6Y."""
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_value_ordered"
PIN = "a86527f5264b6230365b334bf5a1942adcaf91af"
OLD_PLAN = "ti/ci/si/ni/ta/ca/sa/na/na/sa/ca/ta/ni/si/ci/ti"
PLAN = "ci/pi/bi/ca/pa/ba/ba/pa/ca/bi/pi/ci"


def donor(kind):
    pinned = subprocess.check_output(
        ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_value_ordered/emit.py"], cwd=HERE)
    if pinned != (DONOR / "emit.py").read_bytes():
        raise ValueError("V6Y source differs from pin")
    return subprocess.check_output([sys.executable, "-B", "emit.py", kind], cwd=DONOR, text=True)


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"unexpected V6Y fragment {old}")
    return src.replace(old, new)


def cut(src, a, b, replacement):
    first = src.index(a)
    return src[:first] + replacement + src[src.index(b, first + len(a)):]


def local(name):
    return f'\n#line 1 "{name}"\n' + (HERE / name).read_text() + '\n#line 1 "v6y-stream.c"\n'


def transform(src, kind):
    a = src.index("static inline void decode_pair(")
    e = src.index("static inline void convert_pair(", a)
    native = src[a:e]
    adjacent = native.replace("decode_pair(", "decode_adjacent(").replace(
        "w0 += BLOCK, w1 += BLOCK", "w0 += 2*BLOCK, w1 += 2*BLOCK")
    begin = native.index("        float a0")
    end = native.index("\n    }\n    *out0", begin)
    body = native[begin:end].replace("x0[i+j", "x[j").replace(
        "sum0 +=", "*out0 +=").replace("sum1 +=", "*out1 +=")
    block = ("static inline void add_block_pair(const uint8_t *w0, const uint8_t *w1,\n"
             "                                  const float *x, float *out0, float *out1)\n{\n"
             + "\n".join(line[4:] for line in body.splitlines()) + "\n}\n\n")
    src = cut(src, "static inline void convert_pair(", "static float expected2[ROWS];", adjacent + block)
    src = cut(src, "static void __attribute__((noinline)) project_hand(", "static checks verify_pair(",
              local("project.inc"))
    src = cut(src, "static void prepare(void)", "static float oracle_scale(", local("layout.inc") + """
static void prepare(void)
{
    memset(&current,0xa5,sizeof current);
    memset(&input,0xa5,sizeof input);
    prepare_layout('c');
    for (unsigned i = 0; i < COLS; ++i)
        input.vox[i] = input_word(i);
}
""")
    src = once(src, "static checks verify(void)", "static checks verify(char impl)")
    src = once(src, """    for (unsigned i = 0; i < PAYLOAD; ++i)
        c.inputs += current.vox[i] != payload_byte(i,false);""", """    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned g = 0; g < GROUPS; ++g) {
            const unsigned native = (r*GROUPS+g)*BLOCK;
            const unsigned packed = block_offset(impl,r,g);
            for (unsigned j = 0; j < BLOCK; ++j)
                c.inputs += current.vox[packed+j] != payload_byte(native+j,false);
        }
    for (unsigned i = 0; i < 256; ++i)
        c.inputs += bits_of(byte_float[i]) != bits_of((float)((int)i-(i >= 128 ? 256 : 0)));""")
    src = src.replace("verify_pair(bool paired)", "verify_pair(char impl)").replace(
        "verify()", "verify('c')")
    src = once(src, "static checks verify_pair(char impl)\n{\n    checks c = verify('c');",
               "static checks verify_pair(char impl)\n{\n    checks c = verify(impl);")
    src = src.replace("paired ? bits_of(expected2[r]) : 0xa5a5a5a5", "0xa5a5a5a5u")
    if kind == "guest":
        src = once(src, "static _Alignas(64) band current;", """
static _Alignas(64) band current __attribute__((section(".v6vb.weights")));""")
        src = once(src, "} activation_pair;", '} activation_pair __attribute__((section(".v6vb.activation")));')
        src = once(src, '    static const char implementations[] = "tcsntcsnnsctnsct";\n', "")
        src = once(src, '"iiiiaaaaaaaaiiii"', '"iiiaaaaaaiii"')
        src = once(src, "projects[impl_index(impl)]", "projects[impl == 'c' ? 0 : impl == 'p' ? 1 : 2]")
        src = once(src, "        memset(&output,0xa5,sizeof output);",
                   "        prepare_layout(impl);\n        memset(&output,0xa5,sizeof output);")
        src = once(src, "verify_pair(false)", "verify_pair(impl)")
        src = once(src, '.phase="V6 Q8 value"', '.phase="V6VB"')
        # The host retains the independent exhaustive LUT check.
        src = once(src, "    for (unsigned i = 0; i < 256; ++i)\n"
                   "        c.inputs += bits_of(byte_float[i]) != bits_of((float)((int)i-(i >= 128 ? 256 : 0)));\n", "")
        src = src.replace("CASES = 16", "CASES = 12").replace("cases=16", "cases=12")
    else:
        src = once(src, "for (unsigned k=0; k<4; ++k) {\n        const bool paired = false;",
                   "for (unsigned k=0; k<3; ++k) {\n        const char impl = implementations[k];\n        prepare_layout(impl);")
        src = once(src, "verify_pair(paired)", "verify_pair(impl)")
        src = once(src, '    puts("V6Y,HOST,methods=4,logits=256,ok=1");', local("geometry.inc"))
    return (src.replace(OLD_PLAN, PLAN).replace("V6Y,", "V6VB,").replace("v6ord28", "v6blk28")
            .replace("v6_value_ordered", "v6_value_block"))


def emit(kind):
    src = donor(kind)
    if kind in ("guest", "host"):
        return transform(src, kind)
    if kind == "driver":
        src = src.replace("v6-value-ordered-20261228", "v6-value-block-locked-20261228")
        src = src.replace("value_ordered_host", "value_block_host")
        src = once(src, "python3 -B emit.py host | build host",
                   """run 'test ! -e v6_value_block.z64'
run 'python3 -B - > obj/v6vb.ld' < link.py
python3 -B emit.py host | build host""")
    if kind == "rules":
        src = once(src, "include $(N64_INST)/include/n64.mk",
                   "include $(N64_INST)/include/n64.mk\n"
                   "N64_LDFLAGS := $(subst -Tn64.ld,-Tobj/v6vb.ld,$(N64_LDFLAGS))")
        pad = shlex.quote("exec(" + repr((HERE / "pad.py").read_text()) + ")")
        pipeline = ("$(N64_CC) $(N64_CFLAGS) -fno-fast-math -ffp-contract=off "
                    f"-x c -S -DN64 -o - - | python3 -B -c {pad} | "
                    "$(N64_CC) $(N64_CFLAGS) -x assembler -c -o obj/guest.o -")
        src = once(src, "$(CC_MIPS) -DN64 -o obj/guest.o",
                   "bash -o pipefail -c " + shlex.quote(pipeline))
        src = src.replace("T64 V6 Q8 Value", "T64 V6 Value Block")
    return src.replace("v6_value_ordered", "v6_value_block")


if __name__ == "__main__":
    print(emit(sys.argv[1]), end="")
