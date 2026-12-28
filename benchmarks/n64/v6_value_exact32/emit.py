"""Stream one matched V6VB control and one scheduled two-output Stripe32 kernel."""
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_value_block"
PIN = "3ee7cd571f3bd4e3c858aba11129d7890d85d45c"
PLAN = "bi/si/si/bi/ba/sa/sa/ba/bi/si/si/bi"


def donor(kind):
    for name in ("emit.py", "project.inc", "layout.inc", "geometry.inc", "link.py", "pad.py"):
        pinned = subprocess.check_output(
            ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_value_block/{name}"], cwd=HERE)
        if pinned != (DONOR / name).read_bytes():
            raise ValueError(f"V6VB donor changed: {name}")
    return subprocess.check_output([sys.executable, "-B", "emit.py", kind], cwd=DONOR, text=True)


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"unexpected V6VB source fragment: {old}")
    return src.replace(old, new)


def block_schedule():
    """The next code's indexing occupies the multiply issue gaps."""
    ops = [
        "lbu %[i],2(%[w])",
        "lbu %[j],36(%[w])",
        "sll %[i],%[i],2",
        "sll %[j],%[j],2",
        "addu %[i],%[lut],%[i]",
        "addu %[j],%[lut],%[j]",
        "lwc1 %[x],0(%[in])",
        "lwc1 %[p],0(%[i])",
        "lwc1 %[q],0(%[j])",
    ]
    for k in range(32):
        a, b = f"%[a{k % 4}]", f"%[b{k % 4}]"
        ops.append("mul.s %[p],%[x],%[p]")
        if k == 31:
            # No speculative read past either record. Keep the same dephasing.
            ops.extend(("nop", "nop", "mul.s %[q],%[x],%[q]", "nop", "nop", "nop",
                        f"add.s {a},{a},%[p]", f"add.s {b},{b},%[q]"))
        else:
            ops.extend((
                f"lbu %[i],{k + 3}(%[w])",
                f"lbu %[j],{k + 37}(%[w])",
                "mul.s %[q],%[x],%[q]",
                "sll %[i],%[i],2",
                "sll %[j],%[j],2",
                f"lwc1 %[x],{4 * (k + 1)}(%[in])",
                "addu %[i],%[lut],%[i]",
                "addu %[j],%[lut],%[j]",
                f"add.s {a},{a},%[p]",
                f"add.s {b},{b},%[q]",
                "lwc1 %[p],0(%[i])",
                "lwc1 %[q],0(%[j])",
            ))
    return "".join(f'        "{op}\\n\\t"\n' for op in ops)


def transform(src, kind):
    project = src[src.index("static void __attribute__((noinline)) project_blocked("):
                  src.index("static void (*const projects[])(void)")]
    scheduled = project.replace("project_blocked(", "project_scheduled(").replace(
        "add_block_pair(w, w+BLOCK, x,", "add_scheduled_pair(w, x,")
    patch = (HERE / "scheduled.inc").read_text().replace("        SCHEDULE", block_schedule().rstrip())
    if kind == "guest":
        unused = src.index("static void __attribute__((noinline)) project_decode(")
        control = src.index(project)
        src = src[:unused] + patch + scheduled + src[control:]
        src = once(src, "{project_decode, project_adjacent, project_blocked}",
                   "{project_blocked, project_scheduled}")
        src = once(src, '"cpbcpbbpcbpc"', '"bssbbssbbssb"')
        src = once(src, '"iiiaaaaaaiii"', '"iiiiaaaaiiii"')
        src = once(src, "impl == 'c' ? 0 : impl == 'p' ? 1 : 2",
                   "impl == 's'")
        src = once(src, "prepare_layout(impl);", "prepare_layout('b');")
        src = once(src, "verify_pair(impl);", "verify_pair('b');")
    else:
        src = once(src, "static void (*const projects[])(void)", patch + scheduled +
                   "static void (*const projects[])(void)")
        src = once(src, "    puts(\"V6VB,HOST,", """    for (unsigned k = 0; k < 2; ++k) {
        const char impl = 'b';
        prepare_layout(impl);
        memset(&output, 0xa5, sizeof output);
        (k ? project_scheduled : project_blocked)();
        const checks result = verify_pair(impl);
        if (result.logits || result.guards || result.inputs) return 9;
    }
    puts("V6X32,HOST,schedule_methods=2,schedule_logits=128,ok=1");
    puts("V6VB,HOST,""")
    return (src.replace("ci/pi/bi/ca/pa/ba/ba/pa/ca/bi/pi/ci", PLAN)
            .replace("V6VB,", "V6X32,").replace("v6blk28", "v6x3228").replace('phase="V6VB"', 'phase="V6X32"'))


def emit(kind):
    src = donor(kind)
    if kind in ("guest", "host"):
        return transform(src, kind).replace("v6_value_block", "v6_value_exact32")
    if kind == "rules":
        src = src.replace("-fno-fast-math -ffp-contract=off -x c -S",
                          "-mfix4300 -fno-fast-math -ffp-contract=off -x c -S")
        src = src.replace("T64 V6 Value Block", "T64 V6 Value Exact32")
        line = next(line for line in src.splitlines() if "-x c -S -DN64 " in line)
        pad = shlex.quote("exec(" + repr((HERE / "pad.py").read_text()) + ")")
        pipeline = ("$(N64_CC) $(N64_CFLAGS) -mfix4300 -fno-fast-math -ffp-contract=off "
                    f"-x c -S -DN64 -o - - | python3 -B -c {pad} | "
                    "$(N64_CC) $(N64_CFLAGS) -x assembler -c -o obj/guest.o -")
        src = once(src, line, "\tbash -o pipefail -c " + shlex.quote(pipeline))
    src = src.replace("v6_value_block", "v6_value_exact32")
    if kind == "driver":
        src = (src.replace("v6-value-block-locked-20261228", "v6-value-exact32-sealed-20261228")
               .replace("value_block_host", "value_exact32_host")
               .replace("< link.py", '< "../v6_value_block/link.py"'))
    return src


if __name__ == "__main__":
    print(emit(sys.argv[1]), end="")
