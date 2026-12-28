"""Stream matched V6VT controls, the accepted V6X32 odd path and a shared-weight schedule."""
import importlib.util
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROMPT = ("v6_value_prompt", "8472e668f24ddca9383501f23004db12e4043033")
EXACT = ("v6_value_exact32", "e2ae247ff142d8368265a99d3578e67f1a195f78")
CASES = "bi/xi/si/pi/ba/xa/sa/pa/pa/sa/xa/ba/pi/si/xi/bi"


def donor(spec, *names):
    directory, pin = spec
    root = HERE.parent / directory
    for name in ("emit.py", *names):
        data = subprocess.check_output(
            ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{directory}/{name}"], cwd=HERE)
        if data != (root / name).read_bytes():
            raise ValueError(f"accepted source changed: {directory}/{name}")
    module_spec = importlib.util.spec_from_file_location(directory, root / "emit.py")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return root, module


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"unexpected V6VT source fragment: {old}")
    return src.replace(old, new)


def between(src, start, end):
    at = src.index(start)
    return src[at:src.index(end, at + len(start))]


def pair_schedule():
    """Consume x0 first so its register can hold the next lane while x1 multiplies."""
    ops = [
        "lbu %[index],2(%[w])",
        "lwc1 %[x0],0(%[in0])", "lwc1 %[x1],0(%[in1])",
        "sll %[index],%[index],2", "addu %[index],%[lut],%[index]",
        "lwc1 %[weight],0(%[index])", "nop",
    ]
    for k in range(32):
        a, b = f"%[a{k % 4}]", f"%[b{k % 4}]"
        ops.append("mul.s %[p],%[x0],%[weight]")
        if k == 31:
            ops.extend(("nop", "nop", "mul.s %[q],%[x1],%[weight]", "nop", "nop", "nop",
                        f"add.s {a},{a},%[p]", f"add.s {b},{b},%[q]"))
        else:
            ops.extend((
                f"lbu %[index],{k + 3}(%[w])",
                f"lwc1 %[x0],{4 * (k + 1)}(%[in0])",
                "mul.s %[q],%[x1],%[weight]",
                "sll %[index],%[index],2",
                f"lwc1 %[x1],{4 * (k + 1)}(%[in1])",
                "addu %[index],%[lut],%[index]",
                f"add.s {a},{a},%[p]",
                "lwc1 %[weight],0(%[index])",
                f"add.s {b},{b},%[q]",
            ))
    return "".join(f'        "{op}\\n\\t"\n' for op in ops)


def transform(src, kind, prompt_plan):
    # Reuse the established single-row machine schedule at its ordinary epilogue.
    base, exact = donor(EXACT, "scheduled.inc")
    single = (base / "scheduled.inc").read_text().replace(
        "        SCHEDULE", exact.block_schedule().rstrip())
    paired = (HERE / "pair.inc").read_text().replace("        SCHEDULE", pair_schedule().rstrip())
    b = between(src, "static void __attribute__((noinline)) project_blocked(", "#include <stdlib.h>")
    s = between(src, "static void __attribute__((noinline)) project_stripe_prompt(", "\n#ifdef N64")
    x = b.replace("project_blocked(", "project_scheduled(").replace(
        "add_block_pair(w, w+BLOCK, x,", "add_scheduled_pair(w, x,")
    p = s.replace("project_stripe_prompt(", "project_pair_scheduled(").replace(
        "accumulate_prompt_block(", "schedule_prompt_block(")
    if kind == "guest":
        hot = "static void __attribute__((noinline))"
        x = x.replace(hot, 'static void __attribute__((noinline, section(".v6xp.single")))')
        p = p.replace(hot, 'static void __attribute__((noinline, section(".v6xp.pair")))')
    unused = between(src, "static inline void prefill_pair(",
                     "static inline void accumulate_prompt_block(")
    src = once(src, unused, "")
    unused = between(src, "static void __attribute__((noinline)) project_multi(",
                     "static void __attribute__((noinline)) project_blocked(")
    src = once(src, unused, "")
    anchor = "static bool paired_prompt(char impl)"
    src = once(src, anchor, single + paired + x + p + anchor)
    src = once(src, "return impl == 'm' || impl == 's';", "return impl == 's' || impl == 'p';")
    src = once(src, "return impl == 'b' || impl == 's' ? 'b' : 'c';", "(void)impl;\n    return 'b';")
    src = once(src, "case 't': return project_table;", "case 'x': return project_scheduled;")
    src = once(src, "case 'm': return project_multi;", "case 'p': return project_pair_scheduled;")
    if kind == "guest":
        rows = between(src, "    {'t','i'},", "\n};")
        pairs = CASES.split("/")
        cases = ["    " + ", ".join(f"{{'{impl}','{arm}'}}" for impl, arm in pairs[i:i+4]) + ","
                 for i in range(0, len(pairs), 4)]
        src = once(src, rows, "\n".join(cases))
    else:
        src = once(src, 'const char methods[] = "tbms";', 'const char methods[] = "bxsp";')
    return (src.replace(prompt_plan, CASES).replace("V6VT", "V6XP")
            .replace("v6prm28", "v6xpr28").replace("v6_value_prompt", "v6_value_exact_pair"))


def emit(kind):
    if kind == "audit":
        exact, _ = donor(EXACT, "audit.py")
        shared = (exact / "audit.py").read_text().split('if __name__ == "__main__":', 1)[0]
        return shared + (HERE / "audit.inc").read_text()
    _, prompt = donor(PROMPT, "project.inc", "host.inc")
    src = prompt.emit(kind)
    if kind in ("guest", "host"):
        return transform(src, kind, prompt.PLAN)
    if kind == "driver":
        src = src.replace("v6-value-prompt-20261228", "v6-value-exact-pair-final-20261228")
        src = src.replace("value_prompt_host", "value_exact_pair_host")
    if kind == "rules":
        pad = shlex.quote("exec(" + repr((HERE / "pad.py").read_text()) + ")")
        pipeline = ("$(N64_CC) $(N64_CFLAGS) -mfix4300 -fno-fast-math -ffp-contract=off "
                    f"-x c -S -DN64 -o - - | python3 -B -c {pad} | "
                    "$(N64_CC) $(N64_CFLAGS) -x assembler -c -o obj/guest.o -")
        src = once(src, "$(CC_MIPS) -DN64 -o obj/guest.o",
                   "bash -o pipefail -c " + shlex.quote(pipeline))
        src = src.replace("T64 V6 Value Prompt", "T64 V6 Exact Pair")
    if kind == "link":
        src = once(src, 'print(text, end="")', '''anchor = "        __text_end  = .;"
if text.count(anchor) != 1:
    raise ValueError("unexpected SDK text boundary")
text = text.replace(anchor, "        *(.v6xp.*)\\n        . = ALIGN(16);\\n" + anchor)
print(text, end="")''')
    return src.replace("v6_value_prompt", "v6_value_exact_pair")


if __name__ == "__main__":
    print(emit(sys.argv[1]), end="")
