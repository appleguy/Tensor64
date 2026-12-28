"""Stream the accepted V6VB fixture with V6U arithmetic for prompt pairs."""
from pathlib import Path
import importlib.util
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BLOCK = ("v6_value_block", "3ee7cd571f3bd4e3c858aba11129d7890d85d45c")
MULTI = ("v6_value_multi", "88267b6e23dad3c4465acb1eb002ee845bf6d002")
PLAN = "ti/bi/mi/si/ta/ba/ma/sa/sa/ma/ba/ta/si/mi/bi/ti"


def accepted(donor, *names):
    directory, pin = donor
    root = HERE.parent / directory
    for name in names:
        pinned = subprocess.check_output(
            ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{directory}/{name}"], cwd=HERE)
        if pinned != (root / name).read_bytes():
            raise ValueError(f"accepted source changed: {directory}/{name}")
    return root


def emit(kind):
    root = accepted(BLOCK, "emit.py", "layout.inc", "project.inc", "geometry.inc", "pad.py", "link.py")
    spec = importlib.util.spec_from_file_location("block_fixture", root / "emit.py")
    block = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(block)
    if kind == "link":
        script = (root / "link.py").read_text()
        # Leave room for the larger program, preserving every hot D-cache index.
        return block.once(script, "0x8002dcc0", "0x8002fcc0")
    src = block.emit(kind)

    if kind == "driver":
        return (src.replace("v6-value-block-locked-20261228", "v6-value-prompt-20261228")
                   .replace("value_block", "value_prompt")
                   .replace("run 'python3 -B - > obj/v6vb.ld' < link.py",
                            "python3 -B emit.py link | run 'python3 -B - > obj/v6vb.ld'"))
    if kind == "rules":
        commands = src.splitlines(keepends=True)
        for i, command in enumerate(commands):
            if command.startswith("\tbash -o pipefail"):
                commands[i] = "\t$(CC_MIPS) -DN64 -o obj/guest.o\n"
                break
        else:
            raise ValueError("expected padded V6VB compile step")
        return ("".join(commands).replace("v6_value_block", "v6_value_prompt")
                                  .replace("T64 V6 Value Block", "T64 V6 Value Prompt"))
    if kind not in ("guest", "host"):
        return src

    root = accepted(MULTI, "emit.py", "multi.inc")
    spec = importlib.util.spec_from_file_location("multi_fixture", root / "emit.py")
    multi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(multi)
    paired = multi.pair("prefill_pair", True)
    native = (root / "multi.inc").read_text()
    native = native[native.index("static void __attribute__((noinline)) project_multi"):native.index(
        "static void (*const projects[]")]
    # Generate the same two-input arithmetic over one packed block.
    body = paired[paired.index("        float a0"):paired.index("\n    }\n    *out0")]
    body = body.replace("x0[i+j+", "x0[j+").replace("x1[i+j+", "x1[j+").replace(
        "sum0 +=", "*out0 +=").replace("sum1 +=", "*out1 +=")
    pair_block = (
        "static inline void accumulate_prompt_block(const uint8_t *w0, const float *x0,\n"
        "                                           const float *x1, float *out0, float *out1)\n"
        "{\n" + "\n".join(line[4:] for line in body.splitlines()) + "\n}\n\n")
    src = block.cut(src, "static inline void decode_pair(", "static inline void add_block_pair(",
                    paired + pair_block)
    src = block.cut(src, "static void __attribute__((noinline)) project_decode(",
                    "static void __attribute__((noinline)) project_blocked(", native)
    src = block.cut(src, "static void (*const projects[])", "static checks verify_pair(",
                    block.local(str(HERE / "project.inc")))
    src = block.once(src, "checks c = verify(impl);", "checks c = verify(weight_layout(impl));")
    src = block.once(src, "const uint32_t want = 0xa5a5a5a5u;",
                     "const uint32_t want = paired_prompt(impl) ? bits_of(expected2[r]) : 0xa5a5a5a5u;")

    if kind == "guest":
        src = block.cut(src, "static void __attribute__((noinline)) project_scalar(",
                        "static void __attribute__((noinline)) project_table(", "")
        src = block.once(src, '    static const char arms[] = "iiiaaaaaaiii";\n', "")
        src = block.once(src, "const unsigned k = i;\n        const char impl = implementations[k], arm = arms[k];",
                         "const char impl = cases[i].impl, arm = cases[i].arm;")
        src = block.once(src, "projects[impl == 'c' ? 0 : impl == 'p' ? 1 : 2]", "project_for(impl)")
        src = block.once(src, "prepare_layout(impl);", "prepare_layout(weight_layout(impl));")
        src = block.once(src, "        data_cache_hit_writeback_invalidate(&current,sizeof current);",
                         """        reset_pair();
        const unsigned setup_start = SNAPSHOT(setup_start);
        data_cache_hit_writeback_invalidate(&current,sizeof current);""")
        src = block.once(src, "        reset_pair();\n        data_cache_hit_writeback_invalidate(&input2",
                         "        data_cache_hit_writeback_invalidate(&input2")
        src = block.once(src, "        open_profile();", """        const unsigned cache_end = SNAPSHOT(cache_end);
        open_profile();
        const unsigned profile_end = SNAPSHOT(profile_end);""")
        src = block.once(src, "        emit_profile(i,restored);", """        emit_profile(i,restored);
        debugf("V6VT,SETUP,id=%u,start=%u,cache_end=%u,profile_end=%u\\n",
               i,setup_start,cache_end,profile_end);""")
        src = block.once(src, "i,64u,c.logits,", "i,paired_prompt(impl) ? 128u : 64u,c.logits,")
        src = src.replace("CASES = 12", "CASES = 16").replace("cases=12", "cases=16")
    else:
        src = block.cut(src, "    for (unsigned k=0; k<3; ++k)", '    printf("V6V,HOST',
                        block.local(str(HERE / "host.inc")))
    return (src.replace(block.PLAN, PLAN).replace("V6VB,", "V6VT,").replace('.phase="V6VB"', '.phase="V6VT"')
               .replace("v6blk28", "v6prm28").replace("v6_value_block", "v6_value_prompt"))


if __name__ == "__main__":
    print(emit(sys.argv[1]), end="")
