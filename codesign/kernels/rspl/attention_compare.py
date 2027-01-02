"""Python-template controls and dimension unrolling for the attention score trial."""
import sys

from tooling import EVIDENCE, HERE


def unrolled_rspl(dim, path=HERE / "attention_score.rspl", folder=EVIDENCE):
    source = path.read_text()
    first = source.index("    loop {")
    last = source.index("\n    @Barrier(\"dot\") vec16 high", first)
    lines = [f"    vec16 q{i} = load(query, {16 * i});" for i in range(dim // 8)]
    lines.extend(f"    vec16 k{i};" for i in range(8))
    for cycle in range(dim + 4):
        if cycle < dim:
            lines.append(f"    k{cycle % 8} = load(key, {16 * cycle});")
        term = cycle - 4
        if term >= 0:
            lanes = "xyzwXYZW"
            lines.append(f'    @Barrier("dot") discard:sfract = k{term % 8} +* q{term // 8}.{lanes[term % 8]};')
    output = folder / "attention-unrolled.rspl"
    output.write_text(source[:first] + "\n".join(lines) + "\n" + source[last:])
    return output


def dot_blocks(dim, rolled):
    """The existing attention.S loop order with halfword keys and the new score ABI."""
    if rolled:
        body = ["lqv $v02, 0, 0, t0"]
    else:
        body = [f"lqv $v{i + 2:02d}, 0, {i * 16}, t0" for i in range(dim // 8)]
    for cycle in range((8 if rolled else dim) + 4):
        if cycle < (8 if rolled else dim):
            body.append(f"lqv $v{11 + cycle % 8:02d}, 0, {cycle * 16}, t1")
        term = cycle - 4
        if term >= 0:
            if rolled and term == 7:
                body.extend(("addiu t0, t0, 16", "addiu t1, t1, 128", "bne t0, t2, dot_loop"))
            body.append(f"vmacf $v01, $v{11 + term % 8:02d}, $v{2 + term // 8:02d}.e{term % 8}")
    return body


# Bit-exact baseline assembly, using the same shift and scale as att_score.
SCALE = """    lqv $v01, 0, 0, t3
    lqv $v02, 0, 16, t3
    lqv $v03, 0, 0, t4
    lqv $v04, 0, 16, t4
    mtc2 t6, $v05.e0
    vmudn $v07, $v02, $v05.e0
    vmadh $v06, $v01, $v05.e0
    vmadn $v07, $v00, $v00
    vmudl $v29, $v07, $v04
    vmadm $v29, $v06, $v04
    vmadn $v09, $v07, $v03
    vmadh $v08, $v06, $v03
    vmadn $v09, $v00, $v00
    sqv $v08, 0, 0, t5
    jr ra
    sqv $v09, 0, 16, t5"""


def modulo_dot():
    """Schedule one eight-feature turn with register renaming and pointer correction."""
    sys.path.insert(0, str(HERE.parent / "two_step"))
    from modulo import Op, solve

    ops = [Op("lqv {query}, 0, {@}, t0", "SU", writes=("query",), offset=("t0", 0))]
    for lane in range(8):
        key = f"key{lane}"
        ops.append(Op(f"lqv {{{key}}}, 0, {{@}}, t1", "SU", writes=(key,), offset=("t1", 16 * lane)))
        # All terms add to the live 48-bit accumulator. They commute and the
        # accumulator is opened and read only outside the modulo loop.
        ops.append(Op(f"vmacf $v01, {{{key}}}, {{query}}.e{lane}", "VU", reads=(key, "query")))
    ops.extend((Op("addiu t0, t0, 16", "SU", advance=("t0", 16)),
                Op("addiu t1, t1, 128", "SU", advance=("t1", 128))))
    answer = solve(ops, period=14, registers=list(range(2, 29)), seconds=2, workers=1)
    print(f"attention-dot modulo: {answer.status}, period {answer.period}, turn {answer.length}", flush=True)
    branch = "bne t0, t2, dot_loop"
    body = []
    pipelined = answer.length > answer.period
    if pipelined:
        body.extend(answer.part((0,)))
        body.extend(("beq t0, t2, dot_tail", "nop"))
    body.extend((".balign 8", "dot_loop:"))
    body.extend(answer.part((0, 1), branch))
    if body[-1] == branch:
        body.append("nop")
    if pipelined:
        body.append("dot_tail:")
        body.extend(answer.part((1,)))
    return body


def python_body(dim, rolled, schedule=None, dot=None):
    if dot is None:
        dot = dot_blocks(dim, rolled)
        label = "    .balign 8\ndot_loop:\n" if rolled else ""
    else:
        label = ""
    scale = SCALE.splitlines()
    if schedule is not None:
        dot = schedule(dot, "attention-dot")
        scale = schedule([line.strip() for line in scale], "attention-scale")
    body = "\n".join("    " + line for line in dot)
    tail = "\n".join("    " + line.strip() for line in scale)
    return f"""attention_dot:
    vmulf $v01, $v00, $v00
{label}{body}
    vsar $v02, COP2_ACC_HI
    vsar $v03, COP2_ACC_MD
    sqv $v02, 0, 0, t3
    jr ra
    sqv $v03, 0, 16, t3
attention_scale:
{tail}
"""
