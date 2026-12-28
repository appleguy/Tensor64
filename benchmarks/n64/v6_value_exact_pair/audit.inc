def signature(rows):
    """Compare the accepted odd schedule modulo physical register allocation."""
    registers = {}
    token = re.compile(r"\$f\d+|\b(?:zero|at|v[01]|a[0-3]|t[0-9]|s[0-8]|gp|sp|fp|ra)\b")
    return [(op, token.sub(lambda m: str(registers.setdefault(m[0], len(registers))), args))
            for _, _, op, args in rows]


def scheduled(elf, syms, label):
    start, end = (syms[f"{label}_{key}"] for key in ("begin", "end"))
    return instructions(elf, start, end)


def audit_pair(baseline, accepted, candidate):
    old, odd, new = (symbols(elf) for elf in (baseline, accepted, candidate))
    for name, at in dict(activation_pair=0x8002FCC0, current=0x80031CC0,
                         __bss_end=0x80042600, measure=0x80010D20).items():
        assert old[name] == new[name] == at, (name, old[name], new[name])
        print(f"{name}=0x{at:08x} both")
    for name, start, size in (("project_stripe_prompt", 0x8000F900, 0x42C),
                              ("project_blocked", 0x80010540, 0x374)):
        assert old[name] == new[name] == start, (name, old[name], new[name])
        original = instructions(baseline, start, start + size)
        match = instructions(candidate, start, start + size)
        assert [r[1] for r in original] == [r[1] for r in match]
        print(f"{name}=0x{start:08x} whole_function_exact=1 words={len(match)}")
    body = scheduled(candidate, new, "v6xp_dot")
    assert Counter(row[2] for row in body) == dict(
        lbu=32, lwc1=96, sll=32, addu=32, **{"mul.s": 64, "add.s": 64}, nop=6)
    assert not any("(sp)" in row[3] for row in body)
    assert multiply_gaps(body) == 3
    assert multiply_gaps(instructions(candidate, new["project_pair_scheduled"],
                                      new["project_pair_scheduled"] + 0x6FC)) >= 2

    code_reads = [int(args.split(",")[1].split("(")[0]) for _, _, op, args in body if op == "lbu"]
    assert code_reads == list(range(2, 34))
    loads = [args.split(",") for _, _, op, args in body if op == "lwc1"]
    x0, x1, weight = [dst for dst, _ in loads[:3]]
    base0, base1 = [addr[1:] for _, addr in loads[:2]]
    assert base0 != base1 and len({x0, x1, weight}) == 3
    for k in range(32):
        assert loads[3*k:3*k+2] == [[x0, f"{4*k}{base0}"], [x1, f"{4*k}{base1}"]]
        assert loads[3*k+2][0] == weight and loads[3*k+2][1].startswith("0(")
    muls = [(pc, args.split(",")) for pc, _, op, args in body if op == "mul.s"]
    adds = [(pc, args.split(",")) for pc, _, op, args in body if op == "add.s"]
    recurrence = []
    for i, ((mul_pc, mul), (add_pc, add)) in enumerate(zip(muls, adds)):
        assert mul[1:] == [(x0, x1)[i % 2], weight]
        assert add[0] == add[1] and add[2] == mul[0] and add_pc - mul_pc >= 20
        recurrence.append(add[0])
    assert len(set(recurrence[:8])) == 8 and recurrence == recurrence[:8] * 8
    single = scheduled(candidate, new, "v6x32_dot")
    assert len(single) == 421 and multiply_gaps(single) == 3
    assert signature(single) == signature(scheduled(accepted, odd, "v6x32_dot"))
    for arm, name, tag in (("p", "project_pair_scheduled", "v6xp_dot"),
                           ("x", "project_scheduled", "v6x32_dot")):
        start, end = (new[f"{tag}_{key}"] for key in ("begin", "end"))
        print(f"arm={arm} entry=0x{new[name]:08x} dot=[0x{start:08x},0x{end:08x}) "
              f"words={(end-start)//4} mul_issue_gap=3 inner_spills=0")
    print("p weight_lookups=32 FP32 products=64 four_chain_updates_per_prompt=32 mul_to_add_min=5")
    print("x opcode_operand_order_matches_V6X32_modulo_registers=1")
    print(f"pair_band_slots_control={400 * 64 * 24} scheduled={len(body) * 64 * 24} "
          f"saved={(400 - len(body)) * 64 * 24}")


audit_pair(*(Path(arg) for arg in sys.argv[1:]))
