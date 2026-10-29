#!/usr/bin/env python3
"""HOST: deterministic case generator; writes only beneath --outdir."""
import argparse
import hashlib
import json
from pathlib import Path
from isa import alu, branch, cop, mem, vec, decode
from oracle import execute, fixture, fnv

SEED = 0x19164A27
REPS = 7
ROM_ID = "t64_rsp_pairing_ident_v1"
SCHEMA = "t64_rsp_pairing_cases_v1"
U = 64


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value): return hashlib.sha256(canonical(value)).hexdigest()


def xorshift(state):
    state ^= state << 13 & 0xffffffff
    state ^= state >> 17
    state ^= state << 5 & 0xffffffff
    return state & 0xffffffff


def order_for_rep(count, rep):
    order = list(range(count))
    state = (SEED ^ (0x9E3779B9*(rep+1))) & 0xffffffff
    for i in range(count-1, 0, -1):
        state = xorshift(state)
        j = state % (i+1)
        order[i], order[j] = order[j], order[i]
    return order


def roles_for(case_id, rep):
    return ["null", "case"] if xorshift(SEED ^ (case_id*0x45D9F3B & 0xffffffff) ^ rep) & 1 else ["case", "null"]


def prologue():
    # All software-visible initial register/flag/ACC and divider output state
    # is established afresh, independent of the previously executed case.
    w = [alu("addiu",r,0,(r*17+3)) for r in range(1,32)]
    for reg, value in ((8,0x400),(9,0x500),(10,0x600),(11,0x700),
                       (16,U),(26,0x800),(27,0xa00)):
        w += [alu("addiu",reg,0,value)]
    w += [cop("ctc2",0,r) for r in range(3)] + [0]*4
    w += [mem("lqv",r,0,16*r) for r in range(32)] + [0]*8
    w += [vec("vmudh",30,31,31), vec("vrcp",30,0,31,8)] + [0]*4
    w += [vec("vxor",30,31,31)] + [0]*8
    if len(w) % 2: w += [0]
    return w


def epilogue():
    w = [0]*8 + [mem("sqv",r,26,16*r) for r in range(32)]
    w += [mem("sw",r,27,4*r) for r in range(32)]
    for r in range(3):
        w += [cop("cfc2",24,r)] + [0]*4 + [mem("sw",24,27,128+4*r)]
    w += [vec("vsar",29,0,0,8),vec("vsar",30,0,0,9),vec("vsar",31,0,0,10)]
    w += [0]*4 + [mem("sqv",r,27,192+16*(r-29)) for r in range(29,32)]
    w += [alu("ori",24,0,0x5041),mem("sw",24,27,140),13]
    return w


def image(body):
    w = prologue()+body+epilogue()
    if len(w) > 1024: raise ValueError(f"IMEM overflow: {len(w)} words")
    return w+[0]*(1024-len(w))


def specs():
    out = []

    def add(name, family, rules, packet, *, n=U, hypothesis=None, setup=(), note=""):
        out.append(dict(name=name, family=family, rules=rules, body=list(setup)+list(packet)*n,
                        units=n, hypothesis=hypothesis, note=note))

    vu = vec("vand",4,1,2)
    scalars = {
        "alu": alu("addiu",12,12,1), "scalar_load": mem("lw",12,8),
        "scalar_store": mem("sw",12,10), "vector_load": mem("lqv",5,8),
        "vector_store": mem("sqv",5,10), "mfc2": cop("mfc2",12,5),
        "mtc2": cop("mtc2",12,5), "cfc2": cop("cfc2",12,2), "ctc2": cop("ctc2",12,2),
    }
    for name,su in scalars.items():
        for reverse in (False, True):
            add(f"pair_{name}_{'vu_su' if reverse else 'su_vu'}", "pair_class", ["R02","R03","R09"],
                [vu,su] if reverse else [su,vu], n=128, hypothesis="pair_allowed")
    for name,packet in {
        "su_su": [alu("addiu",12,12,1),alu("addiu",13,13,1)],
        "vu_vu": [vec("vand",4,1,2),vec("vand",5,1,2)],
        "memory_memory": [mem("lqv",4,8),mem("sqv",5,10)],
    }.items(): add("same_unit_"+name,"same_unit",["R02"],packet,n=128,hypothesis="pair_forbidden")
    for producer in ("lqv","mtc2"):
        first = mem("lqv",4,8) if producer == "lqv" else cop("mtc2",12,4)
        for relation, second in (("raw",vec("vand",5,4,2)),("waw",vec("vand",4,1,2))):
            for reverse in (False,True):
                add(f"vector_{producer}_{relation}_{'reverse' if reverse else 'forward'}",
                    "vector_pair_conflict",["R03","R07"],[second,first] if reverse else [first,second],
                    n=128,hypothesis=("pair_allowed_directional_WAR" if relation=="raw" and reverse else "pair_forbidden"))
    for reverse in (False, True):
        add("vector_to_mfc2_"+str(int(reverse)),"vector_pair_conflict",["R03","R07"],
            [cop("mfc2",12,4),vu] if reverse else [vu,cop("mfc2",12,4)],n=128,
            hypothesis="pair_allowed_directional_WAR" if reverse else "pair_forbidden")
    add("group_wait_dependent_second", "group_wait", ["R07","R10"],
        [mem("lqv",4,8),alu("addiu",13,13,1),vec("vand",5,4,2)]+[0]*7)
    add("group_wait_independent_second", "group_wait", ["R07","R10"],
        [mem("lqv",4,8),alu("addiu",13,13,1),vec("vand",5,1,2)]+[0]*7)
    for ctrl in range(3):
        for move in ("ctc2","cfc2"):
            for reverse in (False, True):
                vector = vec("vadd",4,1,2) if ctrl != 1 else vec("vmrg",4,1,2)
                su = cop(move,12,ctrl)
                add(f"control_{move}_{ctrl}_{int(reverse)}","control_pair_conflict",["R04","R11"],
                    [vector,su] if reverse else [su,vector],n=128,
                    note="VCE control is deliberately disjoint from VADD's VCO; compare VCO/VCC and both orders.")
    for gap in range(5):
        filler = [vec("vand",20+i,1,2) for i in range(gap)]
        for name,producer,consumer,rules in (
            ("vector_raw",vu,vec("vxor",5,4,2),["R07"]),
            ("vector_load_use",mem("lqv",4,8),vec("vxor",5,4,2),["R07"]),
            ("mtc2_use",cop("mtc2",12,4),vec("vxor",5,4,2),["R07","R09"]),
        ):
            add(f"{name}_g{gap}","distance",rules,[producer]+filler+[consumer]+[0]*6,
                note="Gap counts intervening VU instructions; initial SU producer can pair with filler. Use frozen issue cycles, not source-line distance.")
        add(f"scalar_load_use_g{gap}","distance",["R08"],
            [mem("lw",12,8)]+[alu("addiu",15,15,1)]*gap+[alu("addu",13,12,14)]+[0]*4)
        add(f"scalar_alu_use_g{gap}","distance",["R08"],
            [alu("addiu",12,12,1)]+[alu("addiu",15,15,1)]*gap+[alu("addu",13,12,14)]+[0]*4)
        for kind,load,store in (("scalar",mem("lw",12,8),mem("sw",14,10)),
                                ("vector",mem("lqv",4,8),mem("sqv",5,10))):
            add(f"store_after_{kind}_load_g{gap}","load_store",["R09"],
                [load]+[0]*gap+[store]+[0]*4,
                note="Unrelated data and addresses; isolates the distance-two structural rule from RAW.")
        add(f"acc_chain_g{gap}","accumulator",["R12"],
            [vec("vmudh",4,1,2)]+[0]*gap+[vec("vmadh",5,1,2),vec("vsar",6,0,0,9)]+[0]*4)
        add(f"flags_carry_g{gap}","flags",["R11"],
            [vec("vaddc",4,1,2)]+[0]*gap+[vec("vadd",5,6,7)]+[0]*4)
        add(f"flags_compare_merge_g{gap}","flags",["R11"],
            [vec("vlt",4,1,2)]+[0]*gap+[vec("vmrg",5,6,7)]+[0]*4)
    for ring in (1,2,4,8):
        packet = [vec("vxor",4+i%ring,4+i%ring,2) for i in range(8)]
        add(f"register_reuse_ring{ring}","register_reuse",["R07"],packet)
    for addr in (0x400,0x408,0x410,0x418,0x480,0x488):
        for op in ("lqv","ldv","sqv","lw"):
            add(f"dmem_{op}_{addr:03x}","dmem_address",["R16","R17"],
                [mem(op,4,8),mem(op,5,9)],n=128,setup=[alu("addiu",9,0,addr)]+[0]*7,
                hypothesis="no_address_penalty",
                note="LQV/SQV at +8 transfer eight bytes; LQV preserves eight vector bytes. LDV always transfers eight bytes; LW always four. All effective addresses are recorded.")
    # Branches point at the following instruction after the delay slot. Taken
    # and untaken retire exactly the same words, so the NOP control is exact.
    for taken in (False,True):
        for filled in (False,True):
            for alignment in (0,4):
                pad = [0] if alignment==0 else []
                packet = pad+[vu,branch("beq",0,0 if taken else 12,1),
                              vec("vand",6,1,2) if filled else 0,alu("addiu",13,13,1)]
                packet += [0]*(8-len(packet))
                add(f"branch_t{int(taken)}_fill{int(filled)}_target{alignment}","branch",["R05","R06"],packet,
                    note="Filled slot is VU work; delay slot must single-issue. Forward target is PC+8; no skipped word.")
    for raw in (4,12,20,28):
        for producer in ("lqv","mtc2"):
            p = mem("lqv",4,8) if producer=="lqv" else cop("mtc2",12,4)
            add(f"fake_vmov_{producer}_de{raw}","raw_fake",["R13","R15"],
                [p,vec("vmov",6,raw,2,8)]+[0]*4,
                hypothesis="raw_de_false_pair_conflict",note="de aliases the same semantic lane4; raw five-bit field changes.")
            add(f"fake_vnop_{producer}_vd{raw}","raw_fake",["R15"],
                [p,vec("vnop",raw)]+[0]*4,
                hypothesis="VNOP_conflicts_MTC2_not_LQV")
    add("fake_vnop_ltv","raw_fake",["R15"],[mem("ltv",8,8),vec("vnop",8)]+[0]*4,
        hypothesis="VNOP_conflicts_LTV",note="Current ares_registers_v1 refuses transpose; no numeric prediction for that profile.")
    add("fake_vnop_ltv_disjoint","raw_fake",["R15"],[mem("ltv",8,8),vec("vnop",16)]+[0]*4,
        hypothesis="VNOP_disjoint_LTV",note="Same transpose group as control; VNOP raw VD is outside group8..15.")
    add("single_lane_to_reader","single_lane",["R13"],
        [vec("vmov",4,0,2,8),cop("mfc2",12,4)]+[0]*6)
    for name,packet in (
        ("reciprocal_high",[vec("vrcp",4,0,31,8),vec("vrcph",5,0,31,8)]),
        ("reciprocal_high_low_high",[vec("vrcph",4,0,31,8),vec("vrcpl",5,0,31,8),vec("vrcph",6,0,31,8)]),
    ): add(name,"divider_state",["R14"],packet+[0]*5,
           note="Zero-input special value only. This is not general reciprocal/rsqrt coverage or a divide-busy model.")
    # 64*11=704 retired body words; the full unrolled and short-loop NOP
    # controls have the same retired length and all images occupy 4KiB.
    eight = [vec("vand",4+i,1,2) for i in range(8)]
    add("imem_unrolled","imem",["R05","R06","R18"],eight+[alu("addiu",16,16,-1),0,0])
    body = eight+[alu("addiu",16,16,-1),branch("bne",16,0,-10),0]
    add("imem_short_loop","imem",["R05","R06","R18"],body,n=1,
        note="64 trips; counted dynamic body words match the unrolled case. No IMEM upload inside Count window and no RSP instruction cache premise.")
    return out


def build_manifest():
    initial = fixture(SEED)
    cases, images, outputs, traces = [], {}, {}, {}
    for case_id,spec in enumerate(specs()):
        target = image(spec["body"])
        result = execute(target,initial)
        p, ep = len(prologue()),len(epilogue())
        retired = len(result.trace)-p-ep
        control = image([0]*retired)
        null = execute(control,initial)
        assert len(result.trace)==len(null.trace)
        item = {k:v for k,v in spec.items() if k!="body"}
        item.update(id=case_id, body_pc=p*4, body_static_words=len(spec["body"]),
                    body_retired_words=retired, retired_words=len(result.trace),
                    body_words_sha256=hashlib.sha256(b"".join(w.to_bytes(4,"big") for w in spec["body"])).hexdigest(),
                    roles={})
        for role,words,res in (("case",target,result),("null",control,null)):
            key=f"p{case_id:03d}_{role}"
            binary=b"".join(w.to_bytes(4,"big") for w in words)
            images[key],outputs[key],traces[key] = binary,res.dmem,res.trace
            item["roles"][role] = dict(symbol=key,imem_sha256=hashlib.sha256(binary).hexdigest(),
                                       output_fnv1a32=f"{res.digest:08x}",output_sha256=res.sha256,
                                       break_pc=res.trace[-1].pc)
        cases.append(item)
    manifest = dict(schema=SCHEMA,evidence="HOST / UNCLEAN",seed=SEED,reps=REPS,rom=ROM_ID,
                    imem_bytes=4096,dmem_bytes=4096,fixture_sha256=hashlib.sha256(initial).hexdigest(),
                    fixture_fnv1a32=f"{fnv(initial):08x}",cases=cases,
                    orders=[order_for_rep(len(cases),r) for r in range(REPS)],
                    role_orders=[[roles_for(i,r) for i in range(len(cases))] for r in range(REPS)],
                    null_contract="All images are 4096 bytes; NOP-only body equals target's retired dynamic body-word count, including loop trips. Common prologue/epilogue are unchanged.")
    return manifest,images,outputs,traces


def generate(outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    manifest,images,outputs,traces=build_manifest()
    (outdir/"case_list.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    h = ["/* HOST generated: do not edit. */", "#include <stdint.h>",
         f'#define PAIR_CASES {len(manifest["cases"])}',f'#define PAIR_REPS {REPS}',f'#define PAIR_SEED 0x{SEED:08x}u',
         f'#define PAIR_MANIFEST_SHA "{digest(manifest)}"',
         "typedef struct { const char *name; const uint32_t *image[2]; uint32_t hash[2]; unsigned retired; unsigned break_pc[2]; } pair_case_t;"]
    asm=["/* HOST generated final RSP words, embedded as CPU read-only data. */",'.section .rodata.pair_images,"a",@progbits']
    for key,binary in images.items():
        h.append(f"extern const uint32_t {key}[1024];")
        asm += [".balign 8",f".globl {key}",f".type {key},@object",f"{key}:"]
        words=[int.from_bytes(binary[i:i+4],"big") for i in range(0,4096,4)]
        for pc,w in enumerate(words):
            asm += [f".word 0x{w:08x} /* {pc*4:03x}: {decode(w).assembly()} */"]
        asm += [f".size {key}, .-{key}"]
        (outdir/(key+".bin")).write_bytes(binary)
        (outdir/(key+".expected.bin")).write_bytes(outputs[key])
    h.append("static const pair_case_t pair_cases[PAIR_CASES] = {")
    for c in manifest["cases"]:
        a,b = c["roles"]["case"],c["roles"]["null"]
        h.append(f'{{"{c["name"]}", {{{a["symbol"]}, {b["symbol"]}}}, {{0x{a["output_fnv1a32"]}u, 0x{b["output_fnv1a32"]}u}}, {c["retired_words"]}, {{{a["break_pc"]}, {b["break_pc"]}}}}},')
    h.append("};")
    h.append("static const unsigned pair_order[PAIR_REPS][PAIR_CASES] = {")
    h += ["{"+",".join(map(str,row))+"}," for row in manifest["orders"]]
    h.append("};")
    h.append("static const uint8_t pair_null_first[PAIR_REPS][PAIR_CASES] = {")
    h += ["{"+",".join(str(int(roles[0]=="null")) for roles in row)+"}," for row in manifest["role_orders"]]
    h.append("};")
    (outdir/"cases_gen.h").write_text("\n".join(h)+"\n")
    (outdir/"microcode.S").write_text("\n".join(asm)+"\n")
    print(f'HOST: {len(manifest["cases"])} cases; {len(images)} 4096-byte images; case-list SHA256 {digest(manifest)}')
    return manifest


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--outdir",type=Path,required=True)
    generate(parser.parse_args().outdir)
