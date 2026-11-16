#!/usr/bin/env python3
"""HOST: deterministic case generator for RSP opcode conformance probe."""
import argparse
import hashlib
import json
from pathlib import Path
from isa import RESERVED_VF, VF, alu, cop, decode, mem, vec
from oracle import execute, fixture, fnv

SEED = 0x29417B53
REPS = 7
ROM_ID = "t64_rsp_opcode_probe_v1"
SCHEMA = "t64_rsp_opcode_cases_v1"
VD_REG = 4


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def xorshift(state):
    state ^= state << 13 & 0xFFFFFFFF
    state ^= state >> 17
    state ^= state << 5 & 0xFFFFFFFF
    return state & 0xFFFFFFFF


def order_for_rep(count, rep):
    order = list(range(count))
    state = (SEED ^ (0x9E3779B9 * (rep + 1))) & 0xFFFFFFFF
    for i in range(count - 1, 0, -1):
        state = xorshift(state)
        j = state % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def roles_for(case_id, rep):
    return ["null", "case"] if xorshift(SEED ^ (case_id * 0x45D9F3B & 0xFFFFFFFF) ^ rep) & 1 else ["case", "null"]


def prologue():
    w = [alu("addiu", r, 0, (r * 17 + 3)) for r in range(1, 32)]
    for reg, value in ((26, 0x800), (27, 0xA00)):
        w += [alu("addiu", reg, 0, value)]
    w += [cop("ctc2", 0, r) for r in range(3)] + [0] * 4
    w += [mem("lqv", r, 0, 16 * r) for r in range(32)] + [0] * 8
    w += [vec("vmudh", 30, 31, 31), vec("vrcp", 30, 0, 31, 8)] + [0] * 4
    w += [vec("vxor", 30, 31, 31)] + [0] * 8
    if len(w) % 2:
        w += [0]
    return w


def epilogue():
    w = [0] * 8 + [mem("sqv", r, 26, 16 * r) for r in range(32)]
    w += [mem("sw", r, 27, 4 * r) for r in range(32)]
    for r in range(3):
        w += [cop("cfc2", 24, r)] + [0] * 4 + [mem("sw", 24, 27, 128 + 4 * r)]
    w += [vec("vsar", 29, 0, 0, 8), vec("vsar", 30, 0, 0, 9), vec("vsar", 31, 0, 0, 10)]
    w += [0] * 4 + [mem("sqv", r, 27, 192 + 16 * (r - 29)) for r in range(29, 32)]
    w += [alu("ori", 24, 0, 0x4F50), mem("sw", 24, 27, 140), 13]
    return w


def image(body):
    w = prologue() + body + epilogue()
    if len(w) > 1024:
        raise ValueError(f"IMEM overflow: {len(w)} words")
    return w + [0] * (1024 - len(w))


def make_setup(acc_sign="pos", with_flags=False):
    w = []
    if acc_sign == "pos":
        w += [vec("vmudh", 30, 20, 21), vec("vmadl", 30, 23, 19)]
    elif acc_sign == "neg":
        w += [vec("vmudh", 30, 22, 21), vec("vmadl", 30, 23, 19)]
    elif acc_sign == "zero":
        w += [vec("vmudh", 30, 31, 31)]
    else:
        raise ValueError("unknown acc_sign: " + acc_sign)
    if with_flags:
        w += [
            alu("ori", 24, 0, 0x1234), cop("ctc2", 24, 0),
            alu("ori", 24, 0, 0x5678), cop("ctc2", 24, 1),
            alu("ori", 24, 0, 0x009A), cop("ctc2", 24, 2),
        ]
    w += [0] * 8
    return w


def specs():
    out = []

    def add(name, family, op, *, vs=16, vt=17, vd=VD_REG, e=0, acc_sign="pos",
            with_flags=False, repeat=1, oracle_known=False, note=""):
        setup = make_setup(acc_sign=acc_sign, with_flags=with_flags)
        target = [vec(op, vd, vs, vt, e)] * repeat + [0] * 8
        out.append(dict(
            name=name,
            family=family,
            op=op,
            fn_code=VF[op],
            vs=vs,
            vt=vt,
            vd=vd,
            e=e,
            acc_sign=acc_sign,
            with_flags=with_flags,
            repeat=repeat,
            oracle_known=oracle_known,
            setup=setup,
            target=target,
            note=note,
        ))

    # 1. Known reference / calibration cases (oracle_known=True).
    add("ref_vnop", "reference", "vnop", vs=0, vt=0, acc_sign="pos", oracle_known=True)
    add("ref_vand", "reference", "vand", vs=2, vt=3, acc_sign="pos", oracle_known=True)
    add("ref_vmudh", "reference", "vmudh", vs=16, vt=17, acc_sign="pos", oracle_known=True)
    add("ref_vmadh", "reference", "vmadh", vs=16, vt=17, acc_sign="pos", oracle_known=True)
    add("ref_vmulf", "reference", "vmulf", vs=16, vt=17, acc_sign="pos", oracle_known=True)
    add("ref_vmacf", "reference", "vmacf", vs=16, vt=17, acc_sign="pos", oracle_known=True)

    # 2. Target opcodes: VMULQ, VMACQ, VRNDP, VRNDN (isolated, known vs/vt & ACC).
    add("vmulq_pos_acc", "target_vmulq", "vmulq", vs=16, vt=17, e=0, acc_sign="pos")
    add("vmulq_neg_acc", "target_vmulq", "vmulq", vs=16, vt=18, e=0, acc_sign="neg")
    add("vmulq_elem8", "target_vmulq", "vmulq", vs=16, vt=17, e=8, acc_sign="pos")

    add("vmacq_pos_acc", "target_vmacq", "vmacq", vs=16, vt=17, e=0, acc_sign="pos")
    add("vmacq_neg_acc", "target_vmacq", "vmacq", vs=16, vt=17, e=0, acc_sign="neg")
    add("vmacq_zero_vt", "target_vmacq", "vmacq", vs=31, vt=31, e=0, acc_sign="pos")

    add("vrndp_even_pos", "target_vrndp", "vrndp", vs=2, vt=17, e=0, acc_sign="pos")
    add("vrndp_odd_pos", "target_vrndp", "vrndp", vs=3, vt=17, e=0, acc_sign="pos")
    add("vrndp_odd_neg", "target_vrndp", "vrndp", vs=3, vt=17, e=0, acc_sign="neg")
    add("vrndp_odd_elem8", "target_vrndp", "vrndp", vs=3, vt=17, e=8, acc_sign="pos")

    add("vrndn_even_neg", "target_vrndn", "vrndn", vs=2, vt=17, e=0, acc_sign="neg")
    add("vrndn_odd_neg", "target_vrndn", "vrndn", vs=3, vt=17, e=0, acc_sign="neg")
    add("vrndn_odd_pos", "target_vrndn", "vrndn", vs=3, vt=17, e=0, acc_sign="pos")
    add("vrndn_odd_elem8", "target_vrndn", "vrndn", vs=3, vt=17, e=8, acc_sign="neg")

    # 3. Unrolled 64x timing cases for the four target opcodes.
    add("timing_vmulq_64", "timing_target", "vmulq", vs=16, vt=17, e=0, acc_sign="pos", repeat=64)
    add("timing_vmacq_64", "timing_target", "vmacq", vs=16, vt=17, e=0, acc_sign="pos", repeat=64)
    add("timing_vrndp_64", "timing_target", "vrndp", vs=3, vt=17, e=0, acc_sign="pos", repeat=64)
    add("timing_vrndn_64", "timing_target", "vrndn", vs=3, vt=17, e=0, acc_sign="neg", repeat=64)

    # 4. Neighboring and remaining reserved VU function codes.
    for name, fn_code in sorted(RESERVED_VF.items(), key=lambda kv: kv[1]):
        add(
            f"res_{fn_code:02d}_{name}",
            "reserved_vu",
            name,
            vs=16,
            vt=17,
            e=0,
            acc_sign="pos",
            with_flags=True,
            note=f"Reserved VU function code {fn_code} with non-zero vs/vt/ACC/flags",
        )

    return out


def extract_state(dmem, vd_reg):
    vd_off = 0x800 + 16 * vd_reg
    return dict(
        vd_hex=dmem[vd_off:vd_off + 16].hex(),
        acc_h_hex=dmem[0xAC0:0xAD0].hex(),
        acc_m_hex=dmem[0xAD0:0xAE0].hex(),
        acc_l_hex=dmem[0xAE0:0xAF0].hex(),
        vco_hex=f"{int.from_bytes(dmem[0xA80:0xA84], 'big') & 0xFFFF:04x}",
        vcc_hex=f"{int.from_bytes(dmem[0xA84:0xA88], 'big') & 0xFFFF:04x}",
        vce_hex=f"{int.from_bytes(dmem[0xA88:0xA8C], 'big') & 0xFFFF:04x}",
    )


def build_manifest():
    initial = fixture(SEED)
    cases, images, outputs, traces = [], {}, {}, {}
    p_len, ep_len = len(prologue()), len(epilogue())
    for case_id, spec in enumerate(specs()):
        body = spec["setup"] + spec["target"]
        target_img = image(body)
        result = execute(target_img, initial, allow_unknown=not spec["oracle_known"])
        retired = len(result.trace) - p_len - ep_len
        control_body = spec["setup"] + [0] * len(spec["target"])
        control_img = image(control_body)
        null_res = execute(control_img, initial, allow_unknown=False)
        assert len(result.trace) == len(null_res.trace)
        item = {k: v for k, v in spec.items() if k not in ("setup", "target")}
        item.update(
            id=case_id,
            body_pc=p_len * 4,
            body_static_words=len(body),
            body_retired_words=retired,
            retired_words=len(result.trace),
            body_words_sha256=hashlib.sha256(b"".join(w.to_bytes(4, "big") for w in body)).hexdigest(),
            roles={},
        )
        for role, words, res in (("case", target_img, result), ("null", control_img, null_res)):
            key = f"p{case_id:03d}_{role}"
            binary = b"".join(w.to_bytes(4, "big") for w in words)
            images[key], outputs[key], traces[key] = binary, res.dmem, res.trace
            role_info = dict(
                symbol=key,
                imem_sha256=hashlib.sha256(binary).hexdigest(),
                output_fnv1a32=f"{res.digest:08x}",
                output_sha256=res.sha256,
                break_pc=res.trace[-1].pc,
            )
            role_info.update(extract_state(res.dmem, spec["vd"]))
            item["roles"][role] = role_info
        cases.append(item)
    manifest = dict(
        schema=SCHEMA,
        evidence="HOST / UNCLEAN",
        seed=SEED,
        reps=REPS,
        rom=ROM_ID,
        imem_bytes=4096,
        dmem_bytes=4096,
        fixture_sha256=hashlib.sha256(initial).hexdigest(),
        fixture_fnv1a32=f"{fnv(initial):08x}",
        cases=cases,
        orders=[order_for_rep(len(cases), r) for r in range(REPS)],
        role_orders=[[roles_for(i, r) for i in range(len(cases))] for r in range(REPS)],
        null_contract="All images are 4096 bytes; null executes the identical setup followed by NOPs of equal retired dynamic count.",
    )
    return manifest, images, outputs, traces


def generate(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    manifest, images, outputs, traces = build_manifest()
    (outdir / "case_list.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    h = [
        "/* HOST generated: do not edit. */",
        "#include <stdint.h>",
        f'#define PROBE_CASES {len(manifest["cases"])}',
        f"#define PROBE_REPS {REPS}",
        f"#define PROBE_SEED 0x{SEED:08x}u",
        f'#define PROBE_MANIFEST_SHA "{digest(manifest)}"',
        "typedef struct { const char *name; const uint32_t *image[2]; uint32_t hash[2]; "
        "unsigned retired; unsigned break_pc[2]; uint8_t oracle_known; uint8_t vd_reg; } probe_case_t;",
    ]
    asm = [
        "/* HOST generated final RSP words, embedded as CPU read-only data. */",
        '.section .rodata.probe_images,"a",@progbits',
    ]
    for key, binary in images.items():
        h.append(f"extern const uint32_t {key}[1024];")
        asm += [".balign 8", f".globl {key}", f".type {key},@object", f"{key}:"]
        words = [int.from_bytes(binary[i:i + 4], "big") for i in range(0, 4096, 4)]
        for pc, w in enumerate(words):
            asm += [f".word 0x{w:08x} /* {pc * 4:03x}: {decode(w).assembly()} */"]
        asm += [f".size {key}, .-{key}"]
        (outdir / (key + ".bin")).write_bytes(binary)
        (outdir / (key + ".expected.bin")).write_bytes(outputs[key])
    h.append("static const probe_case_t probe_cases[PROBE_CASES] = {")
    for c in manifest["cases"]:
        a, b = c["roles"]["case"], c["roles"]["null"]
        h.append(
            f'{{"{c["name"]}", {{{a["symbol"]}, {b["symbol"]}}}, '
            f'{{0x{a["output_fnv1a32"]}u, 0x{b["output_fnv1a32"]}u}}, '
            f'{c["retired_words"]}, {{{a["break_pc"]}, {b["break_pc"]}}}, '
            f'{int(c["oracle_known"])}, {c["vd"]}}},'
        )
    h.append("};")
    h.append("static const unsigned probe_order[PROBE_REPS][PROBE_CASES] = {")
    h += ["{" + ",".join(map(str, row)) + "}," for row in manifest["orders"]]
    h.append("};")
    h.append("static const uint8_t probe_null_first[PROBE_REPS][PROBE_CASES] = {")
    h += ["{" + ",".join(str(int(roles[0] == "null")) for roles in row) + "}," for row in manifest["role_orders"]]
    h.append("};")
    (outdir / "cases_gen.h").write_text("\n".join(h) + "\n")
    (outdir / "microcode.S").write_text("\n".join(asm) + "\n")
    print(f'HOST: {len(manifest["cases"])} cases; {len(images)} 4096-byte images; case-list SHA256 {digest(manifest)}')
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, required=True)
    generate(parser.parse_args().outdir)
