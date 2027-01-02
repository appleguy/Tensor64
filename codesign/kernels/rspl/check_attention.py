"""Compare four-query history scores with the integer kernel contract."""
from dataclasses import dataclass, replace
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from tooling import EVIDENCE, HERE, assemble, compile_rs, event_run, instructions, run
from attention_compare import modulo_dot, python_body, unrolled_rspl


@dataclass(frozen=True)
class Shape:
    dim: int
    queries: int

    @classmethod
    def read(cls, path):
        shape = json.loads(Path(path).read_text())["geometry"]
        if min(shape["heads"], shape["kv_heads"]) <= 0 or shape["heads"] % shape["kv_heads"]:
            raise ValueError("query heads must divide evenly among key/value heads")
        result = cls(shape["head_dim"], shape["heads"] // shape["kv_heads"])
        if result.dim % 8 or not 0 < result.dim <= 64 or result.output_end > 0xff0:
            raise ValueError("attention shape does not fit the tiled score kernel")
        return result

    @property
    def factors(self):
        return self.dim * 2 * self.queries

    @property
    def packet(self):
        return (self.factors + 4 * self.queries + 15) & -16

    @property
    def scales(self):
        return self.packet + self.dim * 16

    @property
    def scratch(self):
        return self.scales + 32

    @property
    def output(self):
        return self.scratch + 32

    @property
    def output_end(self):
        return self.output + 32 * self.queries


def tile_setup(shape):
    return f"""    move a0, zero
    addiu a1, zero, {shape.factors}
    move a2, s6
    addiu a3, zero, {shape.queries}"""


def query_tile(shape):
    return f"""query_head:
    move t0, a0
    move t1, s3
    addiu t2, a0, {shape.dim * 2}
    bgezal zero, attention_dot
    move t3, s5
    lw t6, 0(a1)
    move t3, s5
    move t4, s4
    bgezal zero, attention_scale
    move t5, a2
    addiu v0, s2, -1
    bnez v0, scores_ready
    sll v0, v1, 1
    addiu t0, zero, 16
    beq v0, t0, scores_ready
    addu t0, t0, a2
    addu t1, a2, v0
    addiu t2, zero, -32768
clear_padding:
    sh t2, 0(t1)
    sh zero, 16(t1)
    addiu t1, t1, 2
    bne t1, t0, clear_padding
    nop
scores_ready:
    addiu a0, a0, {shape.dim * 2}
    addiu a1, a1, 4
    addiu a3, a3, -1
    bnez a3, query_head
    addiu a2, a2, 32"""


def driver(shape, body):
    """One launch for all query heads of one KV head and all history tiles."""
    return f"""#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    vxor $v00, $v00, $v00
    lw s0, 0xff0(zero)
    lw s1, 0xff4(zero)
    lw s2, 0xff8(zero)
    addiu s3, zero, {shape.packet}
    addiu s4, zero, {shape.scales}
    addiu s5, zero, {shape.scratch}
    addiu s6, zero, {shape.output}
    addiu s7, zero, {shape.scales - shape.packet + 31}
    lw v1, 0xffc(zero)
history:
    mtc0 s3, COP0_DMA_SPADDR
    mtc0 s0, COP0_DMA_RAMADDR
    nop
    mtc0 s7, COP0_DMA_READ
{tile_setup(shape)}
read_wait:
    mfc0 v0, COP0_DMA_BUSY
    nop
    bnez v0, read_wait
    nop
{query_tile(shape)}
    mtc0 s6, COP0_DMA_SPADDR
    mtc0 s1, COP0_DMA_RAMADDR
    addiu v0, zero, {32 * shape.queries - 1}
    mtc0 v0, COP0_DMA_WRITE
    addiu s0, s0, {shape.scales - shape.packet + 32}
    addiu s1, s1, {32 * shape.queries}
    addiu s2, s2, -1
write_wait:
    mfc0 v0, COP0_DMA_BUSY
    nop
    bnez v0, write_wait
    nop
    bnez s2, history
    nop
    break
    nop
{body}
"""


def buffered_driver(shape, body, dmem_limit=0xff0):
    """Same history packets and result layout, with two slots for each DMA direction."""
    from dma_buffer import Layout, stream

    scale_offset = shape.dim * 16
    scratch = shape.packet
    if dmem_limit > 0xff0:
        raise ValueError("attention DMA must leave room for the launch parameters")
    layout = Layout.place(scale_offset + 32, 32 * shape.queries,
                          start=scratch + 32, limit=dmem_limit)
    compute = f"""    addiu s4, s3, {scale_offset}
{tile_setup(shape)}
{query_tile(shape)}"""
    return f"""#include <rsp.inc>
.set noreorder
.text
.balign 8
entry:
    vxor $v00, $v00, $v00
    lw s0, 0xff0(zero)
    lw s1, 0xff4(zero)
    lw s2, 0xff8(zero)
    lw v1, 0xffc(zero)
    addiu s5, zero, {scratch}
{stream(layout, compute)}
    break
    nop
{body}
"""


def rspl_body(text):
    lines = ["attention_dot:", *instructions(text, "attention_dot")]
    # Pairing requires an 8-byte aligned back-edge entry.
    result = []
    for line in lines:
        if line.endswith(":"):
            if line == "LABEL_attention_dot_0001:":
                result.append(".balign 8")
            result.append(line)
        else:
            result.append("    " + line)
    return "\n".join(result)


def halves(words):
    words = np.asarray(words, dtype=np.int64)
    return (words >> 16).astype(">u2").tobytes() + words.astype(">u2").tobytes()


def expected(query, keys, scales, up):
    """Vectorized translation of the independently written C att_score."""
    dot = (2 * (query.astype(np.int64) @ keys.astype(np.int64).T) + 0x8000) >> 16
    shifted = np.clip(dot << np.asarray(up)[:, None], -(1 << 31), (1 << 31) - 1)
    return np.clip((shifted * scales.astype(np.int64)) >> 16, -(1 << 31), (1 << 31) - 1)


def fixture(name, shape, code, query, keys, scales, up, want):
    count = len(keys)
    padded = (count + 7) & -8
    keys = np.pad(keys, ((0, padded - count), (0, 0)))
    scales = np.pad(scales, (0, padded - count))
    want = np.pad(want, ((0, 0), (0, padded - count)), constant_values=-(1 << 31))
    packet = bytearray()
    answer = bytearray()
    for start in range(0, padded, 8):
        lane = slice(start, start + 8)
        packet += keys[lane].T.astype(">i2").tobytes() + halves(scales[lane])
        for score in want[:, lane]:
            answer += halves(score)
    dmem = bytearray(4096)
    dmem[:shape.factors] = query.astype(">i2").tobytes()
    struct.pack_into(f">{shape.queries}I", dmem, shape.factors, *(1 << shift for shift in up))
    source, output = 0x200000, 0x280000
    struct.pack_into(">IIII", dmem, 0xff0, source, output, padded // 8, (count - 1) % 8 + 1)
    return event_run.Program(name, code, bytes(dmem), inputs=[(source, bytes(packet))],
                             outputs=[("rdram", output, bytes(answer))])


def c_case(check, shape, seed, count):
    """Read the upstream integer fixture arrays by reference without copying its source."""
    text = subprocess.check_output([str(check), str(seed), str(count)], text=True)
    fields = {}
    for line in text.splitlines():
        field, *values = line.split()
        if field == "query":
            fields.setdefault(field, []).append(int(values[2]))
        elif field in {"rotated", "key", "key_scale", "score"}:
            fields.setdefault(field, []).append(list(map(int, values)))
    up = fields["query"][:shape.queries]
    query = np.asarray(fields["rotated"][:shape.queries], np.int16)
    keys = np.asarray(fields["key"][0], np.int16).reshape(count, shape.dim)
    scales = np.asarray(fields["key_scale"][0], np.int32)
    want = np.asarray(fields["score"][:shape.queries], np.int32)
    np.testing.assert_array_equal(expected(query, keys, scales, up), want)
    return query, keys, scales, up, want


def extreme(shape, count=128):
    rng = np.random.default_rng(1379)
    query = rng.integers(-32768, 32768, (shape.queries, shape.dim), dtype=np.int16)
    keys = rng.integers(-32768, 32768, (count, shape.dim), dtype=np.int16)
    scales = rng.integers(0, 1 << 31, count, dtype=np.int32)
    up = [0, 1, 7, 14][:shape.queries] if shape.queries <= 4 else [14] * shape.queries
    # Independent positive/negative clamps, zero scale, and mixed-sign in-range dots.
    high_shift = int(np.argmax(up))
    query[high_shift] = 32767
    keys[0:6:2] = 32767
    keys[1:6:2] = -32768
    scales[:6] = [0, 0, 1, 1, 0x7fffffff, 0x7fffffff]
    return query, keys, scales, up, expected(query, keys, scales, up)


def legacy_fixture(code, shape, query, keys, count):
    """Replay the original three-query byte-key dot image at the same dimension."""
    if shape.dim != 64 or shape.queries < 3:
        raise ValueError("legacy comparison needs 64 features and three query heads")
    padded = (count + 7) & -8
    keys = keys[:count] >> 8
    keys = np.pad(keys, ((0, padded - count), (0, 0)))
    query = query[:3]
    want = query.astype(np.int64) @ keys.astype(np.int64).T
    packet = bytearray()
    output = bytearray()
    for start in range(0, padded, 8):
        lane = slice(start, start + 8)
        packet += keys[lane].T.astype(np.int8).tobytes()
        for score in want[:, lane]:
            # The legacy image writes low before high.
            words = halves(score)
            output += words[16:] + words[:16]
    dmem = bytearray(4096)
    q_addr, k_addr, out_addr = 0x100000, 0x200000, 0x280000
    struct.pack_into(">8I", dmem, 0xfc0, q_addr, k_addr, out_addr, padded // 8,
                     shape.dim, shape.dim * 8, 0x200, 0x800)
    return event_run.Program(f"legacy-byte-dot/{count}", code, bytes(dmem),
                             inputs=[(q_addr, query.astype(">i2").tobytes()), (k_addr, bytes(packet))],
                             outputs=[("rdram", out_addr, bytes(output))])


def solve_block(lines, name):
    from straight import solve

    order, info = solve(lines, tries=1, time_limit_s=1)
    print(f"{name}: CP-SAT {info}", flush=True)
    return order


def score_cases(shape, oracle, folder):
    cases = {"endpoints": extreme(shape)}
    if oracle:
        if shape.dim != 64 or shape.queries > 4:
            raise ValueError("the upstream C fixture has 64 features and four queries")
        check = folder / "integer-check"
        subprocess.run(["cc", "-O2", str(oracle), "-lm", "-o", str(check)], check=True)
        for seed, count in [(1, 1), (2, 7), (3, 8), (4, 9), (5, 24), (6, 64), (7, 127), (8, 128)]:
            cases[f"c-{count}"] = c_case(check, shape, seed, count)
    return cases


def comparison(settings):
    from choose_order import Comparison

    shape = Shape.read(settings["model"]) if "model" in settings else Shape(64, 4)
    oracle = HERE.parent / "attention" / "check.c" if (shape.dim == 64 and shape.queries <= 4) else None
    cases = None

    def unroll(source, folder):
        nonlocal cases
        cases = score_cases(shape, oracle, folder)
        return unrolled_rspl(shape.dim, source, folder)

    def link(listing, name):
        return driver(shape, listing if name == "cp-sat" else rspl_body(listing))

    def jobs(code):
        return [fixture(name, shape, code, *data) for name, data in cases.items()]

    return Comparison(link, jobs, "c-128" if oracle else "endpoints", unroll=unroll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="generated model description JSON")
    parser.add_argument("--oracle", type=Path, help="upstream attention/check.c")
    parser.add_argument("--legacy", type=Path, help="legacy attention.S to replay as a byte-dot control")
    parser.add_argument("--scheduler", type=Path, help="directory containing the library straight.py")
    args = parser.parse_args()
    shape = Shape.read(args.model)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    cases = score_cases(shape, args.oracle, EVIDENCE)
    jobs = []
    source = HERE / "attention_score.rspl"
    wide = unrolled_rspl(shape.dim)
    variants = {
        "attention-plain": rspl_body(compile_rs(source, "attention-plain")),
        "attention-reordered": rspl_body(compile_rs(source, "attention-reordered", reorder=True)),
        "attention-unrolled": rspl_body(compile_rs(wide, "attention-unrolled")),
        "attention-unrolled-reordered": rspl_body(compile_rs(wide, "attention-unrolled-reordered", reorder=True)),
        "attention-python-loop": python_body(shape.dim, rolled=True),
        "attention-python-unrolled": python_body(shape.dim, rolled=False),
    }
    if args.scheduler:
        sys.path.insert(0, str(args.scheduler))
        variants["attention-python-modulo"] = python_body(shape.dim, rolled=True, dot=modulo_dot())
        variants["attention-python-cp-sat"] = python_body(shape.dim, rolled=True, schedule=solve_block)
        variants["attention-python-unrolled-cp-sat"] = python_body(shape.dim, rolled=False, schedule=solve_block)
    for name, body in variants.items():
        source = driver(shape, body)
        code = assemble(source)
        (EVIDENCE / f"{name}-linked.S").write_text(source)
        (EVIDENCE / f"{name}.bin").write_bytes(code)
        print(f"{name}: {len(code)} IMEM bytes, {shape.output_end} DMEM bytes plus command", flush=True)
        jobs += [fixture(f"{name}/{case}", shape, code, *data) for case, data in cases.items()]
    if shape.queries > 1:
        single_shape = replace(shape, queries=1)
        code = assemble(driver(single_shape, variants["attention-unrolled-reordered"]))
        query, keys, scales, up, want = cases["endpoints"]
        jobs += [fixture(f"single-query/{head}", single_shape, code, query[head:head + 1], keys, scales,
                         up[head:head + 1], want[head:head + 1]) for head in range(shape.queries)]
    if args.legacy:
        code = assemble(args.legacy.read_text())
        print(f"legacy-byte-dot: {len(code)} IMEM bytes", flush=True)
        query, keys, *_ = cases["endpoints"]
        jobs += [legacy_fixture(code, shape, query, keys, count) for count in (8, 24, 64, 128)]
    results = run(jobs)
    for name, result in results.items():
        print(f"{name}: {result['us'] * 62.5:.0f} cycles, {result['us']:.3f} us, "
              f"{result['words']} words, {result['wrong']} wrong")
        if name.startswith("attention-") and name.rsplit("/", 1)[-1] in {"c-8", "c-24", "c-64", "c-128"}:
            rows = result["transfers"]
            read_bytes = sum(row["bytes"] for row in rows if not row["to_rdram"])
            write_bytes = sum(row["bytes"] for row in rows if row["to_rdram"])
            # The replay runs the RSP alone. Estimate a continuous same-bank PI
            # read using console3-build.py's SP rate ratio, for serialized rows.
            extra_us = sum(row["us"] - event_run.occupied(0) for row in rows) * (161329 / 135230 - 1)
            print(f"  DMA {read_bytes} B in, {write_bytes} B out; modeled busy {result['us'] + extra_us:.3f} us")


if __name__ == "__main__":
    main()
