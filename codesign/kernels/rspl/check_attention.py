"""Compare four-query history scores with the integer kernel contract."""
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from tooling import EVIDENCE, HERE, assemble, compile_rs, event_run, instructions, run


@dataclass(frozen=True)
class Shape:
    dim: int
    queries: int

    @classmethod
    def read(cls, path):
        shape = json.loads(Path(path).read_text())["geometry"]
        if shape["heads"] % shape["kv_heads"]:
            raise ValueError("query heads must divide evenly among key/value heads")
        result = cls(shape["head_dim"], shape["heads"] // shape["kv_heads"])
        if result.dim % 8 or not 0 < result.dim or result.output_end > 0xff0:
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
    move a0, zero
    addiu a1, zero, {shape.factors}
    move a2, s6
    addiu a3, zero, {shape.queries}
read_wait:
    mfc0 v0, COP0_DMA_BUSY
    nop
    bnez v0, read_wait
    nop
query_head:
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
    addiu a2, a2, 32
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
    up = fields["query"]
    query = np.asarray(fields["rotated"], np.int16)
    keys = np.asarray(fields["key"][0], np.int16).reshape(count, shape.dim)
    scales = np.asarray(fields["key_scale"][0], np.int32)
    want = np.asarray(fields["score"], np.int32)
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


def main():
    shape = Shape.read(sys.argv[1])
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    cases = {"endpoints": extreme(shape)}
    if len(sys.argv) > 2:
        check = EVIDENCE / "integer-check"
        subprocess.run(["cc", "-O2", sys.argv[2], "-lm", "-o", str(check)], check=True)
        for seed, count in [(1, 1), (2, 7), (3, 8), (4, 9), (5, 24), (6, 64), (7, 127), (8, 128)]:
            cases[f"c-{count}"] = c_case(check, shape, seed, count)
    jobs = []
    for name in ("attention-plain", "attention-reordered"):
        source = driver(shape, rspl_body(compile_rs(HERE / "attention_score.rspl", name, reorder=name.endswith("reordered"))))
        code = assemble(source)
        (EVIDENCE / f"{name}-linked.S").write_text(source)
        (EVIDENCE / f"{name}.bin").write_bytes(code)
        print(f"{name}: {len(code)} IMEM bytes, {shape.output_end} DMEM bytes plus command", flush=True)
        jobs += [fixture(f"{name}/{case}", shape, code, *data) for case, data in cases.items()]
    for name, result in run(jobs).items():
        print(f"{name}: {result['us'] * 62.5:.0f} cycles, {result['us']:.3f} us, "
              f"{result['words']} words, {result['wrong']} wrong")


if __name__ == "__main__":
    main()
