"""Bounded, read-only compression screen for the pinned v6 Think Q8_0 GGUF.

Only aggregate sizes, timing and sample coordinates leave this process.
The split representation is a reversible proxy, independent of deployment.
"""

import argparse
from collections import Counter
from itertools import accumulate
import json
import math
from pathlib import Path
import statistics
import struct
import time
import zlib


MODEL_REVISION = "97075ade5107b384c1587ae6365dc40ecb754d72"
MODEL_BLOB = "de98dd608aa353f24a2811cb0b543602713f177471e5509c9c46dd84cebddcca"
MODEL_FILE = "tinybrainbot-360m-a75m-v6-think-Q8_0.gguf"
MODEL_BYTES, DIRECTORY, DATA = 408867040, 759477, 767200
BLOCK, PAGE, SECTOR, PI_ALIGN = 34, 131072, 512, 8
PI_CAP = 65536
CODE_BYTES = struct.Struct("2x32s")
HEADER = struct.Struct(">4sIII")
U32 = struct.Struct(">I")
RAW = 1 << 31
PROJECTIONS = ("attn_k", "attn_output", "attn_q", "attn_v")
EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


def align(size, quantum):
    return (size + quantum - 1) // quantum * quantum


def blocks(stream):
    """Check all 122 directory records against the native pinned reader."""
    if stream.seek(0, 2) != MODEL_BYTES:
        raise ValueError("unexpected model size")
    stream.seek(0)
    if stream.read(24) != struct.pack("<4sIQQ", b"GGUF", 3, 122, 37):
        raise ValueError("unexpected GGUF header")
    stream.seek(130)
    name = b"TinyBrainBot-360M-A75M-v6-Think"
    if stream.read(8 + len(name)) != struct.pack("<Q", len(name)) + name:
        raise ValueError("unexpected GGUF model")
    stream.seek(DIRECTORY)
    tensors = {}
    offset = 0

    def expect(name, shape, kind):
        nonlocal offset
        key = name.encode()
        record = (struct.pack("<Q", len(key)) + key
                  + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset))
        if stream.read(len(record)) != record:
            raise ValueError(f"unexpected GGUF directory entry {name}")
        stride = shape[0] // 32 * BLOCK if kind == 8 else shape[0] * 4
        tensors[name] = (DATA + offset, stride)
        offset += stride * math.prod(shape[1:])

    expect("output_norm.weight", (768,), 0)
    expect("token_embd.weight", (768, 32000), 8)
    for layer in range(12):
        for name, shape, kind in (
            ("attn_k", (768, 256), 8), ("attn_norm", (768,), 0),
            ("attn_output", (768, 768), 8), ("attn_q", (768, 768), 8),
            ("attn_v", (768, 256), 8), ("ffn_down_exps", (512, 768, 24), 8),
            ("ffn_gate_exps", (768, 512, 24), 8), ("ffn_gate_inp", (768, 24), 0),
            ("ffn_norm", (768,), 0), ("ffn_up_exps", (768, 512, 24), 8),
        ):
            expect(f"blk.{layer}.{name}.weight", shape, kind)
    if align(stream.tell(), 32) != DATA or DATA + offset != MODEL_BYTES:
        raise ValueError("unexpected GGUF data extent")
    return tensors


def samples(stream, tensors):
    def read(tensor, first, rows):
        offset, stride = tensors[tensor]
        stream.seek(offset + first * stride)
        data = stream.read(rows * stride)
        if len(data) != rows * stride:
            raise ValueError("short Q8_0 sample")
        return data

    for layer, experts in ((0, (0, 13)), (5, (5, 19)), (11, (9, 23))):
        for expert in experts:
            bands = [
                read(f"blk.{layer}.{name}.weight", expert * rows + start, 64)
                for name, rows in zip(EXPERTS, (512, 512, 768))
                for start in range(0, rows, 64)
            ]
            yield "expert", [layer, expert], bands
        for name in PROJECTIONS:
            rows = 256 if name in ("attn_k", "attn_v") else 768
            first = {0: 0, 5: rows // 2, 11: rows - 128}[layer]
            yield "attention", [layer, name, first], [
                read(f"blk.{layer}.{name}.weight", first, 128)
            ]
    for band in (0, 1, 2, 3, 62, 124, 187, 249):
        yield "tied_head", [band], [read("token_embd.weight", band * 128, 128)]


def planes(data):
    """Keep scale bytes unchanged and group the signed code bytes."""
    if not data or len(data) % BLOCK:
        raise ValueError("expected whole Q8_0 blocks")
    codes = b"".join(code for (code,) in CODE_BYTES.iter_unpack(data))
    return codes, data[::BLOCK], data[1::BLOCK]


def join_planes(packed):
    count = len(packed) // BLOCK
    if not count or len(packed) % BLOCK:
        raise ValueError("expected whole Q8_0 blocks")
    codes, low, high = packed[:count * 32], packed[count * 32:-count], packed[-count:]
    data = bytearray(len(packed))
    data[::BLOCK], data[1::BLOCK] = low, high
    for i in range(count):
        data[i * BLOCK + 2:(i + 1) * BLOCK] = codes[i * 32:(i + 1) * 32]
    return bytes(data)


def encode(data):
    chunks = [data[i:i + PAGE] for i in range(0, len(data), PAGE)]
    frames = []
    for chunk in chunks:
        compressed = zlib.compress(chunk, level=1, wbits=-15)
        use_raw = align(len(compressed) + 4, PI_ALIGN) >= align(len(chunk) + 4, PI_ALIGN)
        payload = chunk if use_raw else compressed
        frame = U32.pack(len(payload) | (RAW if use_raw else 0)) + payload
        frames.append(frame.ljust(align(len(frame), PI_ALIGN), b"\0"))
    table = HEADER.pack(b"V6L1", len(data), PAGE, len(chunks))
    table += b"".join(U32.pack(offset) for offset in accumulate(map(len, frames), initial=0))
    return table.ljust(align(len(table), PI_ALIGN), b"\0") + b"".join(frames)


def index(data):
    magic, size, page, count = HEADER.unpack_from(data)
    if magic != b"V6L1" or page != PAGE or not size or count != math.ceil(size / PAGE):
        raise ValueError("bad frame header")
    table = align(HEADER.size + U32.size * (count + 1), PI_ALIGN)
    offsets = struct.unpack_from(f">{count + 1}I", data, HEADER.size)
    if offsets[0] or table + offsets[-1] != len(data) or any(
        b <= a or b % PI_ALIGN for a, b in zip(offsets, offsets[1:])
    ):
        raise ValueError("bad frame offsets")
    frames = []
    for start, end in zip(offsets, offsets[1:]):
        flag = U32.unpack_from(data, table + start)[0]
        length = flag & ~RAW
        if not length or align(length + 4, PI_ALIGN) != end - start:
            raise ValueError("bad frame length")
        frames.append((table + start + 4, length, bool(flag & RAW)))
    return size, table, offsets, frames


def decode(data):
    size, _, _, frames = index(data)
    result = bytearray()
    for start, length, raw in frames:
        payload = data[start:start + length]
        out = payload if raw else zlib.decompress(payload, wbits=-15)
        if len(out) != min(PAGE, size - len(result)):
            raise ValueError("bad decoded frame length")
        result.extend(out)
    return bytes(result)


def traffic(frame_lengths, table):
    # Frame lengths already include the frame header and PI alignment.
    return {
        "pi_bytes": table + sum(frame_lengths),
        "sd_bytes": align(table, SECTOR) + sum(align(n, SECTOR) for n in frame_lengths),
        "cart_extent_bytes": align(table + sum(frame_lengths), PAGE),
    }


def pi_bursts(lengths):
    """Sequential requests from a page-aligned start, cut like Image C PI."""
    start = count = 0
    for length in lengths:
        end = start + length
        while start < end:
            start += min(end - start, PAGE - start % PAGE, PI_CAP)
            count += 1
    return count


def entropy_bytes(histograms):
    bits = 0.0
    for counts in histograms:
        total = sum(counts.values())
        bits += sum(n * math.log2(total / n) for n in counts.values())
    return math.ceil(bits / 8)


def profile(bands):
    grouped = [planes(band) for band in bands]
    original = b"".join(bands)
    packed = b"".join(b"".join(parts) for parts in grouped)
    histograms = [Counter() for _ in range(3)]
    for band in grouped:
        for histogram, data in zip(histograms, band):
            histogram.update(data)
    sizes = [len(band) for band in bands]
    cuts = tuple(accumulate(sizes, initial=0))
    native_frames = [min(PAGE, len(original) - start) for start in range(0, len(original), PAGE)]
    native = dict(traffic(native_frames, 0), pi_bursts=pi_bursts(sizes))
    result = {"native": native, "entropy_bytes": entropy_bytes(histograms)}
    for name, source in (("gguf_order", original), ("split_planes", packed)):
        encoded = encode(source)
        decoded = decode(encoded)
        if decoded != source:
            raise ValueError("frame round trip differs")
        if name == "split_planes" and any(
            join_planes(decoded[a:b]) != band for a, b, band in zip(cuts, cuts[1:], bands)
        ):
            raise ValueError("plane round trip differs")
        _, table, offsets, frames = index(encoded)
        lengths = [b - a for a, b in zip(offsets, offsets[1:])]
        times = []
        for _ in range(5):
            start = time.process_time_ns()
            for _ in range(8):
                decode(encoded)
            times.append((time.process_time_ns() - start) / 8)
        result[name] = dict(
            traffic(lengths, table),
            table_bytes=table, raw_frames=sum(raw for _, _, raw in frames),
            frame_pi_bytes=lengths, pi_bursts=pi_bursts([table, *lengths]),
            decode_ns=round(statistics.median(times)),
        )
    return result


def measure(model):
    if (model.name != MODEL_FILE or model.parent.name != MODEL_REVISION
            or model.resolve(strict=True).name != MODEL_BLOB):
        raise ValueError("expected the admitted publisher cache snapshot and blob identity")
    with model.open("rb") as stream:
        tensors = blocks(stream)
        return {
            "revision": MODEL_REVISION, "lfs_oid": MODEL_BLOB, "model_bytes": MODEL_BYTES,
            "runtime_zlib": zlib.ZLIB_RUNTIME_VERSION,
            "samples": [dict(family=family, coordinates=coords, **profile(bands))
                        for family, coords, bands in samples(stream, tensors)],
        }


def price(evidence, depth):
    """Gross payload sensitivity with fixed-depth-four resident1 traffic counts."""
    sample = evidence["samples"]
    experts = [x for x in sample if x["family"] == "expert"]
    head = [x for x in sample if x["family"] == "tied_head" and x["coordinates"][0] >= 62]
    fixed = depth["results"]["fixed"]["timing"]["4"]["resident1"]
    steps = len(depth["step_gain_count_vs_fixed8"]["fixed"]["resident1"]["4"])
    ranks = 48
    # The accepted depth policy retains one 144-sector read per rank.
    short_jobs = ranks * steps
    full_jobs = fixed["posted"] - short_jobs
    expert_output = ranks * experts[0]["native"]["pi_bytes"]
    head_output = 250 * head[0]["native"]["pi_bytes"]
    baseline_sd = (full_jobs * PAGE + short_jobs * 144 * SECTOR) / steps
    output = {"steps": steps, "baseline_ms": fixed["wall"]["mean"],
              "sd_baseline_bytes_per_token": baseline_sd,
              "expert_output_bytes": expert_output, "head_output_bytes": head_output}
    for codec in ("gguf_order", "split_planes", "entropy"):
        if codec == "entropy":
            # Fractional, zero-metadata first-order reference without sector rounding.
            e = sum(x["entropy_bytes"] for x in experts) / len(experts)
            h = sum(x["entropy_bytes"] for x in head) / len(head)
            sd_saved = baseline_sd * (1 - ranks * e / expert_output)
        else:
            e = statistics.mean(x[codec]["pi_bytes"] for x in experts)
            h = statistics.mean(x[codec]["pi_bytes"] for x in head)
            frames = [x[codec]["frame_pi_bytes"] for x in experts]
            full = statistics.mean(align(n, SECTOR) for f in frames for n in f[:-1])
            short = statistics.mean(align(f[-1], SECTOR) for f in frames)
            # Price a separately fetched table sector per routed expert per token.
            sd_saved = baseline_sd - (full_jobs * full + short_jobs * short) / steps - ranks * SECTOR
        expert_pi_saved = expert_output - ranks * e
        head_pi_saved = head_output - 250 * h
        sd_ms = sd_saved / 10_300
        expert_pi_ms, head_pi_ms = expert_pi_saved / 49_330, head_pi_saved / 49_330
        output[codec] = {
            "sd_saved_bytes": sd_saved, "expert_pi_saved_bytes": expert_pi_saved,
            "head_pi_saved_bytes": head_pi_saved, "sd_gross_ms": sd_ms,
            "expert_pi_gross_ms": expert_pi_ms, "head_pi_gross_ms": head_pi_ms,
            "sd_only_zero_decoder_ms": output["baseline_ms"] - sd_ms,
            "all_links_zero_decoder_ms": output["baseline_ms"] - sd_ms - expert_pi_ms - head_pi_ms,
            "serial_expert_sd_breakeven_mb_s": expert_output / (1000 * sd_ms),
            "serial_expert_sd_pi_breakeven_mb_s": expert_output / (1000 * (sd_ms + expert_pi_ms)),
            "serial_head_pi_breakeven_mb_s": head_output / (1000 * head_pi_ms),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="pinned GGUF snapshot, or sample JSON with --depth")
    parser.add_argument("--depth", type=Path, help="accepted depth/search.json for payload pricing")
    args = parser.parse_args()
    result = (price(json.loads(args.input.read_text()), json.loads(args.depth.read_text()))
              if args.depth else measure(args.input))
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()

# Author · Codex GPT-6 · 01a2b940-b277-7f71-b448-cd0915ad0de2 · trial-dlq.12.45.11.11
