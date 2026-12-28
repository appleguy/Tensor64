"""Stream a bounded V stripe32 parity test to Flux. Emit aggregate proof only."""
import argparse
import inspect
import json
from pathlib import Path
import struct
import subprocess
import sys

from active_experts import BLOB, MODEL, REVISION, compile_probe, source
from export_v8 import IMAGE_BYTES, VALUES
from v6_packet_parity import READER
from weight_pair import Q4
import v8_value_stripe32 as layout


def checked_geometry():
    from array import array

    native = bytearray(layout.BAND_BYTES)
    edges = (0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff,
             0x0400, 0x8400, 0x3c00, 0xbc00, 0x7bff, 0xfbff)
    for k, at in enumerate(range(0, len(native), layout.BLOCK)):
        struct.pack_into("<H", native, at, edges[k % len(edges)])
        # Encode record identity as well as cycling all signed code bytes.
        struct.pack_into("<H", native, at+2, k)
        native[at+4:at+layout.BLOCK] = bytes((k*73+j*17) % 256 for j in range(layout.BLOCK-4))
    packed = layout.pack_band(native)
    seen = set()
    for row in range(layout.ROWS):
        for group in range(layout.GROUPS):
            at = layout.stripe_offset(row, group)
            orig = (row * layout.GROUPS + group) * layout.BLOCK
            if at in seen or layout.native_offset(at) != orig:
                raise ValueError("non-bijective layout")
            if packed[at:at+layout.BLOCK] != native[orig:orig+layout.BLOCK]:
                raise ValueError("changed synthetic record")
            seen.add(at)
    if layout.pack_band(array("B", native)) != packed:
        raise ValueError("alternate input buffer changed record bytes")
    if list(layout.iter_packed_bands(native * layout.VALUE_BANDS)) != [
        (i * layout.BAND_BYTES, packed) for i in range(layout.VALUE_BANDS)
    ]:
        raise ValueError("tensor iterator changed the band order")
    checks = (
        (layout.pack_band, (native[:-1],)), (layout.pack_band, (native+b"\x00",)),
        (layout.stripe_offset, (-1, 0)), (layout.stripe_offset, (64, 0)),
        (layout.stripe_offset, (0, 24)), (layout.native_offset, (1,)),
        (layout.native_offset, (layout.BAND_BYTES,)),
    )
    for fn, args in checks:
        try:
            fn(*args)
        except ValueError:
            continue
        raise ValueError("invalid extent accepted")
    return [struct.pack("<I", 0), native, packed], len(checks)


def v8_metadata(q4, q8):
    """Same cursor and directory edits as mixed_models, with metadata only."""
    other = {t.name: t for t in q8.tensors}
    expected = set(VALUES)
    if (q4.data_offset != 767200 or q4.alignment != 32 or len(q4.tensors) != 122
            or len(other) != 122 or other.keys() != {t.name for t in q4.tensors}):
        raise ValueError("unexpected publisher tensor directory")
    meta = bytearray(q4.data[:q4.data_offset])
    cursor, selected = 0, {}
    for base in q4.tensors:
        name = base.name
        t = other[name] if name in expected else base
        if name in expected:
            if (base.tensor_type.name not in ("Q4_K", "Q6_K") or t.tensor_type.name != "Q8_0"
                    or tuple(base.shape) != (768, 256) or tuple(t.shape) != (768, 256)
                    or t.n_bytes != layout.VALUE_BANDS * layout.BAND_BYTES):
                raise ValueError(f"unexpected V source {name}")
            selected[name] = (int(t.data_offset), int(q4.data_offset + cursor))
        field = base.field
        at = field.offset + sum(a.nbytes for a in field.parts[:-2])
        if (field.parts[-2].nbytes != 4 or field.parts[-1].nbytes != 8
                or struct.unpack_from("<IQ", meta, at) != (
                    int(base.tensor_type), base.data_offset - q4.data_offset)
                or t.n_bytes % q4.alignment):
            raise ValueError(f"invalid V8 publisher directory field: {name}")
        struct.pack_into("<IQ", meta, at, int(t.tensor_type), cursor)
        cursor += t.n_bytes
    if len(meta) + cursor != IMAGE_BYTES or list(selected) != VALUES:
        raise ValueError("unexpected canonical V8 extent or swaps")
    last = q4.tensors[-1]
    if last.name in expected or last.data_offset + last.n_bytes != len(q4.data):
        raise ValueError("final V8 byte is not the final Q4_K_M byte")
    return meta, selected


def run_probe(exe, arguments, chunks):
    with subprocess.Popen([f"/proc/self/fd/{exe}", *arguments], pass_fds=(exe,),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for chunk in chunks:
            proc.stdin.write(chunk)
        proc.stdin.close()
        raw = proc.stdout.read()
        if proc.wait():
            raise ValueError(f"native parity probe failed: {proc.returncode}")
    return json.loads(raw)


def verify_real(exe, ids):
    sys.path.insert(0, str(Path.home() / "llama.cpp/gguf-py"))
    from gguf import GGUFReader

    q4_path = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    for path, pin in ((q4_path, Q4), (MODEL, BLOB)):
        actual = subprocess.check_output(["zhash", str(path.resolve(strict=True))], text=True).split()[0]
        if actual != pin:
            raise ValueError("original publisher digest differs from pin")
    q4, q8 = GGUFReader(str(q4_path), "r"), GGUFReader(str(MODEL), "r")
    directory, selected = v8_metadata(q4, q8)
    q4_tensors = {t.name: t for t in q4.tensors}
    embed, norm = (q4_tensors[name] for name in ("token_embd.weight", "blk.0.attn_norm.weight"))
    if (embed.tensor_type.name != "Q6_K" or tuple(embed.shape) != (768, 32000)
            or norm.tensor_type.name != "F32" or tuple(norm.shape) != (768,)):
        raise ValueError("unexpected layer-zero normalization inputs")
    base4, base8 = memoryview(q4.data), memoryview(q8.data)
    band_rows = []

    def stream():
        yield directory
        # The final unchanged V8 tensor is the last Q4_M source tensor.
        yield base4[-1:]
        yield struct.pack("<3I", *ids)
        for token in ids:
            at = int(embed.data_offset) + token * 630
            yield base4[at:at+630]
        at = int(norm.data_offset)
        yield base4[at:at+3072]
        for key, (source, canonical) in selected.items():
            value = base8[source:source + layout.VALUE_BANDS * layout.BAND_BYTES]
            for delta, packed in layout.iter_packed_bands(value):
                src, dst = source + delta, canonical + delta
                native = value[delta:delta+layout.BAND_BYTES]
                band_rows.append(dict(tensor=key, band=delta // layout.BAND_BYTES, native_gguf_offset=src,
                                      v8_offset=dst, bytes=layout.BAND_BYTES))
                yield struct.pack("<I", dst)
                yield native
                yield packed

    checks = run_probe(exe, ["real"], stream())
    return dict(checks=checks, layers=len(selected), bytes=len(band_rows)*layout.BAND_BYTES,
                canonical_bytes=IMAGE_BYTES, input_ids=ids, revision=REVISION,
                pins={"Q4_K_M": Q4, "Q8_0": BLOB}, native_reader=READER, positions=band_rows)


def remote(code, ids):
    import os
    import types

    module = types.ModuleType("layout")
    exec(LAYOUT_CODE, module.__dict__)
    # All asset reads and packed working bands remain on Flux.
    globals()["layout"] = module
    exe = compile_probe(code, sanitize=True)
    try:
        native, negatives = checked_geometry()
        replay = run_probe(exe, [], native)
        result = {"layout": layout.LAYOUT, "synthetic": replay, "invalid_input_checks": negatives}
        if ids:
            result["real"] = verify_real(exe, ids)
        print(json.dumps(result, indent=2))
    finally:
        os.close(exe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs=3, type=int, metavar=("ID0", "ID1", "ID2"))
    args = parser.parse_args()
    if args.tokens and (len(set(args.tokens)) != 3 or not all(0 <= t < 32000 for t in args.tokens)):
        parser.error("expected three distinct saved prompt token IDs in 0..31999")
    here = Path(__file__).resolve().parent
    core = ("#define TB_V8\n" + source("tinybrain.c", READER)
            + "\n#define initialized vocab_initialized\n" + source("vocab.c", READER)
            + "\n#undef initialized\n" + (here/"v8_value_stripe32.h").read_text()
            + (here/"test_v8_value_stripe32.c").read_text())
    constants = (
        f"LAYOUT_CODE={Path(layout.__file__).read_text()!r}\nMODEL=Path({str(MODEL)!r})\n"
        f"BLOB={BLOB!r}\nQ4={Q4!r}\nREVISION={REVISION!r}\nREADER={READER!r}\n"
        f"IMAGE_BYTES={IMAGE_BYTES}\nVALUES={VALUES!r}\n"
    )
    wire = ("import json, os, struct, subprocess, sys\nfrom pathlib import Path\n" + constants
            + "\n".join(inspect.getsource(fn) for fn in (
                compile_probe, checked_geometry, v8_metadata, run_probe, verify_real, remote))
            + f"\nremote({core!r}, {args.tokens!r})\n")
    subprocess.run(["fleet-ssh", "flux", "/mnt/d/t64/lmeval-20261226/venv/bin/python", "-B", "-"],
                   input=wire, text=True, check=True)


if __name__ == "__main__":
    main()
