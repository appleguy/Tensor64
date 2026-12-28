"""Verify the deployed V8S1 publisher and runtime in memory on Flux."""
import inspect
from pathlib import Path
import subprocess

import export_v8 as publisher
import v8_value_stripe32 as layout
from active_experts import BLOB, MODEL, REVISION, compile_probe, source
from verify_v8_value_stripe32 import checked_geometry, run_probe, v8_metadata
from weight_pair import Q4


def verify(exe):
    sys.path.insert(0, str(Path.home() / "llama.cpp/gguf-py"))
    from gguf import GGUFReader

    base_path = MODEL.with_name(MODEL.name.replace("Q8_0", "Q4_K_M"))
    for path, pin in ((base_path, Q4), (MODEL, BLOB)):
        digest = subprocess.check_output(["zhash", str(path.resolve(strict=True))],
                                         text=True).split()[0]
        if digest != pin:
            raise ValueError("original publisher digest differs from pin")
    q4, q8 = GGUFReader(str(base_path), "r"), GGUFReader(str(MODEL), "r")
    header, selected = v8_metadata(q4, q8)
    src4, src8 = memoryview(q4.data), memoryview(q8.data)
    segments = stripe32_segments(q4, q8)
    offset, tagged = next(segments)
    if offset or tagged[:4] != STRIPE_MAGIC or tagged[4:] != header[4:]:
        raise ValueError("tagged metadata differs beyond magic")
    tensors = {t.name: t for t in q4.tensors}
    embed, norm = (tensors[name] for name in ("token_embd.weight", "blk.0.attn_norm.weight"))
    if (embed.tensor_type.name != "Q6_K" or tuple(embed.shape) != (768, 32000)
            or norm.tensor_type.name != "F32" or tuple(norm.shape) != (768,)):
        raise ValueError("unexpected real layer-zero inputs")
    ids = [31899, 4, 25]
    counters = dict(native_tensors=0, native_bytes=0, stripe_bands=0, stripe_bytes=0)

    def stream():
        yield tagged
        yield src4[-1:]
        yield struct.pack("<3I", *ids)
        for token in ids:
            at = int(embed.data_offset) + token * 630
            yield src4[at:at+630]
        at = int(norm.data_offset)
        yield src4[at:at+3072]
        cursor = len(tagged)
        for t in q4.tensors:
            if t.name not in selected:
                at, view = next(segments)
                original = src4[t.data_offset:t.data_offset+t.n_bytes]
                if (at != cursor or view.obj is not q4.data or view != original):
                    raise ValueError(f"native tensor changed: {t.name}")
                cursor += len(view)
                counters["native_tensors"] += 1
                counters["native_bytes"] += len(view)
                continue
            origin, canonical = selected[t.name]
            if cursor != canonical:
                raise ValueError(f"V extent changed: {t.name}")
            yield struct.pack("<I", canonical)
            for band in range(layout.VALUE_BANDS):
                source_at = origin + band * layout.BAND_BYTES
                yield src8[source_at:source_at+layout.BAND_BYTES]
            for band in range(layout.VALUE_BANDS):
                at, packed = next(segments)
                if at != cursor or len(packed) != layout.BAND_BYTES:
                    raise ValueError(f"band extent changed: {t.name}, {band}")
                yield packed
                cursor += len(packed)
                counters["stripe_bands"] += 1
                counters["stripe_bytes"] += len(packed)
        if cursor != IMAGE_BYTES or next(segments, None) is not None:
            raise ValueError("wrong terminal extent")
        first_value = selected[VALUES[0]][1]
        synthetic, _ = checked_geometry()
        yield struct.pack("<I", first_value)
        for variant in synthetic[1:]:
            for _ in range(layout.VALUE_BANDS):
                yield variant

    result = run_probe(exe, [], stream())
    return dict(result=result, **counters, canonical_bytes=IMAGE_BYTES, metadata_bytes=len(header),
                magic=STRIPE_MAGIC.decode(), layout=layout.LAYOUT, input_ids=ids,
                checkpoint=REVISION, source_pins={"Q4_K_M": Q4, "Q8_0": BLOB})


def main():
    root = Path(__file__).resolve().parent
    core = ("#define TB_V8\n" + source("tinybrain.c", None)
            + "\n#define initialized vocab_initialized\n" + source("vocab.c", None)
            + "\n#undef initialized\n" + (root / "test_v8_value_deployment.c").read_text())
    constants = (
        f"LAYOUT_CODE={Path(layout.__file__).read_text()!r}\nMODEL=Path({str(MODEL)!r})\n"
        f"BLOB={BLOB!r}\nQ4={Q4!r}\nREVISION={REVISION!r}\n"
        f"IMAGE_BYTES={publisher.IMAGE_BYTES}\nVALUES={publisher.VALUES!r}\n"
        f"STRIPE_MAGIC={publisher.STRIPE_MAGIC!r}\n"
    )
    wire = ("import json, os, struct, subprocess, sys, types\nfrom pathlib import Path\n"
            + constants + "layout = stripe = types.ModuleType('layout')\n"
            + "exec(LAYOUT_CODE, layout.__dict__)\n"
            + "\n".join(inspect.getsource(fn) for fn in (
                compile_probe, checked_geometry, v8_metadata, publisher.stripe32_segments,
                run_probe, verify))
            + f"\nexe = compile_probe({core!r}, sanitize=True)\n"
            + "try:\n print(json.dumps(verify(exe), indent=2))\nfinally:\n os.close(exe)\n")
    subprocess.run(["fleet-ssh", "flux", "/mnt/d/t64/lmeval-20261226/venv/bin/python", "-B", "-"],
                   input=wire, text=True, check=True)


if __name__ == "__main__":
    main()
