"""Replay the archived HVW cuts as a dense object, without expert routing."""
import json
from pathlib import Path
import sys

from codesign.event_sim import haidass_joint_readout as dense
from codesign.tick_e2e.model_description import Packet
from codesign.tick_e2e.shape_placement import describe, compile_slots


def records(receipt, config):
    wave, _ = dense.bind(receipt)
    trace = dense.solve(receipt, config)
    model = dict(schema="tick-model-v1", architecture="Haidass-" + dense.REVISION,
                 routing="dense", layers=dense.LAYERS, experts=0, top_k=0,
                 image=wave.requests[0].band.image)
    start, end = wave.grants["rdram"].windows[0]
    packets = []
    cursor = start
    # Only the forward two-band issue plan uses distinct, contiguous storage.
    # A serial plan can reuse band 1 before band 2 is needed.
    for req, (source, dest, size) in zip(wave.requests, trace["transfers"], strict=True):
        if (source, dest, size) != (req.band.source, cursor, req.band.pi_bytes):
            raise ValueError("dense stream is not a contiguous retained object")
        packets.append(Packet(req.id, req.band, cursor-start, req.consumers, req.known_after))
        cursor += size
    if cursor != wave.grants["rdram"].windows[-1][1] or end <= start:
        raise ValueError("partial readout extent")
    layer = model["layers"] - 1
    size = cursor-start
    obj = describe(model, [(layer, "tied_w8", size, packets)],
                   {layer: dict(alignment=8, guard_before=0, guard_after=0)})
    yield "shape_dense_model", obj
    yield "shape_dense_trace", trace
    # Byte benefit of avoiding one hypothetical reload. No live grant or speed credit.
    for suffix, limit in (("",cursor), ("_tight",cursor-1)):
        grant = dict(address_space="rdram", publication="admitted_visit",
                     windows=[[start,limit]], exclusions=[])
        plan, audit = compile_slots(obj, grant, {layer:[size]})
        if suffix:
            assert plan["slots"] == [] and audit["selected"] == 0
        else:
            slot, = plan["slots"]
            assert slot["rank"] is None and slot["payload"] == [start,cursor]
            assert audit["selected"] == size
        yield "shape_dense"+suffix+"_grant", grant
        yield "shape_dense"+suffix, plan


if __name__ == "__main__":
    src, cfg, out = map(Path, sys.argv[1:])
    for key, obj in records(json.loads(src.read_text()), json.loads(cfg.read_text())):
        dest = out / (key+".json")
        text = json.dumps(obj,indent=2)+"\n"
        if dest.exists():
            if dest.read_text() != text:
                raise ValueError(f"changed evidence at {dest}")
        else:
            with dest.open("x") as output:
                output.write(text)
        print(dest)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
