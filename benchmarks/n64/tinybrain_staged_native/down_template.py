"""Derive the V8 bypass template from admitted band descriptors."""
from itertools import groupby
import json
from pathlib import Path
import sys

from codesign.event_sim.v8_layer_replay import admit_layer
from codesign.tick_e2e.down_successors import successors


def batches(requests):
    for expert, group in groupby(requests, key=lambda r: r.band.expert):
        yield expert, list(group)


def describe(batch):
    split = next(i for i,r in enumerate(batch) if r.band.role == "down")
    down = batch[split:]
    first = down[0].band
    for i, req in enumerate(down):
        b = req.band
        if ((b.image, b.layer, b.expert, b.role) != (first.image, first.layer, first.expert, "down")
                or b.row != i*64 or b.file_offset != first.file_offset+i*first.sd_bytes
                or b.lba != first.lba+i*first.sd_sectors or b.pi_bytes != b.sd_bytes
                or (b.sd_bytes,b.valid_bytes) != (first.sd_bytes,first.valid_bytes)):
            raise ValueError("inconsistent V8 down extent")
    return (split, successors(down, landing_bytes=65536, scratch_bytes=65536),
            first.sd_sectors, first.valid_bytes)


def descriptors(timed):
    demand = json.loads((timed/"planned-resident/SIM-PHYSICAL-DEMAND.json").read_text())
    routes = json.loads((timed/"staged-route/SIM-ROUTES.json").read_text())
    layers = sorted({r["layer"] for r in routes["positions"] if r["phase"] == 2})
    if layers != list(range(len(layers))):
        raise ValueError("incomplete layer index")
    return [admit_layer(demand, routes, layer) for layer in layers]


def render(layers):
    shapes = []
    for _, _, reqs, _, _, _ in layers:
        shape, = {describe(batch) for _,batch in batches(reqs)}
        shapes.append(shape)
    table, = {s[1] for s in shapes}
    sectors = [s[2] for s in shapes]
    valid = [s[3] for s in shapes]
    def vector(values):
        return ", ".join(map(str,values))
    return f"""/* Local bypass down ordinals. Validate the live descriptor before posting. */
enum {{ DOWN_COUNT = {len(table)} }};
static inline unsigned down_next(unsigned ordinal)
{{
    static const unsigned char next[] = {{{vector(table)}}};
    return ordinal < DOWN_COUNT ? next[ordinal] : DOWN_COUNT;
}}
static inline unsigned down_sectors(unsigned layer)
{{
    static const unsigned char sectors[] = {{{vector(sectors)}}};
    return layer < {len(layers)}u ? sectors[layer] : 0u;
}}
static inline unsigned down_valid(unsigned layer)
{{
    static const unsigned short valid[] = {{{vector(valid)}}};
    return layer < {len(layers)}u ? valid[layer] : 0u;
}}
/* Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79 */
"""


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(render(descriptors(Path(sys.argv[1]))))

# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
