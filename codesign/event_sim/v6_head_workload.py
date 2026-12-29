"""Original V6 Q8_0 CPU readout order; staged transport requires external grants."""

import argparse
import json
from pathlib import Path

from codesign.tick_e2e.codec import dumps
from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.workload import ModelWorkload

SOURCE = "benchmarks/n64/tinybrain/tinybrain.c:project_as"
IMAGE = "de98dd608aa353f24a2811cb0b543602713f177471e5509c9c46dd84cebddcca"
SECTOR = 512
BAND = 104448


def head_bands(directory):
    """Reproduce the stock CPU reader's retained boundary sector."""
    if directory["size"] != 408867040:
        raise ValueError("expected original V6 Think Q8_0 GGUF")
    (head,) = (tensor for tensor in directory["tensors"]
               if tensor["name"] == "token_embd.weight")
    width, rows = head["dims"]
    stride = width // 32 * 34
    if (head["type"], width, rows, head["bytes"]) != (8, 768, 32000, rows * stride):
        raise ValueError("expected original tied Q8_0 matrix")
    rows_per_band = BAND // stride
    for row in range(0, rows, rows_per_band):
        count = min(rows_per_band, rows - row)
        start = head["offset"] + row * stride
        valid_bytes = count * stride
        sector, skip = divmod(start, SECTOR)
        retained = SECTOR if row and skip else 0
        end = (start + valid_bytes + SECTOR - 1) // SECTOR
        first_sector = sector + retained // SECTOR
        yield dict(tensor=head["name"], row=row, rows=count,
                   valid_offset=start, valid_bytes=valid_bytes,
                   prefix_bytes=skip, retained_bytes=retained,
                   file_offset=first_sector * SECTOR, file_sector=first_sector,
                   sectors=end - first_sector, padded_bytes=(end - first_sector) * SECTOR)


def adapt(directory, *, event_prices=None):
    """Emit stock reader order with separate, conditional staged SD and PI events."""
    identity = f"v6-think-q8-0:{IMAGE}:head"
    events = []
    leases = []
    bindings = {}
    previous = ()
    bands = tuple(head_bands(directory))
    for index, band in enumerate(bands):
        stage = f"{index}.stage"
        pi = f"{index}.pi"
        use = f"{index}.cpu"
        cart = f"cart@{index}"
        ram = f"ram@{index}"
        retained = (f"boundary.{index}@0",) if band["retained_bytes"] else ()
        retains_next = index + 1 < len(bands) and bands[index + 1]["retained_bytes"]
        boundary_region = f"boundary.{index + 1}"
        boundary = (f"{boundary_region}@0",) if retains_next else ()
        size = Quantity(band["padded_bytes"], "byte", "GGUF directory", SOURCE)
        events.extend((
            Event(stage, "sd_stage", previous, ("sd", "cart"), SOURCE, "sd_stage",
                  size, writes=(cart,)),
            Event(pi, "pi_transfer", (stage,), ("pi", "cart"), SOURCE, "pi_transfer",
                  size, reads=(cart,), writes=(ram,)),
            Event(use, "cpu_head", (pi,), ("cpu",), SOURCE, "cpu_head",
                  reads=(ram,) + retained, writes=boundary),
        ))
        leases.extend((Lease("cart", index, stage, pi), Lease("ram", index, pi, use)))
        if boundary:
            leases.append(Lease(boundary_region, 0, use, f"{index + 1}.cpu"))
        bindings.update((event, band) for event in (stage, pi, use))
        previous = (use,)
    graph = Graph(tuple(events), tuple(leases), omissions=(
        "Attention, experts, embeddings and norms are outside this head slice.",
        "Staged media extents, RDRAM grants and physical service prices are external.",
    ))
    return ModelWorkload(graph, event_prices or {}, identity, bindings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    workload = adapt(json.loads(args.directory.read_text()))
    print(json.dumps(dict(identity=workload.identity, graph=json.loads(dumps(workload.graph)),
                          event_prices=workload.event_prices, bindings=workload.bindings),
                     separators=(",", ":")))


if __name__ == "__main__":
    main()
