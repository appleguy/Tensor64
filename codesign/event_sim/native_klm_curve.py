"""Live-position Tick schedules at fixed c128 allocation, with serial prefill apart."""
import argparse
from dataclasses import asdict, replace
import json
from math import ceil
import sys

from .resource_dag import Task, schedule_tasks


def templates(shapes=None, *, staging_bytes=1 << 20, pinned=False):
    """Resolve the ONNX graph once. Only attention and lexical presence vary."""
    from .native_klm import CONTEXT, RECIPES, PROPOSALS, graph, footprint
    from .projection_tick import CAPACITIES, PI_MB_S, PI_SETUP_US, TICK_HZ
    from .scaled_tick import attention_stages, program

    def ticks(us):
        return ceil(us * TICK_HZ / 1e6)

    cases = {}
    if shapes is None:
        shapes = dict(RECIPES, S6_early4=PROPOSALS["S6_early4"])
    for name, shape in shapes.items():
        g = graph("S1", CONTEXT, dense=shape)
        mem = footprint("S1", CONTEXT, dense=shape)
        tasks, info = program(g, mem, staging_bytes=staging_bytes, pinned=pinned)
        output, _ = g.graph["outputs"]["logits"]
        norm, = (p for p in g.predecessors(output) if g.nodes[p]["op"] == "RMSNorm")
        varying, attention = {}, {}
        for node, data in g.nodes(data=True):
            if data["op"] == "GroupedCausalAttention":
                a = data["attrs"]
                attention[node] = a
                for live in range(1, CONTEXT + 1):
                    for stage in attention_stages(min(a["span"], live), a["heads"], a["head_dim"]):
                        varying.setdefault(f"{node}.{stage.name}", []).append(ticks(stage.us))
            elif data["op"] == "HashedLexicalRows":
                # No previous document. One pair, three triples and four four-grams.
                # Keep the CPU hash cost even where every address is masked.
                banks = (0, 1, 4) + (8,) * (CONTEXT - 3)
                aligned = 8 * ceil((shape.lexical + 2 + 6) / 8)
                varying[f"{node}.rows"] = [ticks(n * PI_SETUP_US + n * aligned / PI_MB_S)
                                           for n in banks]
        baseline = {t.name: t.ticks for t in tasks}
        assert len(attention) == shape.layers - len(shape.delta_sites)
        assert len(varying) == 3 * len(attention) + 1
        assert all(baseline[key] == values[-1] for key, values in varying.items())
        cases[name] = dict(tasks=[asdict(t) for t in tasks], varying=varying, attention=attention,
                           readout=[norm + ".", output + "."], rdram_bytes=info["rdram_bytes"])
    return dict(context=CONTEXT, tick_hz=TICK_HZ, resources=CAPACITIES, cases=cases,
                staging_bytes=staging_bytes, pinned=pinned)


def live_cost(case, resources, live):
    """Price one last input, or an earlier prompt row without readout."""
    varying = case["varying"]
    tasks = [replace(task, ticks=varying[task.name][live - 1])
             if task.name in varying else task for task in case["tasks"]]
    drop = tuple(case["readout"])
    body = [task for task in tasks if task.name != "sample" and not task.name.startswith(drop)]
    return (schedule_tasks(tasks, resources).makespan_ticks,
            schedule_tasks(body, resources).makespan_ticks)


def replay(packet):
    """Sum exact integer ticks. Each prompt row starts after the prior one drains."""
    context = packet["context"]
    ms = 1000 / packet["tick_hz"]
    rows = {}
    for name, template in packet["cases"].items():
        case = dict(template, tasks=[t if isinstance(t, Task) else Task(**t) for t in template["tasks"]])
        decode, prefill, body = {}, {}, {}
        elapsed = 0
        for live in range(1, context + 1):
            full, intermediate = live_cost(case, packet["resources"], live)
            decode[live] = full * ms
            prefill[live] = (elapsed + full) * ms
            body[live] = intermediate * ms
            elapsed += intermediate
        rows[name] = dict(decode_ms=decode, serial_prefill_ms=prefill,
                          intermediate_ms=body, rdram_bytes=case["rdram_bytes"])
    return dict(evidence="SIM-UNVALIDATED", capacity=context, staging_bytes=packet.get("staging_bytes", 1 << 20),
                live="Number of input IDs through the row being processed, inclusive.",
                prefill="Serial rows, shared KV. Reload body per row, readout on final row only.",
                decode="For prompt P and N predicted IDs including stop, sum P+1 through P+N-1.",
                limits="P+N <= 128. No cold model load, tokenizer, batched prefill or viewer time.",
                cases=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true", help="emit replay inputs for another host")
    modes.add_argument("--replay", action="store_true", help="read prepared inputs from stdin")
    args = cli.parse_args()
    inputs = json.load(sys.stdin) if args.replay else templates()
    print(json.dumps(inputs if args.prepare else replay(inputs)))
