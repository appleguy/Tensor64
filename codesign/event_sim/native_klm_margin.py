"""Bound c128 native FP16 host issue, staging and live-reply costs.

Use a lengths-only transfer.json via stdin. Preserve the first-prediction
accounting in native_klm_curve. No request or answer text is needed.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from math import ceil
import sys

from .native_klm_curve import live_cost
from .native_klm_fp16 import ledger, scalar_case
from .resource_dag import Task, schedule_tasks


def panel_lengths(doc):
    """Return inclusive input lengths and output decisions, counting stop once."""
    pairs = []
    ids = set()
    reasons = Counter()
    for row in doc["records"]:
        p, n = row["prompt_tokens"], row["length"]
        if row["id"] in ids or min(p, n) < 1 or p + n > 128:
            raise ValueError("duplicate ID or invalid c128 length")
        present = row["stop"] is not None
        body = row["token_count"] if "token_count" in row else len(row["tokens"])
        if n != body + present or present != (row["reason"] != "cap"):
            raise ValueError("inconsistent stop accounting")
        ids.add(row["id"])
        pairs.append((p, n))
        reasons[row["reason"]] += 1
    if not pairs:
        raise ValueError("empty workload")
    return dict(pairs=pairs, reasons=dict(reasons),
                source={k: doc[k] for k in ("run_id", "step", "precision", "cap") if k in doc})


def inputs(doc):
    from .native_klm import RECIPES, PROPOSALS, ROWS, WIDTH
    from .native_klm_curve import templates
    from .native_klm_fp16 import inputs as full_inputs
    from .projection_tick import PI_MB_S, PI_SETUP_US

    panel = panel_lengths(doc)
    packet = full_inputs()
    # Control widths use the same causal graph and the same live lengths.
    packet["cases"] = {k: packet["cases"][k] for k in ("S5", "S5_early4")}
    for kib, pin in ((512, False), (2048, False), (512, True)):
        shape = dict(S5_early4=PROPOSALS["S5_early4"])
        extra = templates(shape, staging_bytes=kib << 10, pinned=pin)
        key = "pin512" if pin else f"ring{kib}"
        packet["cases"][key] = extra["cases"]["S5_early4"]
    assert RECIPES["S5"].layers == 24
    head_bytes = ROWS * (WIDTH + 4)
    packet.update(panel=panel, head_bytes=head_bytes,
                  cold_head_ms=(head_bytes / PI_MB_S + (ROWS // 128) * PI_SETUP_US) / 1000)
    return packet


def host_case(case, setup, *, per_head=True, checkpoint=0, launch=74, join=38,
              grouped=False):
    """Charge CPU for every PI request and fence RSP readers at CPU join.

    The PI chain waits for each previous join. Embedding and lexical reads
    take CPU+PI together. Joins have first priority on CPU release, then
    short reads and launches. Thus the interval from wire end to a delayed
    join cannot be used by another PI request. The separate issue and join
    replace the old setup. No change to bytes, staging or MAC order.
    """
    wires, joins, reads, issues, jobs = [], [], [], [], []
    attention, varying = case["attention"], dict(case["varying"])
    for t in case["tasks"]:
        if t.name.endswith(".pi"):
            assert t.resources == ("pi",) and t.ticks > setup
            issue = Task(t.name+".issue", launch, ("cpu", "pi"), t.depends_on)
            wire = Task(t.name+".wire", t.ticks-setup, ("pi",), (issue.name,))
            joins.append(Task(t.name, join, ("cpu", "pi"), (wire.name,)))
            issues.append(issue)
            wires.append(wire)
        elif "pi" in t.resources:
            assert t.name.endswith((".rows", ".embedding_read"))
            reads.append(replace(t, resources=("cpu", "pi")))
        elif per_head and t.resources == ("cpu",) and t.name.endswith((".qk", ".av", ".softmax")):
            # One yield per scalar query or shared KV group. The final
            # node retains its name and all original readers.
            a = attention[t.name.rsplit(".", 1)[0]]
            grouped_dot = grouped and not t.name.endswith(".softmax")
            heads = a["kv_heads"] if grouped_dot else a["heads"]
            values = varying.pop(t.name)
            deps = t.depends_on
            for i in range(heads):
                name = t.name if i == heads-1 else f"{t.name}.part{i}"
                piece = [x*(i+1)//heads-x*i//heads + (checkpoint if i < heads-1 else 0)
                         for x in values]
                varying[name] = piece
                jobs.append(Task(name, piece[-1], t.resources, deps))
                deps = (name,)
        else:
            jobs.append(t)
    return dict(case, tasks=wires+joins+reads+issues+jobs, varying=varying)


def counts(panel):
    last = Counter()
    warm = Counter()
    body = Counter()
    for p, n in panel["pairs"]:
        last[p] += 1
        warm.update(range(p+1, p+n))
        body.update(range(1, p))
    return last, warm, body


def summary(panel, decode, middle, ms):
    last, warm, body = counts(panel)
    def total(ids, times):
        return sum(count*times[p] for p, count in ids.items()) * ms
    paid = total(warm, decode)
    first = total(last, decode)
    pre = total(body, middle)+first
    n = len(panel["pairs"])
    return dict(mean_decode_ms=paid/sum(warm.values()) if warm else None,
                max_decode_ms=max((decode[p]*ms for p in warm), default=None),
                mean_last_prompt_ms=first/n, mean_serial_prefill_ms=pre/n,
                mean_post_prefill_ms=paid/n, mean_serial_turn_ms=(paid+pre)/n,
                steps_over_1s=sum(count for p, count in warm.items() if decode[p]*ms > 1000),
                steps_over_1200=sum(count for p, count in warm.items() if decode[p]*ms > 1200))


def witness(packet, case, live):
    jobs = [replace(t, ticks=case["varying"][t.name][live-1])
            if t.name in case["varying"] else t for t in case["tasks"]]
    s = schedule_tasks(jobs, packet["resources"])
    spans = {span.name: span for span in s.spans}
    waits = []
    pi = sorted((t.start, t.end, t.name) for t in s.spans if "pi" in t.resources and t.end > t.start)
    for i, (start, end, name) in enumerate(pi):
        if name.endswith(".pi.wire"):
            base = name.removesuffix(".wire")
            assert pi[i-1][2] == base+".issue" and pi[i-1][1] == start
            assert pi[i+1][2] == base and end <= spans[base].start
            waits.append(spans[base].start-end)
    scale = 1000/packet["tick_hz"]
    return dict(matrix_reads=sum(t.name.endswith(".pi") for t in jobs),
                explicit_joins=len(waits), ready_before_join=sum(w > 0 for w in waits),
                wait_sum_ms=sum(waits)*scale, longest_wait_ms=max(waits, default=0)*scale,
                makespan_ms=s.makespan_ticks*scale,
                service_ms={k: t*scale for k, t in s.resource_busy_ticks.items()})


def replay(packet):
    tick_hz, panel = packet["tick_hz"], packet["panel"]
    ms = 1000 / tick_hz
    last, warm, body = counts(panel)
    peak = max(warm or last)
    views = dict()
    for name, src in packet["cases"].items():
        visits = list(src["attention"].values())
        delta = sum(2*a["kv_heads"]*a["span"]*(a["head_dim"]-2) for a in visits)
        slack = packet["strict"] - packet["second_surface"] - src["rdram_bytes"] - delta
        if slack < 0:
            raise ValueError("plan exceeds strict c128 two-display allowance")
        normal = scalar_case(packet, src)

        def host(case=normal, **kwargs):
            return host_case(case, packet["pi_setup"], **kwargs)

        policies = {"host": host()}
        if name in ("S5", "S5_early4"):
            policies.update(nominal=normal)
        if name == "S5_early4":
            policies.update(coarse=host(per_head=False),
                            locked=scalar_case(packet, src, block_host=True),
                            check38=host(checkpoint=38),
                            cold=host(scalar_case(packet, src, read_rate=38.70)),
                            grouped=host(scalar_case(packet, src, saved_decode=10)),
                            smooth=host(scalar_case(packet, src, softmax="smooth_worst")))
        views[name] = dict(strict_free=slack, rdram_double=packet["strict"]-slack,
                           cold_readout_ms=packet["cold_head_ms"] if name == "pin512" else 0,
                           policies={})
        for policy, case in policies.items():
            full, intermediate = {}, {}
            for live in range(1, packet["context"]+1):
                full[live], intermediate[live] = live_cost(case, packet["resources"], live)
            result = summary(panel, full, intermediate, ms)
            result.update(decode_ms={p: t*ms for p, t in full.items()},
                          serial_prefill_ms={p: (sum(intermediate[j] for j in range(1, p))+v)*ms
                                             for p, v in full.items()},
                          first_over_1s=next((p for p, t in full.items() if t*ms > 1000), None),
                          first_over_1200=next((p for p, t in full.items() if t*ms > 1200), None),
                          diagnostics={p: witness(packet, case, p) for p in {peak, 128}})
            views[name]["policies"][policy] = result
    early = views["S5_early4"]["policies"]
    visits = packet["cases"]["S5_early4"]["attention"].values()
    at_span = ledger(visits, 128)
    macs = at_span["qk_macs"] + at_span["av_macs"]
    limit = {}
    for name in ("nominal", "host", "grouped"):
        row = early[name]
        margin = 1200-row["decode_ms"][128]
        cycles = margin*2/ms
        limit[name] = dict(ms=margin, cpu_cycles=cycles, exposed_cycles_per_mac=cycles/macs,
                           exposed_cold_bytes_38_7=margin*38700,
                           exposed_us_per_launch=1000*margin/row["diagnostics"][128]["matrix_reads"],
                           lost_1s_short_steps=row["steps_over_1s"])
    return dict(evidence="SIM-UNVALIDATED", capacity=packet["context"], cases=views,
                panel=dict(**panel, prompts=len(panel["pairs"]), prompt_ids=sum(body.values())+sum(last.values()),
                           decisions=sum(warm.values())+sum(last.values()), post_prefill=sum(warm.values()),
                           live_histogram=dict(sorted(warm.items())), max_live=peak),
                limit_1200=limit, attention_at_last_short=ledger(visits, peak),
                host=dict(issue=74, join=38, replaced_setup=packet["pi_setup"], tick_hz=tick_hz,
                          attention_checkpoints=sum(3*(a["heads"]-1) for a in visits)),
                head_bytes=packet["head_bytes"],
                scope="S1 recorded lengths reused for all shapes. Fixed allocation, serial prefill separate. "
                      "Warm head before pin512. No measured native timings or new answer scores.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    data = json.load(sys.stdin)
    if not args.replay:
        data = inputs(data)
    print(json.dumps(data if args.prepare else replay(data)))
