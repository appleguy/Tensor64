"""Price the live V6 attention reader on the original linked c128 route clocks.

Every arm replaces QK, softmax and AV inside the existing Tick graph. The
router still observes the original early list, including its visibility lag.
Unchanged expert and head times come from the matched linked row. No cache or
prefix-placement win is added. This is a sensitivity, not device timing.
"""
from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
import json
from math import ceil
from pathlib import Path
from runpy import run_path
from statistics import fmean
import sys

from .native_klm_fp16 import dot_ticks, visit
from .resource_dag import Task, schedule_tasks
from .v6_attention_price import interpolate

SHAPE = dict(span=128, heads=12, kv_heads=4, head_dim=64)
MODES = ("linked", "live_proxy", "fp16", "reuse5", "head32", "scalar", "grouped")
FORMATS = ("q8-matched", "v8-matched-padded", "v8-matched")
DONORS = ("resident1", "resident6")


def live_length(prompt, step):
    # The first predicted ID is produced at prefill. Decode step one reads it.
    n = prompt + step
    if prompt < 1 or step < 1 or n >= 128:
        raise ValueError("decode must leave space for its prediction")
    return n


def clocks(p, mode, n):
    """Replace only the specified attention owner and its duration."""
    if mode not in MODES or not 1 <= n <= 128:
        raise ValueError("invalid reader or live history")
    if mode == "linked":
        return {}
    ticks = lambda us: ceil(us * p["hz"] / 1e6)
    # The early timing prior was one aggregate softmax proxy per layer.
    # Hardware measures the entire reader *after* RoPE and FP16 insertion.
    # Its 12 softmax calls supersede the proxy. Never add them to that proxy.
    soft = ticks(24+2*n)
    if mode in ("scalar", "grouped"):
        q, soft, v = interpolate(p["attention"],mode,n)
        owners = ("cpu",)
    elif mode == "live_proxy":
        q, v = ticks(768*n/14.804), ticks(768*n/18.102)
        owners = ("rsp", "cpu")
    else:
        q, v = dot_ticks(p, SHAPE, n, saved_decode=5 if mode == "reuse5" else 0)
        if mode == "head32":
            # Separate sensitivity at observed resident single-head throughput.
            # This does not time V6 AV, PI activity or a production cache.
            q = ceil(p["head32"] * 12 * n / 32)
        owners = ("cpu",)
    return {"qk": (q, owners), "softmax": (soft, ("cpu",)), "av": (v, owners)}


def timing(jobs, caps, changes):
    jobs = [replace(t, ticks=changes[t.name][0], resources=changes[t.name][1])
            if t.name in changes else t for t in jobs]
    r = schedule_tasks(jobs, caps)
    spans = {t.name: t for t in r.spans}
    lengths = [spans[k].end-spans[k].start for k in ("qk", "softmax", "av")]
    return [r.makespan_ticks, *lengths, r.resource_busy_ticks["cpu"],
            r.resource_busy_ticks["rsp"], r.resource_busy_ticks["pi"]]


def inputs(root, score, attention):
    from . import v6_discovery, v6_linked_token as linked, v6_window as window
    from .v6_schedule import Service
    from .v6_trace import HALF_QK_CYCLES, HALF_AV_CYCLES, read_trace
    from .tinybrain_v6 import CAP, TICK_HZ

    if score["evidence"] != "MEASURED-PHYS" or score["build"]["build"] != "sol5sub27":
        raise ValueError("need physical SOL5 matched QK summary")
    from .v6_attention_price import ROM
    if attention.get("evidence") != "MEASURED-PHYS" or attention.get("rom_zhash") != ROM:
        raise ValueError("need physical post-append V6 CPU clocks")
    cpu = [score["cases"][key]["all"]["serial"]["cpu"]["mean"]
           for key in ("r32_k32", "r224_k32")]
    folder = root/"console-cycle-20261227"/"search"
    weights = root.parent/"v6-weight-c128-20261227"
    with (weights/"routes"/"routes.tsv").open() as r:
        arms, _ = read_trace(r)
    src = v6_discovery.inputs(root)
    mixed = linked.layout(json.loads((weights/"layout"/"layout.json").read_bytes()))
    replay = run_path(str(folder/"console128"/"cpu"/"cpu_pi_checkpoint.py"))["replay"]
    p = dict(hz=TICK_HZ, caps=CAP, qk=HALF_QK_CYCLES, av=HALF_AV_CYCLES,
             head32=fmean(cpu), clocks={}, formats={}, positions=None, attention=attention)
    for s in src["services"]:
        service = Service(**s)
        d = service.name
        p["clocks"][d] = dict(service=s, endpoints=src["media"]["r"][d]["8"])
    for name in FORMATS:
        model = name.startswith("v8")
        compact = name == "v8-matched"
        saved = json.loads((folder/"c128"/"linked"/(name+".json")).read_bytes())
        ids, slates = [], []
        for fold, seq in enumerate(arms[4 if model else 8, "matched"].values()):
            for step, token in enumerate(seq[1:], 1):
                i = len(ids)
                row = saved["route_details"][i]
                if (saved["positions"][i] != [fold, step] or token.input_id != row["token"]
                    or token.next_id != row["output"] or len(row["layers"]) != 12):
                    raise ValueError("row identity mismatch")
                ids.append([fold, step, live_length(seq[0].n_input, step), token.input_id])
                pages = []
                for j, layer in enumerate(row["layers"]):
                    if layer["layer"] != j or tuple(layer["keys"]) != token.layers[j]:
                        raise ValueError("wrong routed group")
                    pages.append([pg for _, pg in layer["slate"]])
                slates.append(pages)
        if len(ids) != 508 or len(ids) != len(saved["positions"]) or p["positions"] not in (None, ids):
            raise ValueError("wrong native c128 panel")
        p["positions"] = ids
        p["formats"][name] = {}
        for d in DONORS:
            svc = p["clocks"][d]
            service = Service(**svc["service"])
            pi = src["transport"][d]
            last = svc["endpoints"]
            programs, controls = [], []
            for i in range(12):
                tr = linked.attention_transport(pi, i, mixed[i] if model else None)
                graph, _, _ = window.attention_program(i, tr, host_qk=True)
                programs.append([[t.name, t.ticks, t.resources, t.depends_on] for t in graph])
                controls.append(replay(linked.body_source(i, tr, last, service.visibility),
                                       host=True, early=False))
            prices = saved["results"][d+"/nominal"]
            wall = [prices["wo0_av_exit_head0_p"+str(k)]["positions_ms"] for k in (0, 1)]
            @lru_cache(None)
            def base(i, pages):
                deadlines = linked.compact_early(last, pages, mixed[i]) if compact else last
                cost = linked.body_window(service, controls[i], dict(post=service.post[0]),
                                          deadlines, "nominal")
                return [deadlines[-1]+service.visibility, cost]
            observations = [[base(i, tuple(pg)) for i, pg in enumerate(sl)] for sl in slates]
            p["formats"][name][d] = dict(programs=programs, observations=observations, wall=wall,
                                          ends=[x["end"] for x in controls])
    if tuple(window.STRESS["nominal"]) != (0, 0, 0):
        raise ValueError("requires nominal early visibility without pressure")
    p["idle"] = window.IDLE_COUNT
    return p


def observed(end, ready, poll, idle, post):
    """Ordinary PI-idle gate at router exit, checked against linked.body_window."""
    retries = ceil(max(0, ready-end-poll//2)/(poll+idle))
    return end+post+poll+retries*(poll+idle), retries*(poll+idle)


def replay(p, name, donor):
    s = p["clocks"][donor]["service"]
    a = p["formats"][name][donor]
    ms = 1000/p["hz"]
    dags = [tuple(Task(k,t,tuple(r),tuple(d)) for k,t,r,d in g) for g in a["programs"]]
    @lru_cache(None)
    def calendar(i, mode, n):
        row = timing(dags[i], p["caps"], clocks(p, mode, n))
        if mode == "linked" and row[0] != a["ends"][i]:
            raise ValueError(f"body mismatch {i}: {row[0]} vs {a['ends'][i]}")
        return row
    output = {}
    for mode in MODES:
        rows = []
        for index, ((_, _, n, _), obs) in enumerate(zip(p["positions"], a["observations"], strict=True)):
            totals = [0]*7
            delta = held = 0
            for i, (arrival, ref) in enumerate(obs):
                row = calendar(i, mode, 128 if mode=="linked" else n)
                now, wait = observed(row[0], arrival, s["poll"], p["idle"], s["post"][0])
                delta += now-ref
                held += wait
                if mode == "linked" and now != ref:
                    raise ValueError("router gate mismatch")
                for k, v in enumerate(row):
                    totals[k] += v
            rows.append([a["wall"][0][index]+delta*ms, a["wall"][1][index]+delta*ms,
                         delta*ms, held*ms, *(v*ms for v in totals)])
        output[mode] = dict(mean=dict(zip(FIELDS, map(fmean, zip(*rows)), strict=True)), rows=rows)
    return output


FIELDS = ("p0_ms","p1_ms","delta_ms","drain_ms","body_before_gate_ms","qk_ms","softmax_ms",
          "av_ms","body_cpu_ms","body_rsp_ms","body_pi_ms")


def run(p):
    report = {name: {d: replay(p,name,d) for d in DONORS} for name in FORMATS}
    depth = [row[2] for row in p["positions"]]
    metrics = dict(positions=len(depth), mean_live=fmean(depth), min_live=min(depth),
                   max_live=max(depth), physical_single_head_32_count=p["head32"])
    for name, clocks_by_donor in report.items():
        for donor, table in clocks_by_donor.items():
            metrics[f"{name}_{donor}_saved_ms"] = (table["scalar"]["mean"]["p0_ms"]
                                                     - table["grouped"]["mean"]["p0_ms"])
            for mode, arm in table.items():
                for k, x in arm["mean"].items():
                    metrics["_".join((name, donor, mode, k))] = x
    return dict(evidence="SIM-UNVALIDATED", source="paired native V6 histories at fixed c128",
                fields=FIELDS, position_fields=["fold","step","live","input_id"],
                positions=p["positions"], history_at_128=visit(SHAPE,128), results=report,
                units="Elapsed ms per decode position. Resource busy columns can overlap.",
                metrics=metrics)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", type=Path, help="Image C directory. Read physical QK score on stdin.")
    cli.add_argument("--attention", type=Path, help="v6_attention_price physical score.")
    args = cli.parse_args()
    data = json.load(sys.stdin)
    if args.prepare and not args.attention:
        cli.error("--prepare requires the physical --attention score")
    result = inputs(args.prepare, data, json.loads(args.attention.read_bytes())) if args.prepare else run(data)
    print(json.dumps(result, allow_nan=False, separators=(",",":")))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
