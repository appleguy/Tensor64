"""Warm, single-stream chunked prefill on the fixed S5, S6 and FP32 GDN-2 graphs.

Weights arrive once per slab and chunk. Every row still performs the original
RSP call and all CPU arithmetic. A slab's final row is the staging fence.
Sums are in CP0 Count until the report. This is a service simulation.
"""
import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import json
from math import ceil
from multiprocessing import get_context
import sys

from .native_klm_hybrid import inputs as graph_inputs, priced, SITES
from .native_klm_margin import panel_lengths
from .native_klm_pipeline import visit_nodes, overlap_jobs, reserve_cpu, simultaneous
from .resource_dag import schedule_tasks

LABELS = ("s5", "fp32_low", "fp32_high")
BATCHES = (1, 2, 4, 8, 16, 32)
# One command per row, except for the explicit persistent-loop comparison.
CLOCKS = {"matched": (None, False, False), "dispatch": (112, True, False),
          "high": (284, True, False), "resident_loop": (112, False, False),
          "cold_vectors": (112, True, True),
          "pilot_shared": (None, False, False), "pilot_reload": (None, False, False)}
# CPU release count per recurrent step, extra cost of each internal
# checkpoint and a simultaneous-service sensitivity.
PIPE = {"rows": (1, 0, False), "heads": (8, 38, False),
        "stripes": (64, 38, False), "expensive": (64, 284, False),
        "contended": (64, 38, True), "poll_rows": (1, 0, False),
        "poll_stripes": (64, 38, False), "half_stripes": (64, 38, False),
        "cold_stripes": (64, 38, False), "cold_poll": (1, 0, False)}
# Denominator of CPU time held during each W4 slab, with fixed RSP service.
BLOCKED = {"poll_batch": 1, "poll_rows": 1, "poll_stripes": 1, "cold_poll": 1,
           "half_batch": 2, "half_stripes": 2}
CLOCKS.update({k:(284 if k=="expensive" else 112, True, k.startswith("cold_"))
               for k in PIPE | BLOCKED})
LIMIT = 96  # Stop multistream KV appends at the shortest ring's end.


def workspace(hybrid, ffn=1664):
    """One current residual and normalized input plus first V for each row."""
    live = (512 + 512)*4 + 128*2
    phases = {
        "embedding": 4104,
        "ffn": (ffn*2 + 512)*4,  # SwiGLU overwrites gate before down.
        "attention": (2*(512+128+128) + 2*512)*4,
        "lexical": 8*40 + (2*256 + 2*512)*4,
    }
    if hybrid:
        # q,k,v,f,b,w,g,read plus narrow f0,g0. Reuse a retired vector for O.
        phases["recurrent"] = (8*512 + 2*64)*4
    stride = ceil((live+max(phases.values())) / 2048)*2048
    return dict(live=live, phases=phases, stride=stride)


def inputs(doc, *, dense_pair=False):
    from .native_klm import RECIPES, graph, STRICT
    from .projection_tick import projection, W4_MMAC_S, W8_MMAC_S
    if dense_pair:
        # Keep identical question order and first predictions. Change only the
        # post-prompt lengths in the second set. No token text is serialized.
        base, other = doc["s5"], doc["s6"]
        if [(r["id"],r["prompt_tokens"]) for r in base["records"]] != [
                (r["id"],r["prompt_tokens"]) for r in other["records"]]:
            raise ValueError("mismatched prompts or order")
        p = graph_inputs(base, dense_pair=True)
        p["s6_lengths"] = panel_lengths(other)
    else:
        p = graph_inputs(doc)
    p.update(strict=STRICT, w4_mmac_s=W4_MMAC_S, w8_mmac_s=W8_MMAC_S)
    for name, src in p["cases"].items():
        hybrid = name == "gdn2"
        shape = replace(RECIPES["S6" if name=="s6" else "S5"], delta_sites=SITES if hybrid else ())
        g = graph("S1", 128, dense=shape)
        src["visits"] = visit_nodes(g)
        rows, blocks = {}, {}
        for node, info in g.nodes(data=True):
            if info["op"] == "Gemm":
                weight, matrix, _ = projection(g, node)
                if weight != "vocab":
                    rows[node+".projected"] = matrix.rows
                    if matrix.columns == 512:
                        for idx, (_, macs) in enumerate(matrix.slabs()):
                            blocks[f"{node}.{idx}.rsp"] = macs//(32*512)
        assert sum(rows.values()) == (shape.layers*(2*shape.ffn+512+1280)+1024
                                      + len(shape.delta_sites)*(4224-1280))
        src["projected_rows"] = rows
        src["pilot"] = blocks
        b = src["budget"]
        base = b["storage"]["fp32"] if hybrid else b
        spare = base["strict_free"]
        row = workspace(hybrid,shape.ffn)
        assert base["rdram_bytes"] + spare == STRICT
        src["allocation"] = dict(row, base=base["rdram_bytes"], spare=spare,
                                 max_rows=spare//row["stride"],
                                 free={k:spare-k*row["stride"] for k in BATCHES})
    return p


def split(length, capacity):
    """Once any 96-row cache can wrap, consume each new row before overwriting."""
    if not 1 <= length <= 128 or capacity not in BATCHES:
        raise ValueError("invalid prompt or row allocation")
    pos = 1
    while pos <= length:
        width = min(capacity, length-pos+1, LIMIT-pos+1) if pos <= LIMIT else 1
        yield pos, width, pos+width-1 == length
        pos += width


def sequence(tasks, first, width, varying):
    """Repeat a dependent chain in row order. The final names expose the join."""
    prev = None
    for pos in range(first, first+width):
        for index, task in enumerate(tasks):
            deps = task.depends_on if prev is None else (prev,)
            if index:
                assert tuple(task.depends_on) == (tasks[index-1].name,)
            name = task.name if pos == first+width-1 else f"{task.name}@{pos}"
            ticks = varying[task.name][pos-1] if task.name in varying else task.ticks
            yield replace(task, name=name, ticks=ticks, depends_on=deps)
            prev = name


def lower(case, first, width, final, *, repeat=False, spill=None):
    """Row-major attention, matrix slabs outermost, one final readout at most."""
    if width > 1 and first+width-1 > LIMIT:
        raise ValueError("a future KV append could overwrite an unread key")
    tasks = case["tasks"]
    varying = case["varying"]
    lookup = {t.name:t for t in tasks}
    attention = {name:[] for name in case["attention"]}
    for t in tasks:
        node = t.name.split(".", 1)[0]
        if node in attention and t.name in varying:
            attention[node].append(t)
    for parts in attention.values():
        assert len(parts) == 24 and parts[-1].name.endswith(".av")
    readout = tuple(case["readout"])
    for t in tasks:
        name = t.name
        if name == "sample" or name.startswith(readout):
            if final:
                yield t
            continue
        if name.endswith((".pi.issue", ".pi.wire", ".pi")):
            yield t  # Exactly one matrix source transfer per slab.
            continue
        if repeat and name.endswith(".rsp"):
            # Generated with its dispatch below, up to and including the last reader.
            continue
        if name.endswith(".rsp.dispatch"):
            if repeat:
                yield from sequence([t, lookup[name.removesuffix(".dispatch")]], first, width, varying)
            else:
                yield t
            continue
        node = name.split(".", 1)[0]
        if node in attention and name in varying:
            if t == attention[node][0]:
                yield from sequence(attention[node], first, width, varying)
            continue
        if name.endswith(".mixer"):
            # Short convolution, erase, update and read before the next input.
            yield from sequence([t], first, width, varying)
            continue
        ticks = (sum(varying[name][first-1:first-1+width])
                 if name in varying else t.ticks * width)
        if spill and name in spill:
            ticks += spill[name] * (width-1)
        yield replace(t, ticks=ticks)


def traffic(budget, first, width, final):
    """Use all lookups, including repeats, and mask missing previous inputs."""
    banks = sum((0, 1, 4)[n-1] if n <= 3 else 8 for n in range(first, first+width))
    sizes = budget["matrix_bytes"]
    reads = budget["matrix_requests"]
    body = sum(sizes.values()) - sizes["tied"]
    body_reads = sum(reads.values()) - reads["tied"]
    assert budget["lookup_bytes"] == 4104 + 8*40
    return dict(w4_pi=body, w8_pi=sizes["tied"] if final else 0,
                embedding_pi=4104*width, lexical_pi=40*banks,
                matrix_reads=body_reads+final*reads["tied"],
                lookup_reads=2*width+banks, body_calls=body_reads*width,
                head_calls=final*reads["tied"], lexical_banks=banks,
                w4_reader_bytes=body*width)


# R column, docs/research_notes/2026-10-29_q6_overlap_pilot_physical_result_v1.md.
# This is a timing transfer sensitivity, never a numerical replacement.
PILOT = {"pilot_shared": (12394,21069,38310,72796),
         "pilot_reload": (12385,22686,43014,83704)}


def pilot_terms(clock, width):
    counts = [0]*4
    left = width
    for index in reversed(range(4)):
        counts[index], left = divmod(left, 1 << index)
    groups = sum(counts)
    cycles = sum(n*t for n,t in zip(counts, PILOT[clock]))
    shared = clock == "pilot_shared"
    return dict(pilot_count=cycles, pilot_groups=groups,
                pilot_sp_bytes=8256*groups+1184*width if shared else 64*groups+9376*width,
                pilot_sp_requests=19*groups if shared else 3*groups+16*width)


def profile(src, case, clock, first, width, final, packet, label=None):
    launch, repeat, cold = CLOCKS[clock]
    spill = {key:ceil(rows*4*(1/38.7+1/22.04)*packet["tick_hz"]/1e6)
             for key,rows in src["projected_rows"].items()} if cold else {}
    jobs = list(lower(case, first, width, final, repeat=repeat, spill=spill))
    if repeat:
        # Preserve with_rsp's just-dispatched kernel priority.
        jobs.sort(key=lambda t: t.resources != ("rsp",))
    if clock in PIPE:
        jobs = overlap_jobs(jobs, case, src, first, width, label, packet, *PIPE[clock], spill=spill)
    if clock in BLOCKED:
        jobs = list(reserve_cpu(jobs, case["readout"], BLOCKED[clock]))
    pilot = {}
    if clock in PILOT:
        blocks = src["pilot"]
        terms = pilot_terms(clock, width)
        pilot = {k:v*sum(blocks.values()) for k,v in terms.items()}
        # Price the synchronous bracket on its own clock. SP traffic and the
        # wait are included. Full CPU reservation across each slab is conservative.
        jobs = [replace(t, ticks=blocks[t.name]*terms["pilot_count"], resources=("cpu","rsp"))
                if t.name in blocks else t for t in jobs]
    result = schedule_tasks(jobs, packet["resources"])
    stats = traffic(src["budget"], first, width, final)
    matrix = sum(t.name.endswith(".pi.wire") for t in jobs)
    assert matrix == stats["matrix_reads"]
    dispatch = [t for t in jobs if t.name.endswith(".dispatch") or ".dispatch@" in t.name]
    calls = stats["body_calls"] + stats["head_calls"]
    assert len(dispatch) == (0 if not launch else calls if repeat else matrix)
    spans = {s.name:s for s in result.spans}
    assert ("sample" in spans) == final
    # The final projection consumes all body inputs. Its norm and vocabulary
    # can overlap the tail, so price first output by a paired drain below.
    for node in case["attention"]:
        assert node+".av" in spans
    paid = Counter(stats)
    paid.update(pilot)
    if clock in PIPE or clock in BLOCKED or clock in ("dispatch","high"):
        paid.update(simultaneous(result.spans,src["visits"]))
    paid.update(ticks=result.makespan_ticks, dispatches=len(dispatch),
                dispatch=sum(t.ticks for t in dispatch),
                mixer=sum(t.ticks for t in jobs if ".mixer" in t.name),
                spill=sum(spill.values())*(width-1),
                body_rsp=sum(t.ticks for t in jobs if "rsp" in t.resources and ".dispatch" not in t.name
                             and not t.name.startswith(tuple(case["readout"]))),
                wire=sum(t.ticks for t in jobs if t.name.endswith(".pi.wire")),
                pi_issue_join=sum(t.ticks for t in jobs if t.name.endswith((".pi.issue", ".pi"))),
                **result.resource_busy_ticks)
    paid["pi"] = result.resource_busy_ticks.get("pi",0)
    # Resource usage here excludes any interval spent waiting to observe completion.
    paid["reservation"] = sum(spans[t.name].end-spans[t.name+".issue"].start
                              for t in jobs if t.name.endswith(".pi"))
    paid["pi_bytes"] = sum(paid[k] for k in ("w4_pi","w8_pi","embedding_pi","lexical_pi"))
    return dict(paid)


@lru_cache(None)
def prepared(label, launch):
    return priced(_packet, label, launch=launch)


def worker(job):
    label, clock, first, width, final = job
    src = _packet["cases"][label if label in _packet["cases"] else "gdn2"]
    case = prepared(label, CLOCKS[clock][0])
    return job, profile(src, case, clock, first, width, final, _packet, label)


def required(panel):
    chunks = set()
    for p,n in panel["pairs"]:
        for size in BATCHES:
            for first, width, final in split(p,size):
                chunks.add((first,width,final))
                if final:
                    chunks.add((first,width,False))
        chunks.update((k,1,True) for k in range(p+1,p+n))
    return chunks


def request(rows, p, n, size, hz):
    cost = Counter()
    chunks = list(split(p, size))
    for first, width, final in chunks:
        cost.update(rows[first,width,final])
    later = sum(rows[k,1,True]["ticks"] for k in range(p+1,p+n))
    f,w,_ = chunks[-1]
    added = rows[f,w,True]["ticks"]-rows[f,w,False]["ticks"]
    assert cost["w8_pi"] == 4224*516 and cost["head_calls"] == 33
    assert cost["lexical_banks"] == sum((0,1,4)[j] if j<3 else 8 for j in range(p))
    ms = 1000/hz
    return dict(prompt=p, decisions=n, chunks=len(chunks), first_ms=cost["ticks"]*ms,
                pre_readout_ms=(cost["ticks"]-added)*ms, added_readout_ms=added*ms,
                later_ms=later*ms, turn_ms=(cost["ticks"]+later)*ms,
                pi_ms=cost["pi"]*ms, cpu_ms=cost["cpu"]*ms, rsp_ms=cost["rsp"]*ms,
                body_rsp_ms=cost["body_rsp"]*ms, mixer_ms=cost["mixer"]*ms,
                matrix_wire_ms=cost["wire"]*ms, reservation_ms=cost["reservation"]*ms,
                matrix_host_ms=cost["pi_issue_join"]*ms, dispatch_ms=cost["dispatch"]*ms,
                spill_ms=cost["spill"]*ms, idle_rsp_ms=(cost["ticks"]-cost["rsp"])*ms,
                **{k+"_ms":v*ms for k,v in cost.items() if k.endswith("_overlap")},
                **{k:v for k,v in cost.items() if k not in {
                    "ticks","wire","reservation","pi_issue_join","cpu","pi","rsp",
                    "body_rsp","dispatch","mixer","spill","mixer_overlap","cpu_visit_overlap"}})


def aggregate(panel, rows, hz):
    study = {}
    for size in BATCHES:
        records = [request(rows, p, n, size, hz) for p,n in panel["pairs"]]
        base = study[1]["turns"] if size != 1 else records
        for item, ref in zip(records, base):
            item["saved_ms"] = ref["first_ms"] - item["first_ms"]
            assert item["later_ms"] == ref["later_ms"]
            assert item["body_calls"] == ref["body_calls"]
            assert item["w4_reader_bytes"] == ref["w4_reader_bytes"]
            assert item["mixer_ms"] >= ref["mixer_ms"]
        mean = {k:sum(t[k] for t in records)/len(records) for k in records[0]}
        study[size] = dict(mean=mean, turns=records,
                           wins=sum(t["saved_ms"]>0 for t in records),
                           first_range_ms=[min(t["first_ms"] for t in records),
                                           max(t["first_ms"] for t in records)])
    return study


def run(packet, workers, clocks):
    global _packet
    _packet = packet
    prepared.cache_clear()
    panel = packet["panel"]
    needed = required(panel)
    if "s6_lengths" in packet:
        needed |= required(packet["s6_lengths"])
    parts = sorted(needed, key=lambda t:-t[1])
    labels = ("s5","s6") if "s6_lengths" in packet else LABELS
    prices = {k:{r:{} for r in clocks} for k in labels}
    jobs = [(k,r,*part) for k in labels for r in clocks for part in parts]
    def gather(work):
        for (k,r,f,w,last), value in work:
            prices[k][r][f,w,last] = value
    if workers > 1:
        with get_context("fork").Pool(workers) as pool:
            gather(pool.imap_unordered(worker, jobs, chunksize=3))
    else:
        gather(map(worker, jobs))
    by_model = {}
    for k, clocks_for_model in prices.items():
        data = packet["cases"][k if k in packet["cases"] else "gdn2"]
        if data["allocation"]["max_rows"] < max(BATCHES):
            raise ValueError("insufficient live storage")
        report = {r:aggregate(panel, chunks, packet["tick_hz"])
                  for r,chunks in clocks_for_model.items()}
        by_model[k] = dict(prices=report, allocation=data["allocation"],
                           pilot_blocks=sum(data["pilot"].values()),
                           projected_elements=sum(data["projected_rows"].values()))
        if "s6_lengths" in packet:
            by_model[k]["on_s6_lengths"] = {
                r:aggregate(packet["s6_lengths"],chunks,packet["tick_hz"])
                for r,chunks in clocks_for_model.items()}
            by_model[k]["budget"] = data["budget"]
    return dict(evidence="SIM-UNVALIDATED", panel=panel, models=by_model,
                clocks={r:CLOCKS[r] for r in clocks}, schedules=len(jobs),
                s6_lengths=packet.get("s6_lengths"),
                pipelined={r:PIPE[r] for r in clocks if r in PIPE},
                host_hold_fraction={r:1/BLOCKED[r] for r in clocks if r in BLOCKED},
                tick_hz=packet["tick_hz"], pi_mb_s=packet["pi_mb_s"],
                w4_mmac_s=packet["w4_mmac_s"], w8_mmac_s=packet["w8_mmac_s"],
                strict=packet["strict"], capacity=packet["context"], staging=packet["staging_bytes"],
                clock_fields=["dispatch_Count","dispatch_each_row","extra_vector_roundtrip"],
                units="Duration suffix ms, traffic in bytes, mean per request. "
                      "Service rows cover the prompt through first prediction. "
                      "Later_ms is the rest of the reply at the same clock.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--replay", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--dense-pair", action="store_true",
                     help="prepare paired S5 and S6 panels keyed by s5 and s6")
    cli.add_argument("--clocks", nargs="+", choices=tuple(CLOCKS),
                     default=tuple(k for k in CLOCKS if k not in PIPE and k not in BLOCKED))
    args = cli.parse_args()
    payload = json.load(sys.stdin)
    if not args.replay:
        payload = inputs(payload, dense_pair=args.dense_pair)
    print(json.dumps(payload if args.prepare else run(payload, args.workers, args.clocks),
                     separators=(",",":")))
