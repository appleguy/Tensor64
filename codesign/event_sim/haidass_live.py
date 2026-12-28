"""Price Haidass single-position decode on Broad64 with fixed c128 allocations.

Use the strict Haidass graph and one physical placement per arm. In the
matched arms the 128 KiB SD jobs, their order and resident bytes are fixed.
Only the publication groups, staging addresses and release rules change.
"""
import argparse
import base64
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from math import ceil
from pathlib import Path
import subprocess
import zlib

from . import haidass_buffers as h
from .buffer_replay import cart_buffers, peak_live
from .cart_regions import KIB, PAGE, RESUME, SAVE, USB
from .cart_schedule import EarlySD, RESOURCES, StagedRead, early_issue
from .pi_cuts import pi_cuts
from .projection_tick import PI_MB_S, PI_SETUP_US, TICK_HZ
from .resource_dag import schedule_tasks
from .smol_buffers import MS, ring_peak


CONTEXT = 128
RINGS = (256, 512)
REFERENCE_RING = {"held": 256, "split": 512}
ENVELOPE = max(h.SLOTS) * max(h.BANKS) * KIB
POLICIES = ("full", "early", "host_full", "host")
LANES = ("cpu", "rsp", "pi", "sd")


def visits(turns):
    """Step 1 is predicted by prefill. The last generated ID is never fed back."""
    steps = []
    seen = set()
    for row in turns:
        prompt, generated = row["prompt"], row["generated"]
        if (row["id"] in seen or min(prompt, generated) < 1 or
                prompt + generated > CONTEXT):
            raise ValueError(f"bad c128 lengths for {row['id']}")
        seen.add(row["id"])
        for step in range(2, generated + 1):
            steps.append((prompt + step - 1, row["id"], step))
    if not steps:
        raise ValueError("no post-prefill visits")
    steps.sort()
    live, key, step = steps[len(steps) // 2]
    selected = next(row for row in turns if row["id"] == key)
    return Counter(s[0] for s in steps), dict(selected, step=step, live=live)


def prepare(dense, lengths, prior):
    data = h.prepare(dense)
    saved = json.loads(prior.read_text())
    if saved["revision"] != data["old"]["revision"] or saved["memory"] != data["memory"]:
        raise ValueError("different Haidass graph or memory")
    turns = json.loads(lengths.read_text())["haidass"]
    if len(turns) != 64:
        raise ValueError("expected Broad64")
    counts, selected = visits(turns)
    templates = {t["layout"]["ring_bytes"] // KIB: t for t in data["templates"]
                 if t["capacity"] == h.STRICT and t["layout"]["streamed_head"]
                 and t["layout"]["ring_bytes"] // KIB in RINGS}
    controls = {}
    for pool in h.LIMITS:
        for row in saved["studies"]["strict_" + pool]["rows"]:
            ring = row["layout"]["ring_bytes"] // KIB
            if (row["origin_slots"] == row["slots"] and ring in RINGS and
                    row["layout"]["streamed_head"]):
                key = arm_name(pool, ring, "native", row["slots"], row["bank"] // KIB)
                controls[key] = {k: v["ticks"] for k, v in row["priced"].items()}
    return dict(revision=saved["revision"], memory=data["memory"], turns=turns,
                selected=selected, counts=sorted(counts.items()), controls=controls,
                templates={str(k): v for k, v in templates.items()})


def arm_name(pool, ring, mode, slots, bank):
    return f"{pool}-{ring}-{mode}-{slots}x{bank}"


def regroup(transfers, batches, slots, bank):
    """Pack unchanged jobs consecutively, keeping each job's sector padding."""
    if slots not in h.SLOTS or bank not in h.BANKS:
        raise ValueError("unsupported geometry")
    count = bank * KIB // PAGE
    out = {name: dict(v) for name, v in transfers.items()}
    merged = []
    for start in range(0, len(batches), count):
        group = batches[start:start + count]
        readers, ends = [], []
        size = 0
        index = len(merged)
        tag = f"refill.{index}"
        for job in group:
            if job.size > PAGE or job.address_after != group[0].address_after:
                raise ValueError("not a common ordered SD stream")
            for reader, end in job.readers:
                t = out[reader]
                if t["sd_bank_offset"] + t["size"] != end or end > job.size:
                    raise ValueError("invalid PI reader extent")
                t.update(refill=tag, sd_bank=index % slots,
                         sd_bank_offset=size + t["sd_bank_offset"])
                readers.append((reader, size + end))
            size += job.size
            ends.append(size)
        merged.append(StagedRead(tag, size, tuple(readers), group[0].address_after, tuple(ends)))
    return out, merged


def placement(template, limit, pad, mode, slots, bank):
    if mode == "native":
        m = h.build(template, limit, slots, bank, pad, 0)
        layout, transfers, batches = h.geometry(m, slots)
        fit, repacked = h.whole_slabs(layout, transfers, limit, slots)
        return layout, transfers, batches, fit, repacked
    if mode != "matched":
        raise ValueError(mode)
    # Reserve the largest possible footprint before choosing any cold groups.
    # Use three logical 128 KiB jobs for placement, then keep the excess
    # reservation out of both resident pools for every smaller schedule.
    reserve = ENVELOPE - 3 * PAGE
    m = h.build(template, limit - reserve, 3, 128, pad, 0)
    layout, transfers, batches = h.geometry(m, 3)
    layout.update(cart_bytes=layout["cart_bytes"] + reserve, sd_bank_bytes=512 * KIB)
    large, _ = regroup(transfers, batches, 3, 512)
    fit, repacked = h.whole_slabs(layout, large, limit, 3)
    transfers, batches = regroup(transfers, batches, slots, bank)
    size = bank * KIB
    start = fit["stage_bases"][0]
    fit.update(bank_bytes=size, stage_bases=[start + i * size for i in range(slots)],
               unused_staging=[start + slots * size, start + ENVELOPE])
    layout.update(sd_bank_bytes=size, sd_refills=len(batches))
    for name, tr in transfers.items():
        if "refill" in tr:
            addr = fit["stage_bases"][tr["sd_bank"]] + tr["sd_bank_offset"]
            if tr["sd_bank_offset"] + tr["size"] > size or addr + tr["size"] > USB:
                raise ValueError("staged slab outside matched reservation")
            fit["offsets"][name] = addr
    fit["pi_page_crossings"] = sum((a + transfers[k]["size"] - 1) // PAGE - a // PAGE
                                  for k, a in fit["offsets"].items())
    return layout, transfers, batches, fit, repacked


def ticks(us):
    return ceil(us * TICK_HZ / 1e6)


def spill_cost(start, size):
    """Same 64 KiB cap and extra page-crossing prices as haidass_buffers."""
    requests = ceil(size / 65536)
    pieces = sum(1 for _ in pi_cuts(start, size, PAGE, cap=65536))
    return ticks(requests * PI_SETUP_US + size / PI_MB_S) + (pieces - requests) * ticks(PI_SETUP_US)


def costs(layout, fixed, live):
    """Change only old-prefix visits, append address and attention arithmetic."""
    stride = layout["spill_scratch_bytes"]
    position = stride // CONTEXT
    if not 1 <= live <= CONTEXT or stride != 135168 or position != 1056:
        raise ValueError("unexpected c128 KV extent")
    read = (live - 1) * position
    origins = [fixed + i * stride for i in range(layout["spill_layers"])]
    return dict(qk=[ticks(512 * live / 14.804)] * 31,
                av=[ticks(512 * live / 18.102)] * 31,
                softmax=[ticks(24 + live * 8 / 4)] * 31,
                spill_read=[spill_cost(a, read) for a in origins],
                spill_write=[spill_cost(a + read, position) for a in origins])


def changes(program, layout, fixed):
    full = costs(layout, fixed, CONTEXT)
    indices = {k: [] for k in full}
    for i, task in enumerate(program):
        tail = task.name.rsplit(".", 1)[-1]
        if tail in indices:
            indices[tail].append(i)
    for kind, ids in indices.items():
        if [program[i].ticks for i in ids] != full[kind]:
            raise ValueError(f"c128 service mismatch for {kind}")
    return indices


def live_program(program, indices, prices):
    adjusted = program.copy()
    for key, ids in indices.items():
        for idx, duration in zip(ids, prices[key], strict=True):
            adjusted[idx] = replace(program[idx], ticks=duration)
    return adjusted


def markers(base, batches, ready):
    by_name = {task.name: task for task in base}
    readers = [(by_name[k], v) for k, v in ready.items()]
    groups = [(b.name + ".sd." + str(b.job_ends[0] if b.job_ends else min(PAGE, b.size)),
               b.name + ".sd." + str(b.size)) for b in batches]
    return readers, groups


def account(plan, leases, demand, layout, transfers, fit):
    """Charge SD engine gaps once. PI waits are a separate dependency view."""
    spans = {s.name: s for s in plan.spans}
    live = cart_buffers(spans, leases, addresses=fit["stage_bases"])
    ring = ring_peak(spans, transfers, layout["ring_bytes"])
    peak = peak_live(live)["cart"][0]
    readers, groups = demand
    waits = hits = late = 0
    for task, check in readers:
        otherwise = max([task.ready_tick, *(spans[p].end for p in task.depends_on)])
        delta = spans[check].end - otherwise
        waits += max(delta, 0)
        hits += delta <= 0
        late += max(-delta, 0)
    slots = len(fit["stage_bases"])
    gaps = blocked = 0
    for i in range(1, len(groups)):
        previous = spans[groups[i-1][1]].end
        gap = spans[groups[i][0]].start - previous
        reuse = max(0, live[i-slots].lease.end - previous) if i >= slots else 0
        if not 0 <= reuse <= gap:
            raise ValueError("invalid SD slot stall")
        gaps += gap
        blocked += reuse
    service = spans[groups[-1][1]].end - spans[groups[0][0]].start - gaps
    if service <= 0 or peak > slots:
        raise ValueError("invalid service or live slots")
    return dict(wall=plan.makespan_ticks, pi_wait=waits, ready=hits, ready_lead=late,
                staged_sd=service, slot_stall=blocked, other_gap=gaps - blocked,
                **{lane: plan.resource_busy_ticks.get(lane, 0) for lane in LANES}), ring, peak


def timeline(arm, selected, plan, transfers):
    spans, events = [], []
    for s in sorted(plan.spans, key=lambda r: (r.start, r.end)):
        if s.end <= s.start or not s.resources:
            continue
        label = s.name
        root, _, suffix = s.name.rpartition(".")
        entry = transfers.get(root + ".pi")
        if entry and suffix in ("pi", "rsp", "finish"):
            source = "SD" if "refill" in entry else "cart"
            label = f"{entry['weight']} {source} {suffix}"
        spans.append([s.start, s.end, list(s.resources), label])
        for lane in s.resources:
            events.extend(((s.start, 1, lane), (s.end, -1, lane)))
    active, prev = set(), 0
    overlap = {key: 0 for key in ("any", "pi_sd", "pi_rsp", "rsp_sd")}
    for t, direction, lane in sorted(events):
        if active:
            overlap["any"] += t - prev
            for k in ("pi_sd", "pi_rsp", "rsp_sd"):
                if active.issuperset(k.split("_")):
                    overlap[k] += t - prev
        if direction < 0:
            active.remove(lane)
        else:
            active.add(lane)
        prev = t
    return dict(selected, arm=arm, hz=TICK_HZ, ticks=plan.makespan_ticks,
                ms=plan.makespan_ticks*MS, resources=list(LANES), spans=spans,
                busy_ticks={k: plan.resource_busy_ticks.get(k, 0) for k in LANES},
                overlap_ticks=overlap, evidence="SIM-UNVALIDATED")


def price(data, key, policy, base, batches, layout, transfers, fit, fixed, trace):
    control = EarlySD(len(fit["stage_bases"]), layout["sd_bank_bytes"],
                      prefix=policy in ("early", "host"))
    if policy.startswith("host"):
        control = replace(control, publish_us=10, observe_us=2, visibility_us=50)
    program, leases, ready = early_issue(base, batches, control)
    indices = changes(program, layout, fixed)
    demand = markers(base, batches, ready)
    sums = Counter()
    walls = []
    ring = peak = 0
    for live, weight in [(CONTEXT, 0), *data["counts"]]:
        work = live_program(program, indices, costs(layout, fixed, live))
        plan = schedule_tasks(work, RESOURCES)
        values, r, p = account(plan, leases, demand, layout, transfers, fit)
        ring, peak = max(ring, r), max(peak, p)
        if not weight:
            endpoint = values
            expected = data["controls"].get(key, {}).get(policy)
            if expected is not None and values["wall"] != expected:
                raise ValueError(f"changed matched c128 control {key} {policy}")
            continue
        if trace is not None and live == data["selected"]["live"]:
            trace.update(timeline(key + "-" + policy, data["selected"], plan, transfers))
        sums.update({k: weight * value for k, value in values.items()})
        walls.append(values["wall"])
    n = sum(w for _, w in data["counts"])
    return dict(endpoint=endpoint, totals=sums, wall_ticks=walls,
                mean_ms=sums["wall"] * MS / n, endpoint_ms=endpoint["wall"] * MS,
                ring_peak_bytes=ring, slots_peak=peak, readers=len(ready),
                ready_fraction=sums["ready"] / (n * len(ready)))


def arm(data, params):
    pool, ring, mode, slots, bank = params
    key = arm_name(*params)
    limit = h.LIMITS[pool]
    template = data["templates"][str(ring)]
    prefix = data["memory"]["cart_fixed_bytes"]
    pad = -prefix % 512
    fixed = prefix + pad
    layout, transfers, batches, fit, repacked = placement(template, limit, pad, mode, slots, bank)
    if (layout["cart_bytes"] > limit or layout["rdram_bytes"] > h.STRICT or
            fixed + layout["spill_cart_bytes"] != fit["fixed_end"] or
            layout["gather_sd_bytes"] != 66560 or data["memory"]["canon_bytes"] != 190464):
        raise ValueError("invalid Haidass placement")
    if mode == "native" and key not in data["controls"]:
        raise ValueError("missing saved reservation")
    base, _ = h.physical(h.tasks(template), layout, transfers, fit, fixed)
    batches = h.lookup_fence(base, batches)
    row = dict(key=key, pool=pool, ring_kib=ring, mode=mode, slots=slots, bank_kib=bank,
               layout=layout, regions={k: v for k, v in fit.items() if k != "offsets"},
               repacked=repacked, jobs=sum(len(b.job_ends) or ceil(b.size/PAGE) for b in batches),
               priced={})
    trace = {}
    for policy in POLICIES:
        take = (mode == "native" and (ring, slots, bank) == (REFERENCE_RING[pool], 2, 128)
                and policy == "host")
        row["priced"][policy] = price(data, key, policy, base, batches, layout, transfers,
                                      fit, fixed, trace if take else None)
    return row, trace


def worker(params):
    return arm(_inputs, params)


def evaluate(data, workers):
    """Fork after loading the shared graph. Workers emit no on-host files."""
    import multiprocessing
    global _inputs
    _inputs = data
    params = list(product(h.LIMITS, RINGS, ("native", "matched"), h.SLOTS, h.BANKS))
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        results = pool.map(worker, params, chunksize=1)
    rows = [r for r, _ in results]
    traces = {r["pool"]: tr for r, tr in results if tr}
    return dict(rows=rows, traces=traces)


def remote(data, workers):
    """Stream the same weight-free modules as the sibling Haidass flight."""
    names = ("band_events", "buffer_search", "buffer_replay", "gemv_layout",
             "resource_dag", "projection_tick", "cart_schedule", "cart_regions",
             "pi_cuts", "smol_buffers", "haidass_buffers", "haidass_live")
    modules = [("codesign.event_sim." + name, Path(__file__).with_name(name + ".py").read_text())
               for name in names]
    payload = base64.b64encode(zlib.compress(json.dumps([modules, data, workers]).encode(), 1))
    boot = """
import base64, json, sys, types, zlib
modules, data, workers = json.loads(zlib.decompress(base64.b64decode(payload)))
for name in ('codesign','codesign.event_sim'):
    mod = sys.modules[name] = types.ModuleType(name)
    mod.__path__ = []
for name, source in modules:
    mod = sys.modules[name] = types.ModuleType(name)
    mod.__package__ = 'codesign.event_sim'
    setattr(sys.modules[mod.__package__], name.rsplit('.',1)[1], mod)
    exec(compile(source, '<'+name+'>', 'exec'), mod.__dict__)
from codesign.event_sim.haidass_live import evaluate
answer = json.dumps(evaluate(data, workers), separators=(',',':')).encode()
print(base64.b64encode(zlib.compress(answer, 1)).decode())
"""
    cmd = ["fleet-ssh", "-C", "/home/tech/t64", "x570",
           "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./venv/bin/python -B -"]
    raw = subprocess.check_output(cmd, input=("payload = " + repr(payload) + "\n" + boot).encode())
    return json.loads(zlib.decompress(base64.b64decode(raw)))


def prices(data, result):
    return dict(evidence="SIM-UNVALIDATED", revision=data["revision"], hz=TICK_HZ,
                capacity=CONTEXT, strict_bytes=h.STRICT, memory=data["memory"],
                count_by_live=data["counts"], turns=data["turns"], median=data["selected"],
                rows=result["rows"])


def comparisons(priced, pool, ring, mode):
    """Compare one fixed deployment to each alternative, without switching per step."""
    weights = [w for _, w in priced["count_by_live"]]
    rows = {f"{r['slots']}x{r['bank_kib']}": r for r in priced["rows"]
            if (r["pool"], r["ring_kib"], r["mode"]) == (pool, ring, mode)}
    ref = rows["2x128"]
    base = ref["priced"]["host"]
    out = {}
    for key, row in rows.items():
        host, whole = (row["priced"][name] for name in ("host", "host_full"))
        diffs = [x - y for x, y in zip(host["wall_ticks"], base["wall_ticks"], strict=True)]
        out[key] = dict(delta_ms=host["mean_ms"] - base["mean_ms"],
                        delta_sd_bytes=row["layout"]["sd_bytes"] - ref["layout"]["sd_bytes"],
                        delta_slot_stall_ms=(host["totals"]["slot_stall"] -
                                             base["totals"]["slot_stall"]) * MS / sum(weights),
                        prefix_saved_ms=whole["mean_ms"] - host["mean_ms"],
                        faster_visits=sum(w for w, d in zip(weights, diffs, strict=True) if d < 0),
                        largest_win_ms=max(0, -min(diffs)) * MS)
    return out


def write(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specialists", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    root = args.specialists
    here = root / "image-c-sd-overlap-20261226/console-cycle-20261227/search/haidass"
    out = here / "live"
    if args.summary_only:
        priced = json.loads((out / "prices.json").read_text())
    else:
        data = prepare(root / "five-tick-20261226/dense.json",
                       root / "broad64-20261227/lengths.json", here / "result.json")
        result = remote(data, args.workers)
        priced = prices(data, result)
        out.mkdir(exist_ok=True)
        for pool, trace in result["traces"].items():
            write(out / f"trace-{pool}.json", trace)
        write(out / "prices.json", priced)
    summary = summarize(priced)
    write(out / "summary.json", summary)
    print(json.dumps(summary["metrics"], indent=2))


def summarize(priced):
    turns = priced["turns"]
    counts = priced["count_by_live"]
    n = sum(weight for _, weight in counts)
    metrics = dict(requests=len(turns), prompt_tokens=sum(t["prompt"] for t in turns),
                   predictions=sum(t["generated"] for t in turns), decode_visits=n,
                   positions=len(counts), weighted_live=sum(p*w for p, w in counts)/n,
                   median_live=priced["median"]["live"], capacity=CONTEXT,
                   placements=len(priced["rows"]), policies=len(POLICIES),
                   endpoint_controls=0)
    if n != metrics["predictions"] - metrics["requests"]:
        raise ValueError("prefill was counted as decode")
    columns = ("mean_ms", "endpoint_ms", "sd_ms", "pi_ms", "rsp_ms", "cpu_ms",
               "slot_stall_ms", "other_gap_ms", "pi_wait_ms", "ready_pct")
    cards = {}
    for r in priced["rows"]:
        if r["mode"] == "native":
            metrics["endpoint_controls"] += len(h.POLICIES)
        layout = r["layout"]
        rows = {}
        for policy, p in r["priced"].items():
            weighted = sum(t*w for t, (_, w) in zip(p["wall_ticks"], counts, strict=True))
            if weighted != p["totals"]["wall"]:
                raise ValueError("position and schedule walls differ")
            values = [p["mean_ms"], p["endpoint_ms"]]
            values += [p["totals"][k] * MS / n for k in
                       ("sd", "pi", "rsp", "cpu", "slot_stall", "other_gap", "pi_wait")]
            rows[policy] = [round(v, 6) for v in (*values, 100*p["ready_fraction"])]
        cards[r["key"]] = dict(rdram=layout["rdram_bytes"], cart=layout["cart_bytes"],
                               sd_bytes=layout["sd_bytes"], jobs=r["jobs"], rows=rows)
    groups = {}
    for pool, ring, mode in product(h.LIMITS, RINGS, ("native", "matched")):
        prefix = f"{pool}-{ring}-{mode}"
        batch = [r for r in priced["rows"] if r["key"].startswith(prefix + "-")]
        if len(batch) != 9:
            raise ValueError(f"incomplete grid {prefix}")
        if mode == "matched" and len({(r["layout"]["sd_bytes"], r["layout"]["cold_bytes"],
                                      r["jobs"], r["priced"]["host"]["totals"]["staged_sd"])
                                     for r in batch}) != 1:
            raise ValueError(f"changed matched SD service {prefix}")
        groups[prefix] = {policy: min(batch, key=lambda r: r["priced"][policy]["mean_ms"])["key"]
                          for policy in POLICIES}
        if mode != "native" or ring != REFERENCE_RING[pool]:
            continue
        for slots, bank in product(h.SLOTS, h.BANKS):
            key = arm_name(pool, ring, mode, slots, bank)
            row = cards[key]["rows"]
            metrics[f"{pool}_{slots}x{bank}_host_ms"] = row["host"][0]
            if (slots, bank) == (2, 128):
                metrics[pool + "_c128_host_ms"] = row["host"][1]
                metrics[pool + "_slot_stall_ms"] = row["host"][6]
                metrics[pool + "_pi_release_wait_ms"] = row["host"][8]
                metrics[pool + "_ready_pct"] = row["host"][9]
                metrics[pool + "_decode_only_sum_s"] = row["host"][0] * n / 1000
    comparisons_by_map = {f"{pool}-{ring}-{mode}": comparisons(priced, pool, ring, mode)
                          for pool, ring in REFERENCE_RING.items() for mode in ("native", "matched")}
    return dict(evidence=priced["evidence"], revision=priced["revision"], metrics=metrics,
                host_vs_2x128=comparisons_by_map,
                trace_arms={k: arm_name(k, ring, "native", 2, 128) + "-host"
                            for k, ring in REFERENCE_RING.items()},
                traces={k: f"trace-{k}.json" for k in h.LIMITS},
                coverage=dict(prefill_priced=False, first_predictions_excluded=len(turns),
                              stops=dict(Counter(t["reason"] for t in turns)),
                              generated_headers=sum(t["header"] for t in turns),
                              min_live=counts[0][0], max_live=counts[-1][0]),
                reserves=dict(strict_rdram=h.STRICT, canon=priced["memory"]["canon_bytes"],
                              held_end=USB, split_high=[RESUME, SAVE], matched_staging=ENVELOPE),
                sources=dict(ledger="prices.json", baseline="../result.json",
                             dense="../../../../../five-tick-20261226/dense.json",
                             lengths="../../../../../broad64-20261227/lengths.json"),
                reference_ring_kib=REFERENCE_RING, best_live=groups, columns=columns, cards=cards)


if __name__ == "__main__":
    main()

# Author · sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.18
