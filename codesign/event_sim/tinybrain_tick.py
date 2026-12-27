"""Tick service budget for the pinned TinyBrainBot Mixtral decode geometry."""
from collections import Counter, OrderedDict
from math import ceil

from .gemv_layout import Matrix
from .projection_tick import PI_MB_S, PI_SETUP_US, TICK_HZ, W4_MMAC_S, W8_MMAC_S
from .resource_dag import Task, schedule_tasks

REVISION = "b451338e8f97bde2f5e0bafd237f705ba80343ee"
LAYERS, EXPERTS, TOP_K, WIDTH, FFN, VOCAB = 12, 36, 4, 512, 384, 32000
REQUESTS = LAYERS * TOP_K
MIB = 1 << 20
ATTENTION = (Matrix("q", WIDTH, WIDTH), Matrix("k", 128, WIDTH),
             Matrix("v", 128, WIDTH), Matrix("o", WIDTH, WIDTH))
EXPERT = (Matrix("gate", FFN, WIDTH), Matrix("up", FFN, WIDTH), Matrix("down", WIDTH, FFN))
EXPERT_BYTES = sum(size for matrix in EXPERT for size, _ in matrix.slabs())
SD_BYTES = ceil(EXPERT_BYTES / 512) * 512
ROUTER_BYTES = WIDTH * EXPERTS * 4
NORM_BYTES = (2 * LAYERS + 1) * WIDTH * 4


def geometry(context, head_bits):
    head = VOCAB * (WIDTH + 4) if head_bits == 8 else sum(size for size, _ in Matrix("head", VOCAB, WIDTH).slabs())
    resident = NORM_BYTES + head + LAYERS * (ROUTER_BYTES + sum(size for mat in ATTENTION for size, _ in mat.slabs()))
    cart_budget = 64 * MIB - MIB - resident - 2 * SD_BYTES
    cache = LAYERS * context * 2 * 2 * (64 + 2)
    # Assign the existing 64 KiB reserve to RMS scales, wider PI bands and slack.
    buffers = 2 * max(65536, 128 * (WIDTH + 4) if head_bits == 8 else 0)
    slack = (192 << 10) - NORM_BYTES - buffers
    fixed_rdram = (2 * MIB + (300 + 128) * 1024 + buffers + NORM_BYTES + slack
                   + VOCAB * 4 + context * 192)
    return {"head_bytes": head, "norm_bytes": NORM_BYTES, "pi_buffers": buffers, "reserve_bytes": slack, "resident_matrix_bytes": resident,
            "cart_expert_bundles": cart_budget // EXPERT_BYTES,
            "rdram_cache_expert_bundles": (8 * MIB - cache - fixed_rdram) // EXPERT_BYTES,
            "int8_kv_bytes": cache, "bf16_kv_bytes": LAYERS * context * 2 * 2 * 64 * 2,
            "rdram_without_expert_cache_bytes": cache + fixed_rdram,
            "full_image_before_rom_and_scratch_bytes": resident + LAYERS * EXPERTS * EXPERT_BYTES}


def expert_slabs(matrix, tail_tiles=None):
    """Optionally split the final down slab between complete 32-row tiles."""
    slabs = list(matrix.slabs())
    if tail_tiles is not None and matrix == EXPERT[-1]:
        size, macs = slabs.pop()
        tiles = macs // (32 * matrix.columns)
        if type(tail_tiles) is not int or not 0 < tail_tiles < tiles:
            raise ValueError("tail must split the last down slab")
        slabs.extend((size // tiles * n, macs // tiles * n) for n in (tiles-tail_tiles, tail_tiles))
    return slabs


def decode_tasks(context, head_bits, routes, sd_mode, *, tail_tiles=None):
    """Lower one routed token, retaining the two staging-buffer leases."""
    if sd_mode not in ("isolated_serial", "concurrent"):
        raise ValueError(f"unknown SD mode: {sd_mode}")
    if len(routes) != LAYERS or any(
        len(sources) != TOP_K or any(source not in ("cart", "rdram", "sd") for source in sources)
        for sources in routes
    ):
        raise ValueError(f"expected {LAYERS} layers of {TOP_K} expert sources")
    tasks, traffic = [], Counter()
    pi_live, sd_live = [], []
    serialized = sd_mode == "isolated_serial"

    def add(name, us, resources, *deps):
        tasks.append(Task(name, ceil(us * TICK_HZ / 1e6), resources, tuple(dict.fromkeys(deps))))
        return name

    def cpu(name, us, *deps):
        return add(name, us, ("cpu",), *deps)

    def pi(name, size, reader, *extra):
        # PI staging buffers remain live through their actual reader.
        ready = add(name + ".pi", PI_SETUP_US + size / PI_MB_S,
                    ("pi", "cart") if serialized else ("pi",),
                    *(item[0] for item in pi_live[-1:]), *(item[1] for item in pi_live[-2:-1]), *extra)
        pi_live.append((ready, reader))
        traffic["pi_bytes"] += size
        return ready

    def matrix(prefix, mat, activation, source="cart", weight_ready=None, *, tail=None):
        phase = f"{prefix}.{mat.name}"
        done = activation
        for index, (size, macs) in enumerate(expert_slabs(mat, tail)):
            name = f"{phase}.{index}"
            rsp = name + ".rsp"
            deps = (done,)
            if source != "rdram":
                deps += (pi(name, size, rsp, *((weight_ready,) if weight_ready else ())),)
            done = add(rsp, macs / W4_MMAC_S, ("rsp",), *deps)
        return cpu(phase + ".finish", 20 + mat.rows / 24, done)

    embed = pi("embed", 4104 if head_bits == 8 else 8256, "embed.unpack")
    state = cpu("embed.unpack", 90, embed)
    for layer, sources in enumerate(routes):
        name = f"L{layer:02}"
        norm = cpu(name + ".attn_norm", 215, state)
        qkv = norm
        for mat in ATTENTION[:3]:
            qkv = matrix(name, mat, qkv)
        append = cpu(name + ".rope_kv", 180, qkv)
        macs = WIDTH * context
        qk = add(name + ".qk", macs / 14.804, ("rsp",), append)
        softmax = cpu(name + ".softmax", 24 + 2 * context, qk)
        av = add(name + ".av", macs / 18.102, ("rsp",), softmax)
        attn = matrix(name, ATTENTION[3], av)
        mlp = cpu(name + ".moe_norm", 215, attn)
        gate = name + ".router"
        half = ROUTER_BYTES // 2
        ready = (pi(gate + ".0", half, gate), pi(gate + ".1", half, gate))
        router = cpu(gate, 2400, mlp, *ready)
        done = router
        # Start local work first. Preserve routing weights and the final sum order.
        last_cold = max((i for i, source in enumerate(sources) if source == "sd"), default=-1)
        for index, source in sorted(enumerate(sources), key=lambda item: item[1] == "sd"):
            phase = f"{name}.expert{index}"
            traffic[source + "_expert_requests"] += 1
            sd_ready = None
            if source == "sd":
                service = SD_BYTES / (22.17 if serialized else 10.3) + 204
                sd_ready = add(phase + ".sd", service, ("sd", "cart") if serialized else ("sd",),
                               router, *(item[0] for item in sd_live[-1:]), *(item[1] for item in sd_live[-2:-1]))
                traffic["sd_sector_bytes"] += SD_BYTES
            weight_ready = sd_ready or router
            gate_up = matrix(phase, EXPERT[0], done, source, weight_ready)
            gate_up = matrix(phase, EXPERT[1], gate_up, source, weight_ready)
            act = cpu(phase + ".swiglu", 30 + FFN / 8, gate_up)
            tail = tail_tiles if sd_ready and index == last_cold else None
            done = matrix(phase, EXPERT[2], act, source, weight_ready, tail=tail)
            if sd_ready:
                sd_live.append((sd_ready, pi_live[-1][0]))
        combined = cpu(name + ".weighted_sum", TOP_K * 80, done)
        state = cpu(name + ".residual", 160, combined)
    head = cpu("head.norm", 160, state)
    if head_bits == 4:
        head = matrix("output", Matrix("head", VOCAB, WIDTH), head)
    else:
        for band in range(VOCAB // 128):
            name = f"head.{band:03}"
            fetched = pi(name, 128 * (WIDTH + 4), name + ".scale")
            logits = add(name + ".rsp", 128 * WIDTH / W8_MMAC_S, ("rsp",), head, fetched)
            head = cpu(name + ".scale", 18, logits)
    cpu("sample", 800, head)
    return tasks, traffic


def simulate(context, head_bits, routes, sd_mode, *, return_schedule=False):
    """Schedule the selected expert sources and optionally return the resource DAG timeline."""
    tasks, traffic = decode_tasks(context, head_bits, routes, sd_mode)
    schedule = schedule_tasks(tasks, {key: 1 for key in ("pi", "cart", "cpu", "sd", "rsp")})
    metrics = {"elapsed_ms": schedule.makespan_ticks * 1000 / TICK_HZ, "traffic": dict(traffic),
               "resource_ms": {key: ticks * 1000 / TICK_HZ for key, ticks in schedule.resource_busy_ticks.items()}}
    return (metrics, schedule) if return_schedule else metrics


def balanced(misses):
    order = ["sd" if (i + 1) * misses // REQUESTS > i * misses // REQUESTS else "cart" for i in range(REQUESTS)]
    return [order[i:i + TOP_K] for i in range(0, REQUESTS, TOP_K)]


def classify(tokens, cart, slots):
    """Replay layer/ID requests through static cart pins and one global RDRAM LRU."""
    cache = OrderedDict()
    for layers in tokens:
        row = []
        for layer, experts in enumerate(layers):
            keys = [(layer, expert) for expert in experts]
            sources = ["cart" if key in cart else "rdram" if key in cache else "sd" for key in keys]
            for key, source in sorted(zip(keys, sources), key=lambda item: item[1] == "sd"):
                if source == "rdram":
                    cache.move_to_end(key)
                elif source == "sd" and slots:
                    cache[key] = None
                    if len(cache) > slots:
                        cache.popitem(last=False)
            row.append(sources)
        yield row


def screen(context, head_bits):
    layout = geometry(context, head_bits)
    uniform_misses = round(REQUESTS * (1 - layout["cart_expert_bundles"] / (LAYERS * EXPERTS)))
    scenarios = {}
    for mode in ("isolated_serial", "concurrent"):
        cases = [simulate(context, head_bits, balanced(m), mode) for m in range(REQUESTS + 1)]
        feasible = [m for m, case in enumerate(cases) if case["elapsed_ms"] <= 1200]
        limit = max(feasible, default=None)
        scenarios[mode] = {"cart_only": cases[0], "uniform": cases[uniform_misses],
                           "uniform_misses": uniform_misses, "max_sd_misses_at_1200": limit,
                           "at_limit": None if limit is None else cases[limit],
                           "hit_fraction_needed": None if limit is None else (REQUESTS - limit) / REQUESTS}
    return {"context": context, "head_bits": head_bits, "geometry": layout, "scenarios": scenarios}


def holdout_rankings(cases):
    """Rank keys on other prompts' decodes, with a deterministic tie break."""
    counts = []
    for case in cases:
        first = case["prompt_tokens"] - 1
        end = first + case["generated_tokens"]
        routes = case["routes"]
        if first < 0 or end <= first or len(routes) not in (end, end + 1):
            raise ValueError(f"bad token bounds: {case['id']}")
        for layers in routes:
            if len(layers) != LAYERS or any(len(ids) != TOP_K or len(set(ids)) != TOP_K
                                           or any(type(i) is not int or not 0 <= i < EXPERTS for i in ids)
                                           for ids in layers):
                raise ValueError(f"invalid expert route: {case['id']}")
        counts.append(Counter((layer, expert) for token in routes[first:end]
                              for layer, experts in enumerate(token) for expert in experts))
    if len(cases) < 2:
        raise ValueError("at least two independent prompt traces are required")
    total = sum(counts, Counter())
    ids = [(layer, expert) for layer in range(LAYERS) for expert in range(EXPERTS)]
    for case, local in zip(cases, counts):
        yield case, sorted(ids, key=lambda key: (-(total[key] - local[key]), key))


def holdout_routes(cases, cart_slots, rdram_slots, *, policy="lru"):
    """Yield each prompt's forward count and classified prompt/decode routes."""
    if policy not in ("lru", "pin"):
        raise ValueError("unknown expert placement")
    for case, ranked in holdout_rankings(cases):
        pins = frozenset(ranked[:cart_slots])
        first = case["prompt_tokens"] - 1
        end = first + case["generated_tokens"]
        tiered = []
        for slots in rdram_slots:
            if policy == "pin":
                # Load once at session startup. The held-out prompt cannot affect pins.
                hot = set(ranked[:slots])
                warm = set(ranked[slots:slots + cart_slots])
                tiers = {**dict.fromkeys(hot, "rdram"), **dict.fromkeys(warm, "cart")}
                tiered.append([[[tiers.get((i, e), "sd") for e in experts]
                                for i, experts in enumerate(step)] for step in case["routes"][:end]])
            else:
                tiered.append(list(classify(case["routes"][:end], pins, slots)))
        yield case["id"], first, tiered


def replay(cases, *, context, head_bits=8):
    """Leave one prompt out of static placement and replay its warmed decode."""
    from statistics import mean, median

    layout = geometry(context, head_bits)
    slot_counts = (0, layout["rdram_cache_expert_bundles"])
    timings = {}
    report = []
    for case_id, first, variants in holdout_routes(cases, layout["cart_expert_bundles"], slot_counts):
        end = len(variants[0])
        row = {"id": case_id, "prompt_forward_positions": first, "generated_predictions": end - first}
        for slots, tiered in zip(slot_counts, variants):
            decode = tiered[first:]
            misses = [sum(s.count("sd") for s in token) for token in decode]
            ranked_positions = sorted(range(len(misses)), key=lambda at: (misses[at], at))
            latencies = {}
            for percentile in (50, 95, 100):
                offset = ranked_positions[ceil(percentile * len(misses) / 100) - 1]
                position = decode[offset]
                signature = tuple(tuple(sorted(sources)) for sources in position)
                if signature not in timings:
                    timings[signature] = {mode: simulate(context, head_bits, signature, mode)["elapsed_ms"]
                                          for mode in ("isolated_serial", "concurrent")}
                latencies[f"p{percentile}_sd_miss_sample"] = {"decode_index": offset, "sd_misses": misses[offset],
                                                              "elapsed_ms": timings[signature]}

            def tiers(positions):
                return dict(Counter(source for layers in positions for sources in layers for source in sources))

            def distribution(values):
                ranked_values = sorted(values)
                return {"mean": mean(values), "p50": median(values),
                        "p95": ranked_values[ceil(0.95 * len(values)) - 1], "max": max(values)}

            row[f"rdram_slots_{slots}"] = {"prompt_request_tiers": tiers(tiered[:first]),
                                           "decode_request_tiers": tiers(decode),
                                           "decode_sd_misses": distribution(misses),
                                           "scheduled_miss_samples": latencies}
        report.append(row)
    return {"context": context, "head_bits": head_bits, "geometry": layout, "cases": report}


if __name__ == "__main__":
    import argparse
    import json
    import sys

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--routes-stdin", action="store_true", help="read an array of held-out route cases from stdin")
    args = cli.parse_args()
    cases = json.load(sys.stdin) if args.routes_stdin else None
    rows = ([replay(cases, context=ctx, head_bits=bits) for bits in (8, 4) for ctx in (128, 384)] if cases is not None
            else [screen(ctx, bits) for bits in (8, 4) for ctx in (128, 384)])
    print(json.dumps({"revision": REVISION, "evidence": "SIM-UNVALIDATED",
                      "expert_bundle_bytes": EXPERT_BYTES, "sd_bundle_sector_bytes": SD_BYTES,
                      "rows": rows}, indent=2))
