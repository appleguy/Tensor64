"""Replay native T1 routes against explicit console file and residency assumptions."""

import argparse
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import sys

from .v8_sd_answer import SECTOR

LAYERS, WIDTH, INNER, EXPERTS, TOP_K, VOCAB = 12, 768, 512, 24, 4, 16384
PAGE = 128 * 1024
MIB = 1024 * 1024
CAPACITY = 128
PYRA_ZHASH = "1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711"
# Bytes per 256 coefficients, represented as (codes, scales and other metadata).
FORMATS = {"q4": (128, 16), "affine4": (128, 20), "q6": (192, 18), "q8": (256, 16)}
CLOCKS = {"sd_list_Bps": 22_774_000, "sd_dat_Bps": 23_027_000,
          "pi_Bps": 50_000_000, "pi_fast_Bps": 51_200_000}
SCENARIOS = {
    "q8-lru": dict(kind="q8"),
    "mixed-lru": dict(kind="mixed"),
    "mixed-frequent": dict(kind="mixed", cache_policy="frequent"),
    "mixed-frequent-rows": dict(kind="mixed", cache_policy="frequent-rows"),
    "mixed-warm": dict(kind="mixed", cache_policy="frequent-rows", head_mib=3, final_row_only=True),
    "mixed-warm-56": dict(kind="mixed", cache_policy="frequent-rows", head_mib=3,
                          final_row_only=True, cart_mib=56),
    "q4-warm": dict(kind="q4", cache_policy="frequent-rows", head_mib=3, final_row_only=True),
    "q4-head-warm": dict(kind="q4-head", cache_policy="frequent-rows", head_mib=3, final_row_only=True),
    "q4-head-warm-56": dict(kind="q4-head", cache_policy="frequent-rows", head_mib=3,
                           final_row_only=True, cart_mib=56),
}


def pad(size, alignment):
    return -(-size // alignment) * alignment


@dataclass(frozen=True)
class Block:
    name: str
    rows: int
    cols: int
    fmt: str
    tile: int = 64

    @property
    def row(self):
        return self.cols * 4 if self.fmt == "f32" else self.cols // 256 * sum(FORMATS[self.fmt])

    @property
    def payload(self):
        return self.rows * self.row

    @property
    def media(self):
        return pad(self.payload, SECTOR)

    @property
    def metadata(self):
        return 0 if self.fmt == "f32" else self.rows * (self.cols // 256) * FORMATS[self.fmt][1]

    @property
    def tiles(self):
        return -(-self.rows // self.tile)


@dataclass(frozen=True)
class Layout:
    kind: str
    attention: tuple
    head: Block
    gate: Block
    up: Block
    down: tuple
    router: Block = Block("router", EXPERTS, WIDTH, "f32")
    norm: Block = Block("norm", 1, WIDTH, "f32")

    def expert(self, layer):
        return self.gate, self.up, self.down[layer]

    @property
    def fixed(self):
        return (self.head, self.norm) + (self.attention + (self.router, self.norm, self.norm)) * LAYERS


def layout(kind):
    if kind not in ("q8", "mixed", "q4", "q4-head"):
        raise ValueError(f"unknown layout {kind}")
    q8 = kind == "q8"
    attn = "q8" if q8 else "q4"
    value = "q8" if kind in ("q8", "mixed") else "q4"
    expert = "q8" if q8 else "affine4" if kind == "mixed" else "q4"
    down = tuple(Block("down", WIDTH, INNER, "q6" if kind == "mixed" and l in {0, 3, 6, 9, 10, 11}
                       else expert) for l in range(LAYERS))
    head = Block("head", VOCAB, WIDTH, "q8" if q8 else "q4" if kind == "q4-head" else "q6", 128)
    return Layout(kind, (Block("q", WIDTH, WIDTH, attn), Block("k", 256, WIDTH, attn),
                         Block("v", 256, WIDTH, value), Block("o", WIDTH, WIDTH, attn)),
                  head, Block("gate", INNER, WIDTH, expert), Block("up", INNER, WIDTH, expert), down)


def model_geometry(model, cart_mib, head_mib):
    fixed = sum(b.media for b in model.fixed)
    experts = [sum(b.media for b in model.expert(layer)) for layer in range(LAYERS)]
    pitch = pad(max(experts), PAGE)
    cache_base = pad(fixed, PAGE)
    room = cart_mib * MIB - cache_base
    if room < 0 or not 0 <= head_mib <= 3 or cart_mib > 56:
        raise ValueError("selected cart/RDRAM budget is outside the explicit deployment envelope")
    resident_bands = min(model.head.tiles, head_mib * MIB // (128 * model.head.row))
    return dict(fixed_media_B=fixed, full_model_media_B=fixed + EXPERTS * sum(experts),
                full_model_metadata_B=sum(b.metadata for b in model.fixed)
                + EXPERTS * sum(b.metadata for layer in range(LAYERS) for b in model.expert(layer)),
                expert_media_B_by_layer=experts, cart_budget_B=cart_mib * MIB,
                cart_fixed_to_cache_pad_B=cache_base - fixed,
                cart_cache_pitch_B=pitch, cart_cache_slots=room // pitch,
                cart_slack_B=room % pitch, retained_head_bands=resident_bands,
                retained_head_B=resident_bands * 128 * model.head.row,
                fp16_kv_B=2 * LAYERS * CAPACITY * 256 * 2)


def counters():
    return Counter({name: 0 for name in (
        "pi_B", "pi_metadata_B", "pi_tiles", "sd_B", "sd_compulsory_B",
        "sd_alignment_B", "sd_calls", "expert_accesses", "expert_hits", "sd_distinct_B",
        "sd_repeat_B", "expert_route_references", "expert_dedup_PI_B")})


def calc(prompt, predictions, routes, model, geometry, tile=32, cache_policy="lru",
         final_row_only=False, traffic_only_beyond_cap=False, observe=None):
    """Consume token-major route rows, one 12x4 row per evaluated input position."""
    if (not prompt or not predictions
            or len(prompt) + len(predictions) > CAPACITY and not traffic_only_beyond_cap):
        raise ValueError("request violates 128-total-position cap")
    if len(routes) != len(prompt) + len(predictions) - 1 or tile < 1:
        raise ValueError("route row count does not match prefill plus later inputs")
    if any(not isinstance(x, int) or not 0 <= x < VOCAB for x in (*prompt, *predictions)):
        raise ValueError("invalid Pyra token ID")
    if 1 in predictions[:-1]:
        raise ValueError("route tape evaluates after EOS")
    stages = {}
    cache = OrderedDict()
    visits = Counter()
    seen = set()
    slots = geometry["cart_cache_slots"]
    first_resident_id = VOCAB - geometry["retained_head_bands"] * model.head.tile
    if cache_policy not in ("lru", "frequent", "frequent-rows"):
        raise ValueError("unknown cart admission policy")

    def admit(key):
        if not slots:
            return
        if len(cache) == slots:
            if cache_policy == "lru":
                cache.popitem(last=False)
            else:
                # Retain the incumbent on a tie. Counts are prompt-local and
                # include only routes already consumed through this request.
                def value(item):
                    return visits[item] * geometry["expert_media_B_by_layer"][item[0]]
                victim = min(cache, key=value)
                if value(key) <= value(victim):
                    return
                del cache[victim]
        cache[key] = None

    def charge(stage, block, retained_bands=0):
        stage["pi_B"] += block.payload - retained_bands * block.tile * block.row
        stage["pi_metadata_B"] += block.metadata * (block.rows - retained_bands * block.tile) // block.rows
        stage["pi_tiles"] += block.tiles - retained_bands

    def step(tokens, slab, logit, later=0):
        stage = {}
        for key in ("embedding", "attention", "router_norm", "experts", "head"):
            stage[key] = counters()
        stage["expert_layers"] = []
        for token in dict.fromkeys(tokens):
            if token < first_resident_id:
                charge(stage["embedding"], Block("embedding", 1, WIDTH, model.head.fmt))
        for layer in range(LAYERS):
            out = counters()
            stage["expert_layers"].append(out)
            only_kv = final_row_only and layer == LAYERS - 1 and not logit
            for block in model.attention:
                if only_kv and block.name in ("q", "o"):
                    continue
                charge(stage["attention"], block)
            charge(stage["router_norm"], model.norm)
            if only_kv:
                continue
            for block in (model.router, model.norm):
                charge(stage["router_norm"], block)
            # Full attention retains its original order. After routing this tile,
            # schedule each distinct expert once, retaining the original sum order.
            rows = slab[-1:] if final_row_only and layer == LAYERS - 1 else slab
            keys = Counter((layer, expert) for row in rows for expert in row[layer])
            blocks = model.expert(layer)
            payload = sum(b.payload for b in blocks)
            media = geometry["expert_media_B_by_layer"][layer]
            resident = frozenset(cache) if observe and later else None
            misses = [] if resident is not None else None
            for key, multiplicity in keys.items():
                out["expert_accesses"] += 1
                out["expert_route_references"] += multiplicity
                out["expert_dedup_PI_B"] += (multiplicity - 1) * payload
                visits[key] += multiplicity if cache_policy == "frequent-rows" else 1
                for block in blocks:
                    charge(out, block)
                first = key not in seen
                if first:
                    out["sd_compulsory_B"] += payload
                    out["sd_distinct_B"] += media
                    seen.add(key)
                if key in cache:
                    out["expert_hits"] += 1
                    cache.move_to_end(key)
                else:
                    if misses is not None:
                        misses.append(key)
                    out["sd_B"] += media
                    if not first:
                        out["sd_repeat_B"] += media
                    out["sd_alignment_B"] += media - payload
                    out["sd_calls"] += -(-media // PAGE)
                    admit(key)
            if resident is not None:
                observe(later, layer, resident, tuple(misses), frozenset(cache))
            stage["experts"].update(out)
        if logit:
            charge(stage["router_norm"], model.norm)
            charge(stage["head"], model.head, geometry["retained_head_bands"])
        return stage

    for i, route in enumerate(routes):
        if len(route) != LAYERS or any(len(g) != TOP_K or len(set(g)) != TOP_K
                                       or any(not isinstance(x, int) or not 0 <= x < EXPERTS for x in g)
                                       for g in route):
            raise ValueError(f"invalid 12 by 4 top-k route row {i}")
    for start in range(0, len(prompt), tile):
        end = min(start + tile, len(prompt))
        stages[f"prefill:{start}"] = step(prompt[start:end], routes[start:end], end == len(prompt))
    for index in range(1, len(predictions)):
        route = len(prompt) + index - 1
        stages[f"later:{index}"] = step(predictions[index-1:index], routes[route:route+1], True, index)
    return stages


def totals(rows):
    all_stages = {}
    for row in rows:
        for phase, stage in row["positions"].items():
            summary = all_stages.setdefault(phase.split(":")[0], {})
            for name, terms in stage.items():
                if name == "expert_layers":
                    continue
                summary.setdefault(name, counters()).update(terms)
    return all_stages


def phase_floor(stage, pi_hz, sd_hz):
    """Transport floor of the router-first schedule with no cross-phase prefetch."""
    fixed_pi = sum(stage[key]["pi_B"] for key in ("embedding", "attention", "router_norm", "head"))
    return fixed_pi / pi_hz + sum(
        max(layer["pi_B"] / pi_hz, layer["sd_B"] / sd_hz)
        for layer in stage["expert_layers"])


def rate_to_budget(position_layers, pi_s, positions, budget):
    """Required constant SD rate if all fixed-phase PI and overlap assumptions hold."""
    if pi_s >= budget:
        return None
    low, high = 0, 1
    remainder = (budget - pi_s) * positions

    def fits(rate):
        return sum(max(0.0, sd_B / rate - pi_time)
                   for sd_B, pi_time in position_layers) <= remainder

    while not fits(high):
        high *= 2
    while low + 1 < high:
        mid = (high + low) // 2
        if fits(mid):
            high = mid
        else:
            low = mid
    return high


def price(stages, positions, ledger, phase):
    terms = counters()
    for stage in stages.values():
        terms.update(stage)
    sd = terms["sd_B"] / CLOCKS["sd_list_Bps"] / positions
    pi = terms["pi_B"] / CLOCKS["pi_Bps"] / positions
    selected = [stage for row in ledger for key, stage in row["positions"].items()
                if key.split(":")[0] == phase]
    floor = sum(phase_floor(stage, CLOCKS["pi_Bps"], CLOCKS["sd_list_Bps"])
                for stage in selected) / positions
    fast_floor = sum(phase_floor(stage, CLOCKS["pi_fast_Bps"], CLOCKS["sd_dat_Bps"])
                     for stage in selected) / positions
    details = {}
    if phase == "later":
        layers = [(layer["sd_B"], layer["pi_B"] / CLOCKS["pi_Bps"])
                  for stage in selected for layer in stage["expert_layers"]]
        details = dict(sd_limited_layers=sum(sd_B / CLOCKS["sd_list_Bps"] > pi_t
                                             for sd_B, pi_t in layers),
                       expert_layer_count=len(layers),
                       router_first_sd_required_Bps=rate_to_budget(layers, pi, positions, 1.2),
                       router_first_sd_required_with_100ms_reserved_Bps=
                       rate_to_budget(layers, pi, positions, 1.1))
    return dict(positions=positions, sd_s=sd, pi_s=pi, perfect_overlap_s=max(sd, pi),
                router_first_floor_s=floor, router_first_budget_s=1.2-floor,
                router_first_fast_floor_s=fast_floor,
                serialized_s=sd + pi, perfect_overlap_budget_s=1.2 - max(sd, pi),
                serialized_budget_s=1.2-sd-pi, sd_required_Bps=terms["sd_B"]/positions/1.2,
                pi_required_Bps=terms["pi_B"]/positions/1.2,
                sd_dat_s=terms["sd_B"]/positions/CLOCKS["sd_dat_Bps"],
                pi_fast_s=terms["pi_B"]/positions/CLOCKS["pi_fast_Bps"], totals=terms, **details)


def replay(cases, *, kind, cart_mib=48, head_mib=0, tile=32, cache_policy="lru",
           final_row_only=False, traffic_only_beyond_cap=False):
    model = layout(kind)
    geometry = model_geometry(model, cart_mib, head_mib)
    ledger = []
    names = set()
    for case in cases:
        name, prompt, predictions = (case[k] for k in ("case", "prompt", "predictions"))
        if name in names:
            raise ValueError(f"duplicated request {name}")
        names.add(name)
        ledger.append(dict(case=name, prompt_ids=len(prompt), predictions=len(predictions),
                           stop=case.get("stop"), positions=calc(
                               prompt, predictions, case["routes"], model, geometry, tile,
                               cache_policy, final_row_only, traffic_only_beyond_cap)))
    n_later = sum(row["predictions"] - 1 for row in ledger)
    stages = totals(ledger)
    return dict(layout=kind, geometry=geometry, prompt_tile=tile, cache_policy=cache_policy,
                final_row_only=final_row_only, clocks=CLOCKS,
                cohort=dict(requests=len(ledger), prompt_ids=sum(r["prompt_ids"] for r in ledger),
                            later=n_later, predictions=n_later + len(ledger),
                            beyond_c128=sum(max(0, r["prompt_ids"] + r["predictions"] - CAPACITY)
                                            for r in ledger)),
                cold_fixed=dict(sd_B=geometry["fixed_media_B"],
                                additional_pi_B=geometry["retained_head_B"],
                                managed_bytes_only=True),
                stages=stages, prices={phase: price(stage, len(ledger) if phase == "prefill" else n_later,
                                                   ledger, phase)
                                      for phase, stage in stages.items()},
                requests=ledger)


def write_result(path, result):
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as handle:
            json.dump(result, handle, separators=(",", ":"))
            handle.write("\n")
    else:
        path.write_text(json.dumps(result, separators=(",", ":")) + "\n")


def console_prefix(cases):
    clipped = []
    for case in cases:
        count = CAPACITY - len(case["prompt"])
        if count < 1:
            raise ValueError(f"{case['case']} does not leave room for one prediction")
        if len(case["predictions"]) > count:
            case = dict(case, predictions=case["predictions"][:count],
                        routes=case["routes"][:CAPACITY - 1], stop="c128")
        clipped.append(case)
    return clipped


def suite_metrics(suite):
    output = {}
    for key, result in suite.items():
        for phase, price_row in result["prices"].items():
            for metric in ("sd_s", "pi_s", "router_first_floor_s"):
                output[f"{key.replace('-', '_')}_{phase}_{metric}"] = price_row[metric]
    return output


def stop_breakdown(ledger):
    cohorts = defaultdict(list)
    for request in ledger:
        cohorts[request["stop"] or "unknown"].append(request)
    groups = {}
    for stop, requests in cohorts.items():
        n_later = sum(row["predictions"] - 1 for row in requests)
        stages = totals(requests)
        groups[stop] = dict(requests=len(requests), predictions=n_later + len(requests),
                            prices={phase: price(stage, n_later if phase == "later" else len(requests),
                                                 requests, phase)
                                    for phase, stage in stages.items()})
    return groups


def stop_metrics(groups):
    metrics = suite_metrics({f"mixed_warm_{stop}": result for stop, result in groups.items()})
    for stop, result in groups.items():
        for phase, row in result["prices"].items():
            prefix = f"mixed_warm_{stop}_{phase}"
            metrics[f"{prefix}_positions"] = row["positions"]
            metrics[f"{prefix}_expert_hits"] = row["totals"]["expert_hits"]
            metrics[f"{prefix}_sd_MB_per_position"] = row["totals"]["sd_B"] / row["positions"] / 1e6
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", help="JSON file with a cases array, or - for stdin")
    parser.add_argument("--source-label", help="provenance for a streamed input")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("q8", "mixed", "q4", "q4-head"), default="mixed")
    parser.add_argument("--cart-mib", type=int, default=48)
    parser.add_argument("--head-mib", type=int, default=0)
    parser.add_argument("--prompt-tile", type=int, default=32)
    parser.add_argument("--cache-policy", choices=("lru", "frequent", "frequent-rows"), default="lru")
    parser.add_argument("--final-row-only", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--suite-ledger", type=Path,
                        help="write detailed mixed candidate here and suite summary to --output")
    parser.add_argument("--broad64-step4096", action="store_true",
                        help="require the saved T1 step 4096 workload counts")
    args = parser.parse_args()
    if args.routes == "-":
        if not args.source_label:
            parser.error("--source-label is required for streamed input")
        data = json.load(sys.stdin)
        source = args.source_label
    else:
        file = Path(args.routes).resolve()
        data = json.loads(file.read_text())
        source = str(file)
    cases = data["cases"]
    provenance = {key: data[key] for key in ("checkpoint", "source_job", "saved_zhash", "evaluator_zhash",
                                            "tokenizer_sha256", "panel_sha256", "engine_zhash",
                                            "precision", "context") if key in data}
    if args.broad64_step4096:
        counts = (len(cases), sum(len(case["prompt"]) for case in cases),
                  sum(len(case["predictions"]) for case in cases))
        if counts != (64, 1648, 1666):
            raise ValueError(f"unexpected T1 step 4096 workload: {counts}")
        if (data["checkpoint"]["step"], data["source_job"], data["context"], data["precision"],
                data["tokenizer_sha256"]) != (4096, 1111, CAPACITY, "bf16", PYRA_ZHASH):
            raise ValueError("unexpected T1 checkpoint, evaluator, tokenizer or context")
    if args.suite_ledger:
        suite = {}
        c128_suite = {}
        stops = {}
        c128_cases = console_prefix(cases)
        for name, options in SCENARIOS.items():
            result = replay(cases, **options, traffic_only_beyond_cap=True)
            if name == "mixed-warm":
                write_result(args.suite_ledger, dict(source=source, source_identity=provenance, **result))
                stops = stop_breakdown(result["requests"])
            del result["requests"]
            suite[name] = result
            if result["cohort"]["beyond_c128"]:
                c128_result = replay(c128_cases, **options)
                del c128_result["requests"]
                c128_suite[name] = c128_result
        write_result(args.output, dict(schema="t1-traffic-v1", source=source, scenarios=suite,
                                       source_identity=provenance, c128_scenarios=c128_suite,
                                       mixed_warm_stops=stops,
                                       metrics=suite_metrics(suite) | stop_metrics(stops)))
        return
    result = replay(cases, kind=args.kind, cart_mib=args.cart_mib, head_mib=args.head_mib,
                    tile=args.prompt_tile, cache_policy=args.cache_policy, final_row_only=args.final_row_only)
    result["source"] = source
    result["source_identity"] = provenance
    if args.summary_only:
        del result["requests"]
    write_result(args.output, result)


if __name__ == "__main__":
    main()
