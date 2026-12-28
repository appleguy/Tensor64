"""Rank FP16 c128 buffer plans against the saved range and packet controls."""

from itertools import product
from math import ceil
from statistics import mean

from . import buffer_search as leases
from .q8_packet_head import BANDS as HEAD_BANDS, BYTES as HEAD_BAND
from .tinybrain_v6 import CONSOLE_CONTEXT, KV_BYTES_PER_POSITION, LAYERS, LINKED_CONTEXT, MIB, dense_cart_placement
from .v6_discovery import inputs as transport_inputs
from .v6_schedule import MS, PI_PAGE_BYTES, Service
from .v6_window import BAND, TICKS, attention, fragments, window

STRICT = 7597480
TABLE = 625
STAGE_SLOTS = (2, 3, 4)
TILES = (32, 64, 128)
ALIGN = 4096
# Retain both aligned stage slots in the base; only charge incremental live bytes.
ORIGINAL_STAGE = 2 * 53248
PROMPT_RECLAIM = 31 * 22560
PROMPT_ARENA = (PROMPT_RECLAIM // ALIGN - 1) * ALIGN
PROFILES = ("resident1", "resident6")


def read(path):
    import json
    return json.loads(path.read_text())


def inputs(directory):
    old = transport_inputs(directory.parent)
    # Only unconditional fixed-eight endpoints are required by this study.
    old["media"] = {k: old["media"]["r"][k]["8"] for k in PROFILES}
    depth = read(directory / "search/depth/search.json")
    spare = depth["results"]["fixed"]["ram"]["spare"]
    base_bytes = 8*MIB - spare - (LINKED_CONTEXT-CONSOLE_CONTEXT)*KV_BYTES_PER_POSITION
    head_dir = directory.parent / "projection-issue-20261227/full/fixed/measured"
    head_score = read(head_dir / "score.json")
    head_raw = read(head_dir / "comparison.json")
    packet = [row for row in head_raw["cases"] if row["mode"] == "p" and row["ok"]]
    if len(packet) != 2 or not head_raw["timing_usable"]:
        raise ValueError("need both measured P mirrors")
    controls = read(directory / "token/coupled/result.json")["results"]
    return {
        "transport": old["transport"], "services": old["services"], "media": old["media"],
        "head": {
            "wall_ms": head_score["metrics"]["p_ms"],
            "first_wait_count": [c["bands"][0]["parts"][0]["wait"] for c in packet],
            "post_consumer_wait": [[sum(
                max(0, p["join_hi"] - max(p["join_lo"], c["bands"][i-1]["compute_hi"]))
                for p in band["parts"]
            ) if i else 0 for i, band in enumerate(c["bands"])] for c in packet],
        },
        "base_bytes": base_bytes,
        "expert_bridge": {k: control["plans"]["warm"]["gain_ms"] for k, control in controls.items()},
    }


def align(value):
    return ceil(value / ALIGN)*ALIGN


def align_page(value):
    return (value + PI_PAGE_BYTES - 1)//PI_PAGE_BYTES * PI_PAGE_BYTES


def attention_options(data, layer, profiles, slot_grid=STAGE_SLOTS, tile_grid=TILES):
    variants = {}
    for tile, slots, longer in product(tile_grid, slot_grid, (False, True)):
        pieces = list(fragments(layer, tile_rows=tile))
        # These positions depend only on the immutable attention geometry.
        names = [name for name, _ in pieces]
        prefix = [n for n in names if n.startswith("qkv.")]
        suffix = [n for n in names if n.startswith("out.")]
        selections = {
            "none": [],
            "qkv_early": prefix[:max(1, 4*64//tile)],
            "qkv_late": prefix[-max(1, 4*64//tile):],
            "out_early": suffix[:max(1, 4*64//tile)],
            "out_late": suffix[-max(1, 4*64//tile):],
            "qkv": prefix,
            "out": suffix,
        }
        for label, pinned in selections.items():
            candidates = []
            for name, sd in profiles.items():
                body = attention(layer, data["transport"][name], slots=slots, tile_rows=tile,
                                 pinned=pinned, longer_first=longer, host_qk=True)
                phases = [window(sd, body, 8, stress, endpoints=data["media"][name])
                          for stress in TICKS]
                candidates.append({
                    "profile": name, "body": body["count"],
                    "windows": {stress: {k: p[k] for k in ("count", "late", "drain", "slack")}
                                for stress, p in zip(TICKS, phases, strict=True)},
                })
            size = tile * BAND//64
            item = dict(
                layer=layer, slots=slots, tile_rows=tile, longer_first=longer,
                pinned=pinned, pinned_bytes=align(size*len(pinned)),
                transient_bytes=max(0, slots*align(size)-ORIGINAL_STAGE),
                pi_bytes=(len(names)-len(pinned))*size, prices=candidates,
            )
            key = f"L{layer}:{tile}x{slots}:{int(longer)}:{label}"
            variants[key] = item
    return variants


def phases_cost(row):
    # Keep nominal and two stress clocks explicit and rank by their mean.
    return round(mean(p["count"] for b in row["prices"] for p in b["windows"].values()))


def witness(data, layer, row):
    """Layer-local Count; raw media and CPU/PI calendars start after publication."""
    name = "resident1"
    sd = next(Service(**s) for s in data["services"] if s["name"] == name)
    body = attention(layer, data["transport"][name], slots=row["slots"],
                     tile_rows=row["tile_rows"], pinned=row["pinned"],
                     longer_first=row["longer_first"], host_qk=True)
    return dict(layer=layer, body=body, early_sd=window(
        sd, body, 8, "nominal", endpoints=data["media"][name]))


def solve(data):
    profiles = {r["name"]: Service(**r) for r in data["services"]}
    layer_menus = [attention_options(data, i, profiles) for i in range(LAYERS)]
    baseline = [menu[f"L{i}:64x2:0:none"] for i, menu in enumerate(layer_menus)]
    menus = []
    finish = LAYERS + 3
    for i, choices in enumerate(layer_menus):
        menus.append([
            leases.Option(k, phases_cost(r), tuple(
                claim for claim in (
                    leases.Lease("ram", 0, finish, r["pinned_bytes"]),
                    leases.Lease("ram", i+1, i+2, r["transient_bytes"]),
                ) if claim.units
            )) for k, r in choices.items()
        ])
    bridge = data["expert_bridge"]
    # Reuse the already priced warm-only, two-slot bridge. All post layouts
    # and observed HEAD rules stay unchanged; no extra expert slot credit.
    bridge_gain = round(mean(bridge.values()) / MS)
    menus.append([leases.Option("range_control", bridge_gain),
                  leases.Option("warm_rank_bridge", 0)])
    # Charge only wait that lies after the outgoing consumer. Fixed
    # arithmetic and downstream poll positions remain at their donor values.
    head_pins = {"packet_P": [], "packet_P_first_resident": [0]}
    head_savings = {"packet_P": 0, "packet_P_first_resident":
                    max(0, min(data["head"]["first_wait_count"]) - 256)}
    for bands in (4, 6, 8, 16, 24, 30):
        key = f"packet_P_suffix_{bands}"
        head_pins[key] = list(range(HEAD_BANDS-bands, HEAD_BANDS))
        head_savings[key] = max(0, min(sum(w[-bands:]) for w in data["head"]["post_consumer_wait"])
                                - 256*bands)
    max_gain = max(head_savings.values())
    menus.append([leases.Option(key, max_gain-head_savings[key],
                  (leases.Lease("ram", 0, finish, align(len(bands)*HEAD_BAND)),) if bands else ())
                  for key, bands in head_pins.items()])
    strict_room = STRICT - data["base_bytes"] - TABLE
    assert strict_room >= 0

    equal_pi = sum(b["pi_bytes"] for b in baseline)
    reports = []
    budget_rows = (("existing", 0), ("one_mib", MIB), ("strict", strict_room),
                   ("recovered", 3*MIB), ("physical", 8*MIB-data["base_bytes"]-TABLE))
    cases = [(label, room, scope) for label, room in budget_rows
             for scope in (("joint", "attention", "suffix") if label in ("recovered", "strict") else ("joint",))]
    cases += [("strict", strict_room, "same_tiles_two_slots"),
              ("strict", strict_room, "same_tiles_three_slots"),
              ("recovered", 3*MIB, "suffix_unchanged_body"),
              ("strict", strict_room, "decode_prompt_arena")]
    for label, room, scope in cases:
        allowed = menus
        arena = scope == "decode_prompt_arena"
        if scope == "attention":
            allowed = [*menus[:-1], menus[-1][:1]]
        if scope == "suffix":
            allowed = [[o for o in menu if o.name.endswith(":none")] for menu in menus[:LAYERS]]
            allowed += [menus[-2], [o for o in menus[-1] if "first" not in o.name]]
        if scope == "suffix_unchanged_body":
            allowed = [[o for o in menu if o.name.endswith(":64x2:0:none")] for menu in menus[:LAYERS]]
            allowed += [menus[-2], [o for o in menus[-1] if "first" not in o.name]]
        if scope.startswith("same_tiles"):
            slots = (2,) if scope.endswith("two_slots") else (2,3)
            allowed = [[o for o in menu if any(f":64x{n}:" in o.name for n in slots)]
                       for menu in menus[:LAYERS]] + menus[LAYERS:]
        if arena:
            allowed = [[leases.Option(o.name, o.cost, tuple(
                leases.Lease("prompt", l.begin, l.end, l.units) if l.begin else l
                for l in o.leases)) for o in menu if ":64x" in o.name]
                for menu in menus[:LAYERS]] + menus[LAYERS:]
        limits = {"ram": room, "prompt": PROMPT_ARENA} if arena else {"ram": room}
        choice = leases.optimize(allowed, limits)
        names = [o.name for o in choice.choices]
        rows = [menu[n] for menu, n in zip(layer_menus, names[:LAYERS], strict=True)]
        saves = {}
        for j, profile in enumerate(profiles):
            saves[profile] = {}
            for stress in TICKS:
                before, after = [sum(r["prices"][j]["windows"][stress]["count"] for r in rr)
                                 for rr in (baseline, rows)]
                saves[profile][stress] = (before-after)*MS
        pin = sum(row["pinned_bytes"] for row in rows)
        use_bridge = names[-2] == "warm_rank_bridge"
        head_bands = head_pins[names[-1]]
        head_pin = align(len(head_bands)*HEAD_BAND)
        transient = max(row["transient_bytes"] for row in rows)
        peak = pin + (0 if arena else transient) + head_pin
        cart_base = dense_cart_placement()["head"][0]
        ranges = [(cart_base+i*HEAD_BAND, cart_base+(i+1)*HEAD_BAND) for i in head_bands]
        for layer,row in enumerate(rows):
            ranges.extend((addr,addr+size) for name,pieces in fragments(layer,tile_rows=row["tile_rows"])
                          if name in row["pinned"] for addr,size in pieces)
        packed = []
        for lo,hi in sorted(ranges):
            if packed and packed[-1][1] == lo:
                packed[-1][1] = hi
            else:
                packed.append([lo,hi])
        pages = [address for a,b in packed
                 for address in range(align_page(a), (b//PI_PAGE_BYTES)*PI_PAGE_BYTES, PI_PAGE_BYTES)]
        warm_bytes = len(head_bands)*HEAD_BAND + equal_pi-sum(r["pi_bytes"] for r in rows)
        # Independent first-token service prices. A physically streamed
        # boot source may overlap these, but no overlap is credited here.
        cold = dict(payload_bytes=warm_bytes,
                    pi_serial_ms=warm_bytes / 51500,
                    sd_then_pi_serial_ms=warm_bytes / 22724.3388820412 + warm_bytes / 51500,
                    repurposed_cart_fill_bytes=len(pages)*PI_PAGE_BYTES,
                    repurposed_cart_sd_ms=len(pages)*PI_PAGE_BYTES / 22724.3388820412)
        reports.append(dict(
            cap=label, scope=scope, room=room, peak=peak, permanent_body_pin_bytes=pin,
            removable_pi_bytes=equal_pi-sum(r["pi_bytes"] for r in rows),
            body_gain_ms=saves, layout=names, layers=rows, states=choice.transitions,
            remaining_bytes=room-peak,
            prompt_decode_bytes=transient if arena else 0,
            head_pin_bytes=head_pin, head_bands=head_bands,
            head_increment_ms=head_savings[names[-1]]*MS,
            released_cart_intervals=packed, aligned_cart_page_addresses=pages,
            cold_fill=cold,
            layer10_witness=witness(data, 10, rows[10]),
            bridge_increment_ms={k: gain*use_bridge for k,gain in bridge.items()},
        ))
    decode_head_bytes = 6 * HEAD_BAND
    prompt = dict(offered_bytes=PROMPT_RECLAIM, guaranteed_aligned_bytes=PROMPT_ARENA,
                  head_suffix_bands=head_pins["packet_P_suffix_6"], head_bytes=decode_head_bytes,
                  head_aligned_bytes=align(decode_head_bytes),
                  head_gain_ms=head_savings["packet_P_suffix_6"] * MS,
                  head_refill_pi_serial_ms=decode_head_bytes / 51500,
                  cart_pages_released=0)
    return dict(baseline=baseline, designs=reports, budget_base=data["base_bytes"],
                prompt_reclaim=prompt,
                head=data["head"], expert_bridge=data["expert_bridge"],
                options_per_layer=[len(menu) for menu in layer_menus],
                clock="128-total FP16, fixed eight early descriptors, two archived media profiles, host QK/AV",
                scope="Fixed-four common capacity; causal body replay; expert and head increments from matched separate components.")


def pin_inputs(directory, pages):
    """Bind the historical no-extra-pin control for a disjoint Flux reprice."""
    from . import v6_event_trial as event, v6_lease_routes as legacy
    demand = event.inputs(directory.parent)
    schedule = read(directory / "search/event-cost/schedule.json")
    clock = event.fit(demand["ledger"]["range"], continuous=True)
    qualified = [event.idle.prices(d, "phase")[0] for d in demand["donors"]]
    for service in qualified:
        if clock.count_per_byte != schedule["coefficient"]["range_"+service.name]:
            raise ValueError("range event clock changed")
    return dict(training=legacy.inputs(directory.parent), pages=sorted(set(pages) | {0}),
                weights=schedule["masks"], demand=demand)


def pin_replay(stream, data):
    """Refit pin count without held prompt; rescore exact post/demand ring phase."""
    from functools import cache
    from . import v6_event_trial as event, v6_horizon as horizon
    from . import v6_lease_routes as legacy, v6_prefix_depth as depth
    from .v6_schedule import BUNDLE, PAGE, SECTOR, TOP

    model, _ = horizon.setup(stream, data["training"])
    demand = data["demand"]
    clock = event.fit(demand["ledger"]["range"], continuous=True)
    services = [event.idle.prices(d, "phase")[0] for d in demand["donors"]]

    @cache
    def price(profile, d, split):
        spec = event.task(d, data["weights"][event.index(d)], "range", split)
        r = event.simulate(services[profile], timing=clock, **spec)
        if r["jobs"] != 40 - sum(d):
            raise ValueError("range replay lost demand jobs")
        return r["ticks"]

    out = {str(n): dict(routes=[], expert_count=[[], []], sd_bytes=0, pins=[]) for n in data["pages"]}
    for fold, seq in enumerate(model.prompts):
        tables = legacy.fit(model.prompts, fold, data["training"]["weights"])
        for n in data["pages"]:
            row = out[str(n)]
            pins = tables.programs.order[:legacy.PINS+n]
            if len(pins) != legacy.PINS+n:
                raise ValueError("not enough independent candidate pins")
            row["pins"].append(pins)
            warmth = [[0]*horizon.KEYS for _ in range(LAYERS)]
            for i, key in pins:
                if key % 2 or warmth[i][key//2]:
                    raise ValueError("invalid permanent layout")
                warmth[i][key//2] = 1
            ring = 0
            for j, (order, token) in enumerate(zip(tables.causal(seq), seq[1:], strict=True)):
                p = depth.plan(order, warmth, token.layers, depth.CAP)
                prior = out["0"]["routes"][len(row["routes"])] if n else None
                r = [fold, j+1]
                postwrap = 0
                for d in p["codes"]:
                    postwrap += int(ring % 64 + 8 > 64)
                    ring += 8
                    r.append([*d, ring % 64])
                    ring += 40 - sum(d)
                row["routes"].append(r)
                row["sd_bytes"] += (LAYERS*TOP*BUNDLE + PAGE*(LAYERS*8-sum(map(sum,p["codes"]))))*SECTOR
                states, = event.idle.states({"routes": [r]})
                if n == 0 and r != demand["routes"][len(row["routes"])-1]:
                    raise ValueError("extra-pins control altered original route or ring cursor")
                if prior is not None and prior[:2] != r[:2]:
                    raise ValueError("route identity changed")
                for k in range(2):
                    total = sum(price(k, d, split) for d, split in states)
                    total += postwrap*model.wrap_cost + depth.extra(p, depth.CAP)
                    row["expert_count"][k].append(total)
    result = {}
    for n,row in out.items():
        count = len(row["routes"])
        if count != 535:
            raise ValueError("saved route archive incomplete")
        result[n] = dict(positions=count, sd_bytes=row["sd_bytes"],
                         sd_saved_per_token=(out["0"]["sd_bytes"]-row["sd_bytes"])/count,
                         gain_ms={
                             s.name: mean(a-b for a,b in zip(out["0"]["expert_count"][i],
                                                           row["expert_count"][i], strict=True))*MS
                             for i,s in enumerate(services)
                         }, pins=row["pins"])
    return result

# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d · trial-dlq.12.45.20.2
