"""Fixed warm V6 projection for offline replay of an admitted position."""
import json
from itertools import groupby
import linked_pages_v8 as pages
from pathlib import Path
from dataclasses import replace
from codesign.event_sim.icache_placement import replace_activation_count
from codesign.tick_e2e import joint_horizon, joint_ring, whole_policy, whole_token
from codesign.tick_e2e.inventory import Quantity
from token_complete import Complete
from token_inputs import TokenInputs
from token_mixed import calibrated, price


def _score_slices(wave, span):
    """The linked score array resets at each ordered maximum, not each PI join."""
    base, limit = span
    cursor, first = base, 0
    slices, pending = {}, []
    final = None
    for index, request in enumerate(wave.requests):
        use, = request.consumers
        meta = wave.model.bindings[use]
        rows = meta["rows"]
        end = cursor + rows * 4
        if (type(rows) is not int or rows <= 0 or meta["first"] != first or
                request.band.row != first or end > limit or use in slices):
            raise ValueError("invalid linked head score extent")
        pending.append((use, cursor, end))
        cursor, first = end, first + rows
        last = index + 1 == len(wave.requests)
        if meta["ordered_reduce"] != (cursor == limit or last):
            raise ValueError("score reduction differs from the linked head")
        if not meta["ordered_reduce"]:
            continue
        if cursor < limit:
            # tb_pk_head_finish consumes the partial block after packet release.
            final = "head.final_scan"
        for writer, lo, hi in pending:
            slices[writer] = (lo, hi, final or use)
        pending.clear()
        cursor = base
    return slices, final


def _matrix_slices(wave, output, description):
    """Bind the admitted rank's own destination, independent of expert issue order."""
    reader, = output.users
    results = {}
    end = output.lo
    for request in wave.requests:
        b = request.band
        if b.role in ("gate", "up"):
            continue
        use, = request.consumers
        spec = (description["expert_layers"][b.layer]["roles"][b.role] if b.role == "down"
                else description["attention"][b.layer][b.role])
        start = output.lo + b.row * 4
        if start != end or use in results:
            raise ValueError("missing or overlapping matrix result slice")
        end = start + spec["rows"] * 4
        results[use] = (start, end, reader)
    if end != output.hi:
        raise ValueError("matrix results disagree with linked output extent")
    return results


def _activation_service(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate activation service key " + key)
            result[key] = value
        return result

    return json.loads(path.read_text(), object_pairs_hook=unique)


def _matched_activation(service, calibration, routes, rom, names):
    """Bind physical OP6 totals before distributing them across scheduler events."""
    reference, candidate = service["reference_rom"], service["candidate_rom"]
    expected = dict(schema="tick-activation-cpu-v1", evidence="physical_matched_activation",
                    workload=calibration["workload"], image=calibration["image"],
                    position=calibration["position"], calibration_source=calibration["source"],
                    cut="OP6.outside_reader",
                    routes=[list(routes[layer]["ids"]) for layer in range(len(routes))])
    if (any(service.get(k) != v for k, v in expected.items())
            or reference == candidate or reference != calibration.get("reference_rom")
            or rom not in (reference, candidate)):
        raise ValueError("activation service does not match the admitted link and cut")
    baseline = service["reference_ticks"]
    changed = service["candidate_ticks"]
    if type(baseline) is not int or baseline != calibration["activation"] or baseline <= 0:
        raise ValueError("activation service does not match the calibrated reference Count")
    if type(changed) is not int or changed <= 0:
        raise ValueError("invalid candidate activation Count")
    leaves = service.get("events", {})
    if not isinstance(leaves, dict) or not leaves.keys() <= names:
        raise ValueError("unknown activation leaf")
    observed = {}
    workload = calibration["source"]
    for name, counts in leaves.items():
        if not isinstance(counts, dict) or counts.keys() != {"reference", "candidate"}:
            raise ValueError("activation leaf needs both measured Counts")
        measured = {(workload, reference): counts["reference"],
                    (workload, candidate): counts["candidate"]}
        observed[name] = replace_activation_count(
            {"activation": counts["reference"]}, workload=workload,
            reference_link=reference, candidate_link=rom, measured=measured)["activation"]
        if type(counts["candidate"]) is not int or counts["candidate"] < 0:
            raise ValueError("invalid candidate leaf Count")
    total = changed if rom == candidate else baseline
    if leaves:
        residuals = (baseline - sum(row["reference"] for row in leaves.values()),
                     changed - sum(row["candidate"] for row in leaves.values()))
        if min(residuals) < 0 or (leaves.keys() == names and any(residuals)):
            raise ValueError("activation leaf Counts do not conserve the paired totals")
        return residuals[rom == candidate], observed
    return total, observed


def _cut_prices(t, calibration, workload=None, *, activation_service=None, rom=None):
    """Partition exclusive OP wall once across the admitted decode."""
    if (calibration is None or calibration.get("workload") != workload
            or activation_service is not None and workload is None):
        if activation_service is not None:
            raise ValueError("activation service requires matching cut calibration")
        return {}
    if (calibration["position"] != t.route[0]["position"]
            or calibration["image"] != t.doc["image"]):
        if activation_service is not None:
            raise ValueError("activation service requires matching cut position and image")
        return {}
    layers = t.doc["layers"]
    count = layers * t.doc["top_k"]
    if (layers, count) != (calibration["layers"], calibration["batches"]):
        raise ValueError("different cut calibration population")
    resident, rolling = [], []
    for layer in range(layers):
        for expert in sorted(t.route[layer]["ids"]):
            batch = resident if expert in t.fixed[layer] else rolling
            batch.append(f"L{layer}.E{expert}.activate")

    prices = {}
    def allocate(names, ticks, bucket):
        if not names:
            return
        q, r = divmod(ticks, len(names))
        for i, name in enumerate(names):
            prices[name] = Quantity(q + int(i < r), "cp0_tick", "aggregate_proration",
                                    calibration["source"] + " " + bucket)
    total = calibration["activation"]
    if any(type(x) is not int or x <= 0 for x in (total, calibration["combine"])):
        raise ValueError("invalid exclusive wall")
    if activation_service is not None:
        total, observed = _matched_activation(
            activation_service, calibration, t.route, rom, set(resident + rolling))
        for name, ticks in observed.items():
            prices[name] = Quantity(ticks, "cp0_tick", "physical_matched_activation",
                                    calibration["source"])
        resident = [name for name in resident if name not in observed]
        rolling = [name for name in rolling if name not in observed]
    remaining = len(resident) + len(rolling)
    # Round the resident share once. Allocate every remaining tick to misses.
    share = (total * len(resident) + remaining//2) // remaining if remaining else 0
    allocate(resident, share, "activation")
    allocate(rolling, total-share, "activation")
    allocate([f"mix{i}" for i in range(layers)], calibration["combine"], "combine")
    if len(prices) != count + layers:
        raise ValueError("duplicate or missing expert cut")
    return prices


def _rolling_cut(plan, op, cost):
    """LIST posts and SD may run ahead, the first down READY may not."""
    ts = plan.transfers
    b = ts[0].band
    i = next((i for i, tx in enumerate(ts) if tx.band.role == "down"), len(ts))
    if (not 0 < i < len(ts) or any(
            (tx.band.layer, tx.band.expert) != (b.layer, b.expert)
            or (tx.band.role not in ("gate", "up") if j < i else tx.band.role != "down")
            for j, tx in enumerate(ts))):
        raise ValueError("invalid rolling transform order")
    return op, whole_token.Interior(ts[i-1].events["ram_release"], ts[i].events["sd_ready"], cost)


def _expert_inputs(wave, base, limit, description, activate):
    """The gate and up matrices interleave packets but occupy separate float arrays."""
    layer = wave.requests[0].band.layer
    shapes = description["expert_layers"][layer]["roles"]
    width = shapes["down"]["cols"] * 4
    if width <= 0 or base < 0 or base + 2 * width > limit:
        raise ValueError("expert activations exceed the linked pair")
    starts = {"gate": base, "up": base + width}
    filled = dict.fromkeys(starts, 0)
    results = {}
    for request in wave.requests:
        band = request.band
        role = band.role
        if role == "down":
            break
        if role not in starts or band.row * 4 != filled[role]:
            raise ValueError("invalid expert input slice order")
        use, = request.consumers
        lo = starts[role] + filled[role]
        filled[role] += shapes[role]["rows"] * 4
        result = (lo, starts[role] + filled[role], activate)
        if role == "up":
            # exec_down overwrites up. project_matrix packs it on first use.
            result += ((layer, "down", band.expert),)
        results[use] = result
    if any(n != width for n in filled.values()):
        raise ValueError("incomplete expert activation inputs")
    return results


def _price_tail(wave, slices, final, calibration):
    """Move the last scan out of the inclusive head price without double charging.

    head_pi_v8.calibrate distributed all head.wall - head.reader over rows.
    TBDS separates scan wall but not individual scans. Estimate the partial
    scan by score count, retaining the full scans inside their projections.
    """
    total = sum(hi-lo for lo, hi, _ in slices.values())
    tail = sum(hi-lo for lo, hi, target in slices.values() if target == final)
    samples = calibration["ticks"]
    if not samples or not 0 < tail <= total == calibration["scores_per_decision"] * 4:
        raise ValueError("incompatible head calibration")
    ticks = round(sum(samples) * tail / (len(samples) * total))
    prices = dict(wave.model.event_prices)
    last, = wave.requests[-1].consumers
    previous = prices[last]
    if not 0 < ticks < previous.value:
        raise ValueError("final scan exceeds inclusive head price")
    prices[last] = replace(previous, value=previous.value - ticks,
                           source=previous.source + " less estimated final scan")
    cost = Quantity(ticks, "cp0_tick", "aggregate_proration", calibration["source"])
    return (replace(wave, model=replace(wave.model, event_prices=prices)),
            whole_token.Service(cost, ("cpu", "rsp", "sp_dma")))


def _activation(nm, band, page, width, abi, spans):
    """Warm decode has one input at index zero. Preserve repeated slab DMAs."""
    gate = band.role in ("gate", "up")
    symbol = "packed_gate_input" if gate else "projection_input"
    lo, limit = nm[symbol]
    prefix = page.upper() + "_ACTIVATION_"
    dst, size = abi[prefix + "ADDR"], abi[prefix + "BYTES"]
    count, rest = divmod(width, 256)
    hi = lo + count * size
    # The CPU also writes format, columns and scales beyond the SP code
    # plane. Protect the linked object, but charge only actual DMA slices.
    stride = abi["INPUT_VECTOR_BYTES"]
    if (lo & 15 or rest or count < 1 or stride & 15 or hi > lo + stride or
            lo + stride > limit or (limit - lo) % stride or
            (dst, dst + size) != spans["activation"]):
        raise ValueError("activation exceeds linked input or DMEM plane")
    # Q and K share a preparation, as do every gate/up visit in this layer.
    category = "ffn" if gate else "qk" if band.role in ("q", "k") else band.role
    group = (band.layer, category, band.expert if band.role == "down" else None)
    dma = tuple((lo + i * size, dst, size) for i in range(count))
    # prepare_q8 writes the full code plane back once. Q4S does the same
    # before each strip. The scalar tiles and Q6 strip flush by slab.
    writeback = ((lo, hi),) if page in ("q4s", "q8") else tuple(
        (source, source + n) for source, _, n in dma)
    return dict(symbol=symbol, dma=dma, dma_bytes=hi-lo, writeback=writeback,
                writeback_at="prepare" if page == "q8" else "project"), (group, lo, lo + stride)


def _payload(t, plan, tx, visits, catalog, abi, *, q6_down=False):
    """Addresses are CPU KSEG0, SP offsets include the IMEM bit."""
    b = tx.band
    role = b.role
    if role == "down":
        role = "down_q4" if t.doc["expert_layers"][b.layer]["group"] == "Q4" else "down_q6"
    q6_down = q6_down and role == "down_q6"
    if q6_down and b.valid_bytes != 26880:
        raise ValueError("Q6D payload has the wrong valid byte count")
    landing, = (r for r in plan.reservations if r.id == tx.ram)
    shape, = (x for x in t.shapes.values()
              if (x["valid"], x["backing"]) == (b.valid_bytes, b.pi_bytes))
    rows = []
    scratch = None
    for v in visits:
        k = v["id"]
        if role == "down_q6" and k != ("strip" if q6_down else "q6"):
            raise ValueError("code page does not match Q6 down selection")
        if v["role"] != role or t.back[k] != v["backing"]:
            raise ValueError("visit does not match linked packet")
        page = catalog[k]
        width = 832 if k == "head" else (512 if b.role == "down" else 768)
        spans = pages.dmem(k, width, q6_down=q6_down)
        code = (t.back[k], 4096 + page["address"], page["size"]) if v["load"] else None
        const = tiles = scales = None
        if v["constants"]:
            symbol = "q4_constants" if k in ("q4", "q4s") else "q6_constants"
            const = (t.nm[symbol][0], spans["constants"][0], v["constants"])
        destination = activation = None
        if v["op"] == "project":
            from return_scratch_v6 import returns
            if scratch is not None:
                raise ValueError("multiple projects in one packed use")
            destination = returns(t.nm, k, width, shape, abi, q6_down=q6_down)
            activation, fixed_input = _activation(t.nm, b, k, width, abi, spans)
            scratch = destination["maintained"]
            from packet_scales_v6 import packet_scales
            tiles, scales = packet_scales(landing, k, width, shape, spans, abi)
        rows.append(dict(page=k, op=v["op"], dmem=spans, code=code, constants=const,
                         weight_tiles=tiles, scale_source=scales, activation_source=activation,
                         return_destination=destination))
    if scratch is None:
        raise ValueError("missing packed project")
    payload = dict(visits=tuple(rows), dma_ticks=None, timing="inclusive",
                   fixed_scratch=scratch, fixed_input=fixed_input)
    if q6_down:
        # One inclusive USE owns these slices through the final ordered fold.
        payload.update(rsp_launches=2, kernel_wall_ticks=None)
    return payload


def packed_accesses(token):
    """Logical RDRAM accesses including repeats, excluding cache and bus effects."""
    totals = {}

    def record(kind, segments):
        bucket = totals.setdefault(kind, {"intervals": 0, "bytes": 0})
        for segment in segments:
            bucket["intervals"] += 1
            bucket["bytes"] += segment[-1]

    for bundle in token.sp_dma.values():
        for visit in bundle["visits"]:
            for key in ("code", "constants"):
                if visit[key] is not None:
                    record("sp_" + key, (visit[key],))
            if visit["op"] == "project":
                record("sp_weights", visit["weight_tiles"])
                record("sp_activation", visit["activation_source"]["dma"])
                record("sp_return", visit["return_destination"]["dma"])
                record("cpu_return", visit["return_destination"]["cpu_reads"])
                record("cpu_scale", visit["scale_source"]["cpu_reads"])
            elif visit["op"] == "scan":
                record("sp_scores", (visit["score_source"]["dma"],))
    return totals


def cut_coverage(token):
    """Separate actual unpriced retirement from joins and inclusive operator charges."""
    events = {event.id: event for event in token.model.graph.events}
    prices = token.model.event_prices
    waves = {name: str(i) for i, (name, _, _) in enumerate(token.streams)}
    # Only the wave joins generated by whole_token.join have no guest service.
    joins = tuple(f"token.{i}.drain" for i in waves.values())
    consumers = {}
    scans = {}
    for key, event in events.items():
        if key not in prices:
            continue
        if event.operation in ("project_and_fold", "expert.project_and_fold_proxy"):
            consumers.setdefault(key.partition("/")[0], []).append(key)
        elif event.operation == "head.final_scan":
            scans[event.source] = key
    included = {}
    for key in token.markers:
        event = events[key]
        owners = tuple(consumers.get(waves.get(event.source), ()))
        if not owners:
            continue
        # HALF keeps the whole outside-reader envelope. Repriced Q4 calls do not.
        if event.operation.startswith("drain.down.") and all(
                prices[k].source.startswith("TBRF first decode aggregate operator")
                and "rsp_launches" not in token.sp_dma.get(k, {}) for k in owners):
            included[key] = owners
        # _price_tail subtracts the final scan from the inclusive head population.
        elif event.operation in ("drain.head", "terminal") and event.source in scans:
            included[key] = (*owners, scans[event.source])
    return whole_token.classify_cuts(token, (*token.markers, *joins),
                                     ordering=joins, covered_by=included)


def _measured_cpu_rom(config, spec, bundle, document, decision, search, session):
    """A seed ROM can be reused after re-placement. Require the actual exported program."""
    import plan_measurements as measured
    tables = json.loads((config.parent / spec["measurements"]).read_text())
    context = measured.context(Path(decision["linked"]),
                               dict(position=search["position"],
                                    sd_profile=session["selected"].get("sd_receive", "ordinary")),
                               document["observe"], document.get("split_cache", False))
    plan = measured.exported_plan({name: bundle.parent / file
                                   for name, file in document["inputs"].items()})
    matches = {row["rom"] for table in tables if table["context"] == context
               for row in table["programs"] if row["plan"] == plan}
    if len(matches) != 1 or document.get("reference_rom") not in matches:
        raise ValueError("attention CPU services need the measured link and exported plan")
    return matches.pop()


def _cpu_cut_prices(services, rom, image, position, layers):
    """Accept only emulated cuts bound to the requested fixed-control workload."""
    if services is None:
        return {}
    if (services["schema"], services["evidence"], services["rom_zhash"],
            services["image"], services["position"], services["layers"]) != (
                "tick-attention-cpu-v1", "ares_emulated_cpu", rom, image, position, layers):
        raise ValueError("attention CPU service capture differs from the linked workload")
    expected = [f"{role}{layer}" for layer in range(layers) for role in ("attend", "residual")]
    events = services["events"]
    if events.keys() != set(expected):
        raise ValueError("incomplete or foreign attention CPU cuts")
    last, end = services["phase_master"]
    if type(last) is not int or type(end) is not int or last < 0 or last >= end:
        raise ValueError("invalid CPU service phase")
    prices = {}
    for name in expected:
        row = events[name]
        lo, hi = row["master"]
        ticks = row["ticks"]
        if (type(ticks) is not int or ticks <= 0 or type(lo) is not int or
                type(hi) is not int or not last <= lo < hi <= end or
                row["pi_overlap_master"] != 0 or ticks != hi//4 - lo//4):
            raise ValueError(f"invalid attention CPU bracket {name}")
        last = hi
        prices[name] = Quantity(ticks, "cp0_tick", "ares_emulated_cpu",
                                services["rom_zhash"], calibration_domain="emulator_only")
    return prices


def _expert_services(token, after, receipt, groups):
    """Place exclusive expert CPU calls on the existing control-flow edges.

    The activation stays inside rolling streams. Prep precedes the first
    down READY, leaving the SD command free to run during activation.
    HALF down costs already include both preparation and drain.
    """
    data = receipt["expert_cpu"]
    identity = ("rom_zhash", "elf_zhash", "image", "position", "layers",
                "evidence", "phase_master")
    if (data["schema"] != "tick-expert-cpu-v1" or data["parent_schema"] != receipt["schema"]
            or any(data[k] != receipt[k] for k in identity)):
        raise ValueError("expert CPU capture differs from retirement capture")
    remaining = dict(data["events"])
    intervals = [row["master"] for key in ("events", "parent_events")
                 for row in receipt[key].values()]
    start, end = receipt["phase_master"]
    previous_end = start

    def service(op, cut, packets):
        nonlocal previous_end
        row = remaining.pop(op, None)
        if not row or (row["operation"], row["cut"], row["wave_index"], row["wave"],
                       row["layer"], row["wave_expert"], row["expert"]) != (
                op, cut, i, name, b.layer, b.expert, None if cut == "shared_gate_prepare" else b.expert):
            raise ValueError(f"unmatched expert CPU call {op}")
        lo, hi = row["master"]
        ticks = row["ticks"]
        if (not previous_end <= lo < hi <= end or ticks <= 0 or ticks != hi//4 - lo//4
                or any(lo < stop and begin < hi for begin, stop in intervals)
                or any(row[k] for k in ("parent_overlap_master", "pi_overlap_master",
                                        "sp_dma_overlap_master", "rsp_starts"))):
            raise ValueError(f"overlapping or inconsistent expert CPU service {op}")
        previous_end = hi
        a = row["anchors"]
        first = packets[0]
        source = next(r.address for r in plan.reservations if r.id == first.cart)
        if (len(packets), source+first.band.pi_offset, first.band.pi_bytes) != (
                a["pi_calls"], a["first_pi_cart"], a["first_pi_bytes"]):
            raise ValueError(f"expert CPU transfer mismatch at {op}")
        if cut == "shared_gate_prepare":
            bounds = a["router_last_pi_join_master"], a["first_pi_master"]
        elif cut == "gate_up_drain":
            bounds = a["gate_release_return_master"], a["activation_window_master"][0]
        elif cut == "q4_down_prepare":
            bounds = a["activation_window_master"][1], a["first_pi_master"]
        else:
            bounds = a["down_final_sp_dma_end_master"], a["next_pi_master"]
        if not bounds[0] <= lo < hi <= bounds[1]:
            raise ValueError(f"expert CPU service outside its transfer bounds at {op}")
        return Quantity(ticks, "cp0_tick", "ares_emulated_cpu", data["rom_zhash"],
                        calibration_domain="emulator_only")

    prepared = set()
    for i, (name, plan, _) in enumerate(token.streams):
        transfers = plan.transfers
        b = transfers[0].band
        if b.role not in ("gate", "down"):
            continue
        prev = token.streams[i-1][0]
        stem = f"L{b.layer}.E{b.expert}"
        split = next((j for j, t in enumerate(transfers) if t.band.role == "down"), len(transfers))
        gate, down = transfers[:split], transfers[split:]
        if gate and b.layer not in prepared:
            if token.streams[i-1][1].transfers[-1].band.role != "router":
                raise ValueError("missing router before shared gate preparation")
            op = f"prepare.gate{b.layer}"
            after[prev].append((op, service(op, "shared_gate_prepare", gate)))
            prepared.add(b.layer)
        activation = stem+".activate"
        if gate and down:
            op = "drain."+stem
            cost = service(op, "gate_up_drain", gate)
            after[name].append((op, whole_token.Interior(
                gate[-1].events["ram_release"], activation, cost)))
        if not down or groups[b.layer]["group"] != "Q4":
            continue
        op = "prepare.down."+stem
        cost = service(op, "q4_down_prepare", down)
        if gate:
            after[name].append((op, whole_token.Interior(
                activation, down[0].events["sd_ready"], cost)))
            op = "drain.down."+stem
            # A last-expert drain must precede the layer mix.
            after[name].insert(0, (op, service(op, "q4_down_drain", down)))
        else:
            if after[prev][-1][0] != activation:
                raise ValueError("missing activation before retained down preparation")
            after[prev].append((op, cost))
    if remaining:
        raise ValueError("foreign or already charged expert CPU service")


def _bind_preparations(payloads, expert_groups):
    """Move the write to its own event only when it is outside the project."""
    result = {}
    for key, payload in payloads.items():
        if not isinstance(payload, dict) or "fixed_input" not in payload:
            result[key] = payload
            continue
        (layer, role, expert), _, _ = payload["fixed_input"]
        if role in ("qk", "v", "o"):
            op = f"prepare.{role[0]}{layer}"
        elif expert_groups is not None and role == "ffn":
            op = f"prepare.gate{layer}"
        elif (expert_groups is not None and role == "down"
              and expert_groups[layer]["group"] == "Q4"):
            op = f"prepare.down.L{layer}.E{expert}"
        else:
            result[key] = payload
            continue
        result[key] = dict(payload, input_prepare=op)
    return result


def _bind_retirements(token, receipt, groups=None):
    """Charge measured cuts once, in program order on the captured serial boundaries."""
    rows = receipt["events"]
    parents = receipt["parent_events"]
    after = {name: list(cuts) for name, cuts in token.after.items()}
    unpriced = {k: v["operation"] for k, v in cut_coverage(token).items()
                if v["status"] == "unknown"}
    start, end = receipt["phase_master"]
    seen = set()
    previous = None
    for i, (name, plan, _) in enumerate(token.streams):
        band = plan.transfers[0].band
        if band.role in ("q", "v", "o"):
            # The K matrix shares Q's prepared input. Append the preparation
            # to the preceding cut so the first PI issue depends on it.
            op = f"prepare.{band.role}{band.layer}"
            if previous is None or op not in rows:
                raise ValueError(f"missing CPU preparation at {name}")
            after[previous].append((op, None))
        previous = name
        for j, (op, _) in enumerate(after[name]):
            key = f"token.{i}.after.{j}"
            if unpriced.get(key) == op and (op not in rows or rows[op].get("cut_id") != key
                    or rows[op]["matched_pi_calls"] != len(plan.transfers)):
                raise ValueError(f"missing or mismatched retirement at {key}")
    # Iterate the graph order, independent of the receipt's key order. The
    # earlier attention/residual receipt already priced the parent intervals.
    for i, (name, _, _) in enumerate(token.streams):
        for j, (op, cost) in enumerate(after[name]):
            if op in parents:
                lo, hi = parents[op]["master"]
                if lo < start:
                    raise ValueError(f"CPU overlap before {op}")
                start = hi
                continue
            if op not in rows:
                continue
            row = rows[op]
            lo, hi = row["master"]
            ticks = row["ticks"]
            if (op in seen or cost is not None or
                    type(lo) is not int or type(hi) is not int or
                    not start <= lo < hi <= end or type(ticks) is not int or
                    ticks <= 0 or ticks != hi//4 - lo//4 or row["parent_overlap_master"] or
                    any(row[k] != 0 for k in ("pi_overlap_master", "sp_dma_overlap_master",
                                               "rsp_starts", "pi_issues", "pi_joins"))):
                raise ValueError(f"overlapping or inconsistent CPU service {op}")
            if op.startswith("prepare."):
                first = row["first_pi_master"]
                if type(first) is not int or not hi <= first < end:
                    raise ValueError(f"preparation must precede first PI issue at {op}")
                start = first
            else:
                if unpriced.get(f"token.{i}.after.{j}") != op:
                    raise ValueError(f"no unpriced retirement for {op}")
                start = hi
            seen.add(op)
            after[name][j] = op, Quantity(ticks, "cp0_tick", "ares_emulated_cpu",
                                          receipt["rom_zhash"], calibration_domain="emulator_only")
    if seen != rows.keys():
        raise ValueError("foreign CPU services")
    if "expert_cpu" in receipt:
        _expert_services(token, after, receipt, groups)
    payloads = _bind_preparations(token.sp_dma, groups if "expert_cpu" in receipt else None)
    return whole_token.join(token.streams, after=after, sp_dma=payloads)


def _rebind_retained(t, original, placed):
    """Rebuild owners from prompt rows only, preserving each physical reservation."""
    from collections import Counter
    from joint_placement_v8 import _model, compile_placement
    grant = {k: original[k] for k in ("windows", "exclusions", "address_space", "publication")}
    model = _model(t.doc)
    layout = compile_placement(placed, model, grant)
    previous = compile_placement(original, model, grant)
    if sorted(s.allocation for s in layout.slots) != sorted(s.allocation for s in previous.slots):
        raise ValueError("retention changed guarded slot ranges")
    owners = []
    for layer, (start, end) in enumerate(zip(layout.starts, layout.starts[1:])):
        fan = Counter(e for row in t.routes if row["phase"] == t.inputs.prompt_phase
                      and row["layer"] == layer for e in row["ids"])
        ranked = sorted(fan, key=lambda e: (-fan[e], e))[:end-start]
        slots = [(s.base, s.size) for s in layout.slots[start:end]]
        owners.append(dict(zip(ranked, slots)))
    return owners


def project(config, bundle, *, advance=(), on_wave=None, use_handoffs=True, cpu_services=None,
            retained=None):
    def read(path):
        return json.loads(path.read_text())
    spec = read(config)
    timed, lane = (config.parent/spec[k] for k in ("timed", "lane"))
    document = read(bundle)
    files = document["inputs"]
    policy = read(bundle.parent/files["placement"])
    decision_file = bundle.parent/files["mixed-issue-plan"]
    decision = read(decision_file)
    decision["linked"] = str((decision_file.parent / decision["linked"]).resolve())
    # A fixed relink keeps its schedule but has no fresh search or timing.
    search_path = bundle.parent/"search.json"
    search = (read(search_path) if search_path.exists() else
              document.get("workload_info") or spec["options"])
    session = read(bundle.parent/files["session-plan"])
    program = read(bundle.parent/files["imem-plan"])
    if session["image"] != decision["image"] or session["selected"]["switch"] != "drained":
        raise ValueError("unknown controller transition")
    strip = pages.strip_choice(program)
    q6_down = pages.q6_down_choice(program) == "scheduled"
    variant, digest = pages.q4s_choice(program)
    from joint_payload_v8 import geometry
    from joint_imem_v8 import Binding
    abi = geometry(Binding((), None, variant, digest, strip))
    catalog = {p["id"]: p for p in program["pages"]}
    for name, (size, pc, _, _) in pages.images(strip, variant).items():
        if (catalog[name]["size"], catalog[name]["pc"]) != (size, pc):
            raise ValueError("code catalog differs from linked image for " + name)
    visits = iter((k, tuple(rows)) for k, rows in groupby(program["visits"], lambda v: v["request"]))
    sp_dma = {}
    layout = tuple(map(tuple, decision["layout"]))
    binding = bundle.parent/document["binding"] if "binding" in document else config.parent/spec["binding"]
    inp = TokenInputs.deployed(timed, lane, offsets=None, binding=binding)
    t = Complete(timed, lane, Path(decision["linked"]), inputs=inp, strip=strip, q4s=variant)
    pages.q6_down_choice(program, t.doc)
    if (t.doc["image"] != decision["image"] or t.route[0]["position"] != search["position"]
            or layout not in [x[1] for x in t.spec.layouts]):
        raise ValueError("wrong workload or unlinked layout")
    t.layout = layout
    placed = policy["placement"] if retained is None else retained
    original = read(inp.placement)
    if retained is not None or "prefill_retention" in policy:
        if policy["placement_rule"]["tie"] != "lower_id":
            raise ValueError("unsupported retention tie rule")
        t.fixed = _rebind_retained(t, original, placed)
    elif (placed["packed_image"] != t.doc["image"] or placed["layers"] != original["layers"]
          or [x["payload"] for x in placed["slots"]] != [x["payload"] for x in original["slots"]]):
        raise ValueError("historical prompt does not establish selected owners")
    clocks = calibrated(timed)[1]
    groups = {g["id"]: g for g in policy["groups"]}
    schedule = read(bundle.parent/files["whole-schedule"])
    rolling = schedule.get("rolling_pages")
    if rolling is not None:
        from cart_pages_v6 import page_spans, placement, bind_wave as bind_rolling
        plan = placement(bundle.parent/files["placement"], description=inp.description)
        windows = page_spans(plan,rolling,schedule.get("rolling_domain"))
        for key,g in groups.items():
            if key.endswith(".bypass") and any(
                    g["requests"][i]["cart"] != rolling[page]
                    for i,op,page,_ in g["actions"] if op == "USE"):
                raise ValueError("template and rolling page disagree")
    activation_service = (_activation_service(config.parent / spec["activation_services"])
                          if "activation_services" in spec else None)
    rom = (_measured_cpu_rom(config, spec, bundle, document, decision, search, session)
           if cpu_services is not None or activation_service is not None else None)
    prices = _cut_prices(t, spec.get("cut_calibration"), document.get("workload_info"),
                         activation_service=activation_service, rom=rom)
    retirement = cpu_services is not None and cpu_services["schema"] == "tick-retirement-cpu-v1"
    if cpu_services is not None:
        if retirement and (advance or use_handoffs and schedule.get("matrix_handoffs")):
            raise ValueError("captured preparation order requires drained matrix boundaries")
        parent = (dict(cpu_services, schema="tick-attention-cpu-v1",
                       events=cpu_services["parent_events"]) if retirement else cpu_services)
        prices.update(_cpu_cut_prices(parent, rom, t.doc["image"],
                                      search["position"], t.doc["layers"]))
    streams, after, admission = [], {}, {}
    native_rows = iter((g, i, r) for node in policy["sequence"] if "call" in node
                       for g in (groups[node["call"]],) if g["kind"] == "native"
                       for i, r in enumerate(g["requests"]))
    pending = ()
    first = 0
    for step in t.compose_all():
        w = step.wave
        name = w.model.identity
        b = w.requests[0].band
        owner = None
        native = bool(step.fixed_home)
        if native:
            # The older Complete adapter labels a bounce copy as project_and_fold.
            use, = w.requests[0].consumers
            events = tuple(replace(e, operation="bounce_copy", resources=("cpu",))
                           if e.id == use else e for e in w.model.graph.events)
            w = replace(w, model=replace(w.model, graph=replace(w.model.graph, events=events)))
            if b.role == "router" and step.after:
                admission[b.layer] = name
        else:
            expert = b.role in ("gate", "up", "down")
            if expert:
                owner = admission[b.layer]
                mode = "bypass" if w.ring else b.role
                group = groups[f"experts.{b.layer}.{mode}"]
            else:
                group = groups[f"dense.{b.role}.{max(0,b.layer)}"]
                from dense_cart import bind_wave
                aperture = inp.head_cart if b.role == "head" else inp.attention_cart
                w = bind_wave(w,group["requests"],aperture)
            w = price(w, t.doc["expert_layers"][b.layer]["group"] if expert else None, clocks)
            if w.ring:
                w = replace(w, ring=replace(w.ring, managed=True, close=False, first=first,
                                            depth=session["selected"]["credits"]))
                if rolling is not None:
                    w = bind_rolling(w, windows)
                first += len(w.requests)
        results, final = {}, None
        if b.role == "head":
            results, final = _score_slices(w, t.nm["head_scores"])
            if final and spec.get("selector_calibration"):
                w, scan_service = _price_tail(w, results, final, spec["selector_calibration"])
            else:
                scan_service = None
        elif not native and (b.role in ("q", "k", "v", "o", "down") or w.ring):
            output, = step.publish
            results = _matrix_slices(w, output, t.doc)
        if b.role == "gate":
            if w.ring:
                activate = f"L{b.layer}.E{b.expert}.activate"
                base, limit = t.out["q"], t.nm["tile"][1]
            else:
                pair, = step.publish
                activate, = pair.users
                base, limit = pair.lo, pair.hi
            results.update(_expert_inputs(w, base, limit, t.doc, activate))
        if on_wave is not None:
            on_wave(name, w)
        def collect(plan):
            if native:
                output = w.model.bindings[use]["fixed_output"]
                bindings = {**plan.bindings, use:{**plan.bindings.get(use,{}), "fixed_output":output}}
                plan = replace(plan, bindings=bindings)
            if results:
                bindings = dict(plan.bindings)
                for writer, result in results.items():
                    bindings[writer] = {**bindings.get(writer, {}), "fixed_result": result}
                plan = replace(plan, bindings=bindings)
            streams.append((name, plan, owner))
        mask = joint_ring.advanced_ordinals(group["actions"]) if w.ring else None
        selected, actions = whole_policy.solve_wave(w, early_mask=mask, collector=collect)
        if native:
            group, ordinal, req = next(native_rows)
            expected = [[0, *row[1:]] for row in group["actions"] if row[0] == ordinal]
            if (actions != expected or group["role"] != b.role or req["valid_bytes"] != b.valid_bytes
                    or (b.role != "embed" and (req["lba"], req["pi_bytes"]) != (b.lba, b.pi_bytes))):
                raise ValueError("different native chunk " + name)
        if not native and actions != group["actions"]:
            raise ValueError("different selected actions for " + name)
        if not native:
            for tx in selected.transfers:
                index, calls = next(visits)
                if index != len(sp_dma):
                    raise ValueError("incomplete visit stream")
                use, = tx.consumers
                key = f"{len(streams)-1}/{use}"
                sp_dma[key] = _payload(t, selected, tx, calls, catalog, abi, q6_down=q6_down)
        # Keep horizon output handoffs distinct from packet RELEASE.
        pending = joint_horizon._carry(step, w, selected, pending, ())
        for f in step.after:
            live = {x.key: x for x in pending}
            for key in f.finish:
                if live.pop(key).users != (f.name,):
                    raise ValueError("fence cannot retire outstanding users")
            pending = (*live.values(), *f.publish)
        after[name] = [(f.name, Quantity(f.duration, "cp0_tick", "aggregate_proration",
                        "native after-copy operator") if native else prices.pop(f.name, None))
                       for f in step.after]
        if b.role == "gate" and w.ring:
            after[name].append(_rolling_cut(selected, activate, prices.pop(activate, None)))
        if final:
            after[name].insert(0, (final, scan_service))
    if prices:
        raise ValueError("unconsumed cut service prices")
    if pending or next(native_rows, None) is not None:
        raise ValueError("missing final user or native chunk")
    if next(visits, None) is not None:
        raise ValueError("unused visits")
    base = whole_token.join(streams, after=after, advance=advance, sp_dma=sp_dma)
    if retirement:
        base = _bind_retirements(base, cpu_services, t.doc["expert_layers"])
    from selector_scan_v6 import bind_selector_scans
    base = bind_selector_scans(base, t.nm["head_scores"], abi)
    if not use_handoffs:
        return base
    if "matrix_handoffs" not in schedule:
        return base
    if advance:
        raise ValueError("cannot mix manual cuts and a compiled handoff schedule")
    from codesign.tick_e2e import resident_handoff
    from resident_cuts_v6 import opportunities, validate
    dense = read(bundle.parent/files["token-waves"])
    wanted = validate(dense, schedule["matrix_handoffs"])
    names = opportunities(base, dense)
    active = [name for name, row in names.items() if row in wanted]
    if len(active) != len(wanted):
        raise ValueError("compiled handoff is missing from the bound token")
    return resident_handoff.bind(base, names, active=active)[0]


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
