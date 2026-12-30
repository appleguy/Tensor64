"""Lower the V6 deployment's structural first collection, without a timing objective.

By default each transfer is serialized through final release. The fixed
retention apertures admit actual prefill fanout only. No route trace, comparison
capture, selected schedule or reference ROM supplies an action or a price.
"""
import json
import os
from pathlib import Path

from codesign.event_sim import v8_sd_answer as native
from codesign.tick_e2e import joint_kv_v6 as kv, joint_residency as jr, shape_placement, whole_policy, whole_selection
from codesign.tick_e2e.inventory import Quantity

import description_v8
import joint_imem_v8 as imem
import joint_placement_v8 as placement
import joint_precision_v8 as precision
import joint_v8 as wave
import joint_whole_schedule as reader
import linked_pages_v8 as images
import multi_resident_build as multi
import planned_session
import planner_build
from token_inputs import cart_spans

HERE = Path(__file__).resolve().parent
DEPLOYMENT = HERE / "development/v6"
UNPRICED = "unpriced first collection"


def _read(path):
    return json.loads(path.read_text())


def _cursor(band, cart, landing, *, hit=False, retain=False):
    """Ask Tick for the strict single-request opcode order, never its duration."""
    key = band.id
    use = key + ".consume"
    edge = Quantity(1, "cp0_tick", "ordering", "one ordinal per required dependency")
    req = jr.Request(key, band, "route", (use,), edge, edge, edge)
    model = wave.workload("structural." + key, (req,), {use: edge}, {})
    carry = (jr.Resident("cart", band, cart, "fill." + key, "prefill.complete"),) if hit else ()
    grants = dict(cart=wave.grant([(cart, cart + band.sd_bytes)]), rdram=wave.grant([landing]))
    policy = jr.Policy(mode="fixed", keep=(("cart", key),) if retain else ())
    request = wave.Wave(model, (req,), grants, carry, policy, frozenset(), {key: edge})
    _, actions = whole_policy.solve_wave(request, early=False)
    return actions


def _serial(cursor, n, pages=1):
    return [[i, op, i % pages, ram] for i in range(n) for _, op, _, ram in cursor]


def _native(layout, file, sector, cart, scratch, capacity, cursor):
    # Keep the input embedding dynamic. Neither a token address nor an
    # observed read order belongs in this catalog of allowed call extents.
    final, table, layers = native.model_layout()
    if file["bytes"] != native.BYTES or layout["image_bytes"] != native.BYTES:
        raise ValueError("different native V6 file")
    (_, lba, _), = file["extents"]
    def group(role, start, size, *, layer=None, rows=None):
        packets = []
        for off, sec, skip, length, count in whole_policy.cuts(start, size, sector, capacity):
            packet = dict(cart=cart, ram=scratch, offset=off, valid_bytes=length,
                          lba=lba+sec, sectors=count, pi_bytes=count*sector, skip=skip)
            if rows is not None:
                packet.update(lba=None, sectors=None, pi_bytes=None, skip=None)
            packets.append(packet)
        name = role if layer is None else f"{role}.{layer}"
        return dict(kind="native", mode="serial", id=name, role=role, layer=layer,
                    file_offset=start, call_bytes=size, rows=rows,
                    relocation=("embed" if role=="embed" else "window") if rows else "fixed",
                    requests=packets, actions=_serial(cursor, len(packets)))
    startup = [group(row["role"], row["offset"], row["bytes"], rows=row.get("repeat"))
               for row in layout["startup"]]
    norm = table - final
    # Embeddings fill the region up to the first attention tensor.
    stride, tail = divmod(layers[0][1]["k"]-table, native.VOCAB)
    if tail or stride <= 0:
        raise ValueError("invalid native embedding extent")
    groups = [group("embed", table, stride, rows=native.VOCAB)]
    for i, (_, tensors) in enumerate(layers):
        groups.extend((group("attention_norm", tensors["attn_norm"], norm, layer=i),
                       group("ffn_norm", tensors["ffn_norm"], norm, layer=i),
                       group("router", tensors["router"], tensors["ffn_norm"]-tensors["router"], layer=i)))
    groups.append(group("output_norm", final, norm))
    return startup, groups


def _slots(doc):
    # This is the deployed shape packer's declared capacity, not a ranked
    # list of expert IDs. Check its solution against the full model geometry.
    geom = multi.geometry()
    model = placement._model(doc)
    for layer in model["expert_layers"]:
        layer["experts"] = model["experts"]
    grant = dict(address_space="cart_pi_absolute", publication="prefill_once_through_stop",
                 windows=[[r["start"], r["end"]] for r in geom["windows"]],
                 exclusions=[list(pair) for pair in geom["exclusions"]])
    counts = multi.QUOTAS
    ranks = [[1]*n for n in counts]
    pools, _ = shape_placement._inputs(model, grant, ranks)
    slots = shape_placement._export(model, grant, pools, counts, geom["assignments"])
    shape_placement.check(model, grant, ranks, slots)
    geometry = dict(schema="t64.tick.multi-slot.v1", packed_image=doc["image"], requires_live_grant=True,
                    quotas=list(counts), layout=geom.pop("assignments"), **geom)
    return slots, geometry


def _warm_head(groups, waves, doc, layout, memory, exclusions=(), fallback=None):
    """Lower the resident head onto two confirmed, non-overlapping landings.

    The ordinary serial groups are left untouched when the linked grants do not
    admit the complete resident cart stream.  This is a structural candidate;
    the ordinary reader remains the final action and placement validator.
    """
    def reject(reason):
        if fallback is not None:
            fallback.append(reason)
        return False

    try:
        if len(layout) != 2:
            return reject("two landing grants required")
        landings = [tuple(row) for row in layout]
        cart = tuple(memory["head_cart"])
    except (KeyError, TypeError, ValueError) as error:
        return reject(f"invalid grants: {error}")
    if any(len(row) != 2 or any(type(x) is not int for x in row)
           for row in (*landings, cart)):
        return reject("ineligible resident head")
    if any(not 0x80000000 <= lo < hi <= 0x80800000 or lo % 64 or
           hi-lo != precision.CAPACITY for lo, hi in landings):
        return reject("ineligible resident head")
    if landings[0][0] < landings[1][1] and landings[1][0] < landings[0][1]:
        return reject("ineligible resident head")
    sector = doc["sector_bytes"]
    if cart[0] < 0 or cart[1] <= cart[0] or cart[0] % sector or cart[1] % sector:
        return reject("ineligible resident head")
    try:
        cart_grant = wave.grant([cart])
        ram_grant = wave.grant(landings)
    except ValueError:
        return reject("ineligible resident head")
    group = next((g for g in groups if g.get("role") == "head"), None)
    head_wave = next((w for w in waves if w.get("role") == "head"), None)
    if group is None or head_wave is None or not group["requests"]:
        return reject("ineligible resident head")
    packets = group["requests"]
    if len(packets) != len(head_wave["packets"]):
        raise ValueError("head packet/action pairing changed")
    source = doc["head"]
    if len(source) != len(packets):
        raise ValueError("head description/action pairing changed")

    # Preflight every band and both physical grants before changing any packet.
    cursor = cart[0]
    bands, fences = [], []
    for i, (p, paired, h) in enumerate(zip(packets, head_wave["packets"], source, strict=True)):
        expected = dict(lba=h["lba"], source=p["cart"], bytes=h["padded_bytes"],
                        valid=h["valid_bytes"], row=h["row"], rows=h["rows"])
        if (p["lba"] != h["lba"] or p["row"] != h["row"] or
                p["pi_bytes"] != h["padded_bytes"] or p["valid_bytes"] != h["valid_bytes"] or
                any(paired.get(key) != value for key, value in expected.items()) or
                type(p.get("pi_bytes")) is not int or type(p.get("valid_bytes")) is not int):
            raise ValueError("invalid resident head packet")
        fence_values = [item["fence"] for item in (p, paired, h) if "fence" in item]
        if any(type(value) is not bool for value in fence_values) or len(set(fence_values)) > 1:
            raise ValueError("conflicting resident head fence")
        fences.append(fence_values[0] if fence_values else False)
        if (p["pi_bytes"] <= 0 or p["pi_bytes"] > precision.CAPACITY or
                p["pi_bytes"] % sector or not 0 < p["valid_bytes"] <= p["pi_bytes"]):
            raise ValueError("invalid resident head extent")
        if p["cart"] != cursor:
            return reject("ineligible resident head")
        band = jr.Band(f"head.{i}", doc["image"], 0, None, "head", p["row"],
                       (p["lba"]-doc["image_lba"])*sector, p["lba"],
                       p["pi_bytes"]//sector, p["pi_bytes"], p["valid_bytes"])
        if (not cart_grant.permits(p["cart"], band.sd_bytes) or
                not ram_grant.permits(landings[i % 2][0], band.pi_bytes)):
            return reject("ineligible resident head")
        bands.append(band)
        cursor += band.pi_bytes
    if cursor != cart[1]:
        return reject("ineligible resident head")

    # Reuse the resident stream's scan/fold boundaries and checked scheduler.
    # No measured service time is introduced: every edge is one ordering tick.
    import head_pi_v8
    from head_pi_tick import schedule
    stream = head_pi_v8.stream(description_v8.head_packets(doc))
    checked = [dict(slot=item["slot"], valid=p["valid_bytes"], padded=p["pi_bytes"],
                    reduce=item["reduce"], fence=fences[i])
               for i, (p, item) in enumerate(zip(packets, stream, strict=True))]
    edge = Quantity(1, "cp0_tick", "ordering", "structural ordering only")
    costs = {op: edge for op in ("cache", "arm", "issue", "transfer", "join",
                                 "restore", "publish", "consume")}
    try:
        schedule(checked, [costs]*len(checked), landings=landings,
                 capacity=precision.CAPACITY, exclusions=exclusions,
                 active=True, identity="structural.head")
    except ValueError as error:
        return reject(f"checked schedule: {error}")

    requests, carry, prices, bindings = [], [], {}, {}
    for i, (p, band) in enumerate(zip(packets, bands, strict=True)):
        key = f"head.{i}"
        use = key + ".use"
        requests.append(jr.Request(key, band, "route", (use,), edge, edge, edge))
        carry.append(jr.Resident("cart", band, p["cart"], "fill." + key, "prefill.complete"))
        prices[use] = edge
        bindings[use] = dict(first=p["row"], rows=source[i]["rows"],
                             ordered_reduce=stream[i]["reduce"])
    eligible = frozenset(requests[i].id for i in range(1, len(requests)) if not fences[i])
    if not eligible:
        return reject("no eligible resident-head edges")
    model = wave.workload("structural.head", tuple(requests), prices, bindings)
    policy = jr.Policy(mode="fixed", keep=tuple(("cart", r.id) for r in requests))
    resident = wave.Wave(model, tuple(requests), dict(cart=cart_grant, rdram=ram_grant),
                         tuple(carry), policy, eligible, {r.id: edge for r in requests})
    try:
        selected, rows = whole_policy.solve_wave(resident, early=True)
        placed = {r.id: r for r in selected.reservations}
        destinations = []
        for i, (p, request, transfer) in enumerate(zip(packets, requests, selected.transfers, strict=True)):
            if transfer.id != request.id or transfer.band != request.band:
                raise ValueError("solver changed resident request identity")
            cart = placed[transfer.cart]
            ram = placed[transfer.ram]
            if (cart.address != p["cart"] or ram.space != "rdram" or ram.band != request.band or
                    ram.size != request.band.pi_bytes or not ram_grant.permits(ram.address, ram.size)):
                raise ValueError("solver changed resident placement")
            matches = [slot for slot, (lo, hi) in enumerate(landings)
                       if ram.address == lo and ram.size <= hi-lo]
            if len(matches) != 1:
                raise ValueError("solver selected an invalid landing")
            destinations.append((ram.address, matches[0]))
        if [row[0] for row in rows if row[1] == "USE"] != list(range(len(requests))):
            raise ValueError("head consumer order changed")
        at = {(request, op): i for i, (request, op, _, _) in enumerate(rows)}
        if len(at) != 4*len(requests):
            raise ValueError("head action count changed")
        for i, (_, slot) in enumerate(destinations):
            if not (at[i, "PI_ISSUE"] < at[i, "PI_JOIN_RESTORE"] <
                    at[i, "USE"] < at[i, "RELEASE"]):
                raise ValueError("head PI handoff order changed")
            if any(row[3] != slot for row in rows if row[0] == i):
                raise ValueError("head action/landing metadata differs")
            if i and fences[i] and at[i, "PI_ISSUE"] < at[i-1, "USE"]:
                raise ValueError("early PI crosses fence")
            if i and not fences[i] and at[i, "PI_ISSUE"] >= at[i-1, "USE"]:
                raise ValueError("missing eligible early neighbor")
            if i and (at[i - 1, "RELEASE"] >= at[i, "PI_JOIN_RESTORE"] or
                      at[i - 1, "RELEASE"] >= at[i, "USE"]):
                raise ValueError("head reused a landing before release")
            if i >= 2 and at[i - 2, "RELEASE"] >= at[i, "PI_ISSUE"]:
                raise ValueError("head overwrote a live landing")
        if rows[-1][0] != len(requests)-1 or rows[-1][1] != "RELEASE":
            raise ValueError("head final tail changed")
    except jr.SearchIncomplete as error:
        return reject(f"solver: {error}")
    except ValueError as error:
        return reject(f"solver validation: {error}")
    for p, (address, _) in zip(packets, destinations, strict=True):
        p["ram"] = address
    group["actions"] = head_wave["actions"] = rows
    return True


def _groups(doc, layout, memory, pages):
    sector = doc["sector_bytes"]
    matrices = description_v8.attention_catalog(doc, *memory["attention_cart"])
    band, home = matrices[0][0]
    primary = layout[0]
    resident = _cursor(band, home, primary, hit=True, retain=True)
    transfer = _cursor(band, home, primary)
    fill = _cursor(band, home, primary, retain=True)
    groups, cold, waves = [], {}, []

    def packet(role, row, padded, valid, *, cart=None, offset=0, lba=None):
        return dict(role=role, row=row, lba=lba, sectors=padded//sector, valid_bytes=valid,
                    pi_bytes=padded, cart=cart, ram=primary[0], offset=offset, skip=0)

    def retain(layer, ordinal, p):
        role = p["role"]
        key = f"cold.{layer}.{role}"
        g = cold.setdefault(key, dict(kind="cold", mode="fill", role=role, layer=layer, id=key, requests=[]))
        g["requests"].append(dict(p, id=f"{key}.{ordinal}", ordinal=ordinal, ram=None,
                                  actions=fill, cart_ack="PI_JOIN_RESTORE", publish_after="KEEP"))

    def dense(layer, role, requests, rows):
        actions = _serial(resident, len(requests))
        packets = [dict(lba=p["lba"], source=p["cart"], bytes=p["pi_bytes"],
                        valid=p["valid_bytes"], row=p["row"], rows=n)
                   for p, n in zip(requests, rows, strict=True)]
        waves.append(dict(layer=layer, role=role, packets=packets, actions=actions))
        groups.append(dict(id=f"dense.{role}.{layer}", kind="dense", mode="resident", layer=layer,
                           role=role, requests=requests, actions=actions))
        for j, p in enumerate(requests):
            retain(layer, j, p)

    for matrix in matrices:
        first, _ = matrix[0]
        dense(first.layer, first.role,
              [packet(b.role, b.row, b.pi_bytes, b.valid_bytes, cart=a, lba=b.lba) for b,a in matrix],
              [doc["attention"][b.layer][b.role]["rows"] for b,_ in matrix])
    address = memory["head_cart"][0]
    head = []
    for h in doc["head"]:
        head.append(packet("head",h["row"],h["padded_bytes"],h["valid_bytes"],cart=address,lba=h["lba"]))
        address += h["padded_bytes"]
    dense(-1, "head", head, [h["rows"] for h in doc["head"]])

    for layer in doc["expert_layers"]:
        i = layer["layer"]
        hits = dict(gate=[], down=[])
        misses = []
        for j, p in enumerate(layer["packets"]):
            role = p["role"]
            shape = layer["roles"][role]
            item = packet(role, p["row"], shape["padded_bytes"], shape["valid_bytes"], offset=p["offset"])
            retain(i, j, item)
            hits["down" if role=="down" else "gate"].append(item)
            misses.append(dict(item, cart=pages[j%len(pages)], offset=0))
        for key, reqs in dict(hits, bypass=misses).items():
            miss = key == "bypass"
            actions = _serial(transfer if miss else resident, len(reqs), len(pages) if miss else 1)
            groups.append(dict(id=f"experts.{i}.{key}", layer=i, role=key, kind="expert",
                               mode="miss" if miss else "hit", requests=reqs, actions=actions))

    cold = dict(schema="tick-whole-v1", image=doc["image"], landing=primary, groups=list(cold.values()),
                borrow=[dict(layer=i,group=f"experts.{i}.bypass") for i in range(doc["layers"])])
    # The compound path takes each cold action through KEEP before the next request.
    chunks = []
    for w in waves:
        size = len(w["packets"])
        for start in range(0,size,255):
            chunks.append(dict(id=f"cold.{w['layer']}.{w['role']}", first=start,
                               count=min(size-start,255), backend="compound", actions=[]))
    split = dict(schema="tick-split-v1", image=doc["image"], landing=primary, chunks=chunks)
    return groups, waves, cold, split, transfer


def produce(workload, out, *, link=None, probe=None, dense_spec=None):
    """Create a new scout or a fresh production bundle at the supplied link."""
    from cart_pages_v6 import page_spans
    from joint_session_v8 import FAST_SD
    from joint_queue_v8 import envelope
    from joint_token_v8 import load as load_token
    import joint_cold_schedule
    import joint_split_schedule
    import mixed_issue_v8

    info = planner_build.workload_info(workload)
    out = out.resolve()
    out.mkdir(parents=True)
    def save(key, value):
        target = out / (key + ".json")
        with target.open("x") as stream:
            json.dump(value, stream, separators=(",", ":"))
        return target
    def relative(path):
        return os.path.relpath(path.resolve(),out)

    files = {"model-description": DEPLOYMENT / "description_v8.json",
             "lifecycle": DEPLOYMENT / "lifecycle-v6.json"}
    doc = description_v8.load_description(files["model-description"])
    # Use only deployment geometry, never follow any sample or observation references.
    inputs = _read(HERE / "v6_decision_inputs.json")
    cart = cart_spans(doc,inputs["cart"])
    memory = {name+"_cart": list(span) for name,span in cart.items()}
    memory["landing_count"] = 2
    nm = (link or DEPLOYMENT / "kernel-seed.nm").resolve()
    text = nm.read_text()
    symbols = precision.symbols(text)
    primary = symbols["buffer"][0]
    layout = [[primary, primary+precision.CAPACITY],list(symbols[precision.LANDING])]
    if layout[0][1] > symbols["buffer"][1]:
        raise ValueError("short primary landing")
    exclusions = [span for name,span in symbols.items()
                  if name not in ("buffer", precision.ARENA, precision.LANDING)]
    home = {k:list(symbols[k]) for k in (precision.ARENA,precision.LANDING)}
    slots, geometry = _slots(doc)
    files["producer-evidence"] = save("producer-evidence", geometry)
    full = DEPLOYMENT / "kernel-envelope.json"
    queue = _read(full)
    session = dict(bypass="rolling", credits=4, hint=False, switch="drained")
    pages = queue["rolling_pages"][:session["credits"]]
    files["session-plan"] = save("session-plan", dict(schema="tick-session-v1", image=doc["image"],
        control=dict(session, lifetime="batch", ordinary="direct"),
        selected=dict(session, lifetime="handback", ordinary="singleton", sd_receive=FAST_SD)))
    groups, waves, cold, split, transfer = _groups(doc,layout,memory,pages)
    warm_head, head_fallback = False, None
    if link is not None and probe is None:
        reasons = []
        warm_head = _warm_head(groups, waves, doc, layout, memory,
                               exclusions=exclusions, fallback=reasons)
        if reasons:
            head_fallback = reasons[0]
    label = UNPRICED
    if probe is not None:
        import planner_calibration_probe as calibration
        calibration.lower(probe, info, doc, layout, pages, groups, waves)
        label = calibration.LABEL
    capacity = cart["native"][1]-cart["native"][0]
    scratch = symbols["scratch"][0]+64
    reader.verify_link(text,scratch,capacity)
    startup, native_groups = _native(inputs["native_layout"], _read(files["lifecycle"])["files"]["native"],
                                     doc["sector_bytes"],cart["native"][0],scratch,capacity,transfer)
    selected = dict(status="UNPRICED", index=0, rows=[dict(label=label,
                    slots=len(slots["slots"]),windows=layout)])
    policy = dict(placement=slots, selection=selected, bootstrap=startup, groups=native_groups+groups)
    rule = whole_selection.bind(policy,doc["experts"])
    policy["placement_rule"] = rule
    selector = out / "placement_policy.inc"
    selector.write_text(whole_selection.emit(rule))
    files["placement-policy"] = selector
    files["placement"] = save("placement",policy)
    whole = dict(schema="tick-whole-v1",image=doc["image"],layout=layout,native_capacity=capacity,
                 groups=startup+[g for g in policy["groups"] if g["kind"]!="dense"],
                 rolling_pages=pages,rolling_domain=queue["rolling_domain"])
    reserved = envelope(whole,queue)
    plan = placement.load(files["placement"],description=doc)
    spans = page_spans(plan,reserved,whole["rolling_domain"])
    guarded = [(lo-4,hi+4) for lo,hi in spans]
    epochs = list(imem.deployed_epochs(doc))
    mask = (1 << len(images.Q4_ROLES))-1
    program = imem.replay(epochs,mask,strip="scheduled",q4s="qw",q6_down="scheduled")
    program.update(epochs=epochs,strip_backing="scheduled",strip_zhash=images.STRIP_ZHASH,
                   q4s_backing="qw",q4s_zhash=images.Q4S_ARTIFACTS["qw"][1],
                   q6_down_backing="scheduled",v_kernel=images.V_STOCK)
    files["imem-plan"] = planned_session.rebind(save("program",program),doc,nm,out)
    history = dict(required=kv.CONTEXT, choices=[[kv.CONTEXT,0]],
                   budget=sum(symbols[k][1]-symbols[k][0] for k in ("keys","values")))
    files["history-plan"] = planned_session.history(history,nm,out)
    mixed = dict(schema="tick-mixed-issue-v1",image=doc["image"],layout=layout,
                 memory=memory,linked=str(nm),q4s_mask=mask)
    _, mixed, _, _ = reader.load(whole,mixed,doc,guarded)
    dense = dict(layout=layout,memory=memory,waves=waves)
    pos = dict(schema="tick-precision-v1",model="V6",revision=precision.REVISION,
               image=doc["image"],status="link_candidate",homes=home,memory=memory,
               actions=waves[-1]["actions"])
    for w in waves:
        if w["role"] != "head":
            pos[w["role"]+"_actions"] = w["actions"]
    choices = dict(v_kernel=images.V_STOCK, router_masks=None, ap=None, queue_envelope=relative(full))
    if dense_spec is not None:
        import joint_rdram_dense as jd
        choices = jd.offer(dict(choices, rdram_dense=dense_spec), {}, link, link is None)
        jd.bind(choices["rdram_dense"], description=doc, whole=whole,
                sizing=link is None, nm=text)
    for key, data in (("precision-plan",pos),("whole-schedule",whole),("mixed-issue-plan",mixed),
                      ("token-waves",dense),("cold-schedule",cold),("split-schedule",split),
                      ("kernel-choices",choices)):
        files[key] = save(key,data)

    # Use the same structural validators as the SDK before exposing a bundle.
    head = (HERE/"joint_actions.inc").read_text()
    attn = (HERE/"attention_actions.inc").read_text()
    position = precision.bind_plan(pos, head, attn, image=doc["image"])
    precision.verify_link(text,position)
    token = load_token(files["token-waves"],doc,position,head,attn,memory=memory)
    mixed_issue_v8.load(mixed,doc,token,"selected",mask,credits=len(pages))
    joint_cold_schedule.load(files["cold-schedule"],doc,token)
    joint_split_schedule.load(files["split-schedule"],files["cold-schedule"],token)
    metadata = dict(
        schema="unpriced-v6", workload_info=info, stage="scout" if link is None else "bound",
        fixed=dict(dense="primary serial", experts="primary serial", cold="compound",
                   credits=len(pages), landing_offset=position.offset, quotas=multi.QUOTAS,
                   history=kv.CONTEXT, router="paired CPU", value=images.V_STOCK,
                   q4s="qw", q6_down="scheduled", head="scheduled", receive=FAST_SD),
        generated=dict(placement="window_pack", admission="live prefill fanout",
                       transfers="Tick fixed serial cursor", imem="deployed epoch replay"),
        timing="unpriced. IMEM page stall estimates are structural replay annotations only")
    if probe is not None:
        metadata["probe"] = probe.evidence
        metadata["fixed"].update(dense="head PI pair, serial remainder",
                                 experts="bypass SD pair, serial remainder")
        metadata["generated"]["transfers"] = "Tick two-request transitions and serial cursors"
    if warm_head:
        metadata["fixed"]["dense"] = "resident head alternating PI ahead, serial elsewhere"
        metadata["generated"]["transfers"] = "structural resident head and ordinary serial cursors"
    if head_fallback is not None:
        metadata["head_fallback"] = head_fallback
    binding = save("binding",metadata)
    bundle = save("bundle",dict(schema="tinybrain-development-v1",strict_tickets=True,
                  observe=True,route_cpu="paired",workload=relative(workload),workload_info=info,
                  binding=relative(binding),unpriced_collection=True,
                  inputs={k:relative(p) for k,p in files.items()}))
    planner_build.options(bundle)
    return bundle


# Author · active_runtime · Codex GPT-6 · session ID unavailable
