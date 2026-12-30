"""Produce reader inputs from the mixed V6 descriptor and a linked grant.

This adapter invokes the shared Tick optimizers. It never loads an answer,
predicted expert list, or policy from a previous decision.
"""
from dataclasses import dataclass, replace
from itertools import groupby, pairwise
import json
import sys
from pathlib import Path

import cloudpickle
import decision_export as de
from decision_evidence import elapsed_cost
from decision_remote import remote
import joint_imem_v8 as imem
import linked_pages_v8 as pages
import shape_cases
from planner_kernel_choices import bind_kernel_choices
from planner_text_choice import bind_text_placement
from token_inputs import TokenInputs
from token_v6 import Token, replay_dense
from token_complete import Complete
import whole_cold
import whole_queue_v6
import whole_split_v6
import whole_expert_v6
from v6_tile_geometry import first_tile_rows
from codesign.tick_e2e import whole_selection
import whole_v6 as v6
from codesign.tick_e2e import joint_homes, whole_policy as wp


def read(path):
    return json.loads(Path(path).read_text())


def _emit_text_placement(options, files, out, audit):
    """Bind the two linker controls without extrapolating instruction-cache timings."""
    offer = options.get("text_placement")
    if offer is None:
        return
    offsets = offer["allowed_offsets"]
    incumbent = offer.get("incumbent_offset", 0)
    reservation = offer["reservation"]
    if (type(reservation) is not int or reservation != 32
            or type(incumbent) is not int or incumbent not in (0,32)
            or not isinstance(offsets,list) or not offsets
            or any(type(offset) is not int or offset not in (0,32) for offset in offsets)
            or len(set(offsets)) != len(offsets)):
        raise ValueError("invalid exec-down-v1 text reservation or offsets")
    # Only a matched whole-token activation price may displace an incumbent.
    # A singleton is an explicit control even if it is not the incumbent.
    if len(offsets) == 1:
        selected, reason = offsets[0], "forced singleton"
    else:
        selected = incumbent
        reason = ("no matched activation binding" if offer.get("prices")
                  else "no activation prices")
        reason += ", retained incumbent"
    doc = dict(schema="exec-down-v1",offset=selected,reservation=reservation,
               reason=reason,priced=False)
    target = out/"text-placement.json"
    v6.save(target,doc)
    files["text-placement"] = target
    audit["text_placement"] = dict(doc,allowed_offsets=offsets,incumbent_offset=incumbent)


@dataclass(frozen=True)
class _Position(TokenInputs):
    position: int = 0

    def ranked(self):
        # Dense attention needs the KV prefix length only.
        return {i:dict(position=self.position) for i in range(self.description["layers"])}


def _dense_timing(inputs, nm, layouts, offer, *, bind_contact_prices=None):
    """Rebind a relative incumbent inside the offered layouts. Never extend the grant."""
    prior = inputs.timing(layouts)
    if offer is None:
        return prior, "no relative incumbent supplied"
    offset, early, margin = offer["offset"], offer["early"], offer["margin_ticks"]
    if (type(offset)!=int or offset<0 or type(early)!=bool or type(margin)!=int or margin<0
            or not isinstance(offer["rom"],str) or not offer["rom"]):
        raise ValueError("invalid dense incumbent")
    target = nm["jp_landing_arena"][0] + offset
    matches = [w for _,w in layouts if len(w)==2 and w[1][0]==target]
    if not matches:
        return prior, ("excluded by explicit offsets" if inputs.offsets is not None
                       and offset not in inputs.offsets else "outside current landing offers")
    windows, = matches
    if "grant" in offer:
        lo, hi = offer["grant"]
        if not lo <= windows[1][0] < windows[1][1] <= hi:
            return prior, "second landing outside dense grant"
    timing = dict(windows=windows,early=early,margin_ticks=margin,compare_actions=True)
    if bind_contact_prices is not None:
        if not callable(bind_contact_prices):
            raise ValueError("expected a context-bound contact price provider")
        timing["contact_prices"] = bind_contact_prices
    if prior and prior["windows"]==windows and "exposed_issue_ticks" in prior:
        timing["exposed_issue_ticks"] = prior["exposed_issue_ticks"]
    return timing, "rebound to current layout"


def _dense_comparison(doc, nm, offer, admission):
    audit = doc["audit"]
    rows = audit["rows"]
    def summary(i):
        row = rows[i]
        return dict(index=i,offset=(row["windows"][1][0]-nm["jp_landing_arena"][0]
                                    if len(row["windows"])==2 else None),
                    windows=row["windows"],early_permitted=row["early"],
                    wall_ticks=row["wall"],exposed_issue_ticks=row.get("exposed_issue_ticks"),
                    **({"exposed_contact_ticks":row["exposed_contact_ticks"]}
                       if "exposed_contact_ticks" in row else {}),
                    modeled_ticks=elapsed_cost(row),
                    sensitivity_delta=row["delta"])

    selected = summary(audit["index"])
    launches = []
    for wave in doc["waves"]:
        used = issued = 0
        for request,op,_,_ in wave["actions"]:
            issued += op=="PI_ISSUE" and request>used
            used += op=="USE"
        launches.append(issued)
    selected.update(early=any(launches),early_posts=sum(launches))
    info = dict(request=offer,admission=admission,candidates=len(rows),selected=selected,
                linked_secondary=nm["hp_second"],basis="reconstructed same-input dense candidates",
                cost_basis=("modeled wall only" if selected["exposed_issue_ticks"] is None
                            else "modeled wall plus exposed issue ticks"))
    if "contact_prices" in audit:
        info["contact_prices"] = audit["contact_prices"]
        if audit["contact_prices"]["priced"]:
            info["cost_basis"] = info["cost_basis"].removesuffix(" only")+" plus exposed contact delta"
    if "action_changes" not in audit:
        info["reason"] = admission
        return info
    timing = audit["timing"]
    incumbent = summary(timing["incumbent"])
    diff = incumbent["modeled_ticks"]-selected["modeled_ticks"]
    limit = incumbent["modeled_ticks"]-timing["margin_ticks"]
    tied = any(i!=incumbent["index"] and elapsed_cost(r)
               ==incumbent["modeled_ticks"] for i,r in enumerate(rows))
    if selected["index"]!=incumbent["index"]:
        reason = "strict improvement over margin"
    elif audit["status"]=="UNKNOWN":
        reason = "timeout retained incumbent"
    elif tied:
        reason = "tie retained incumbent"
    else:
        reason = "no selected alternative below "+str(limit)+" ticks"
    changes = [dict(change,layer=doc["waves"][change["step"]]["layer"],
                    role=doc["waves"][change["step"]]["role"])
               for change in audit.pop("action_changes")]
    info.update(incumbent=incumbent,modeled_saving=diff,reason=reason,changed_actions=changes)
    return info


def _dense(inputs,link,timed,lane,clocks,seconds,strip="stock",*,q4s="q",bind_stage=None,bind_stages=None,
           dense_cache=None,expert_schedule=None,capture=False,dense_incumbent=None,
           bind_contact_prices=None):
    t = Token(timed,lane,link,inputs=inputs)
    t.windows,t.pages = pages.layout(strip, q4s)
    t.back = {k:int(row[0],16) for k,row in imem.verify_symbols(link.read_text(), strip, q4s).items()}
    t.epochs = []
    for p in t.pages:
        if p.name!="q4":
            a = t.back[p.name]
            t.homes += (joint_homes.Home(p.backing,a,p.size,(a,),kind="code"),)
    a,b = t.nm["q6_constants"]
    t.homes += (joint_homes.Home("q6_constants",a,b-a,(a,)),)
    steps = []
    for s in t.matrices_and_head():
        role = s.wave.requests[0].band.role
        precision = replace(s.precision,seconds=seconds,
                            trace=de.tiled(t.nm,t.shapes,t.out[role]))
        s = replace(s,wave=v6.price(s.wave,None,clocks),precision=precision)
        if dense_cache is not None:
            from token_v6 import bind_dense_cache
            s = bind_dense_cache(t,s,dense_cache,expert_schedule=expert_schedule)
        s = Complete.program_step(t,s)
        program, = s.programs
        uses = tuple(tuple("q4s" if x=="q4" else x for x in row) for row in program.uses)
        steps.append(replace(s,programs=(replace(program,uses=uses),)))
    if bind_stage is not None and bind_stages is not None:
        raise ValueError("choose one contact binding hook")
    if bind_stages is not None:
        steps = bind_stages(tuple(steps),link)
    elif bind_stage is not None:
        steps[0] = bind_stage(steps[0],link)
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    select = de.select
    if capture:
        from functools import partial
        select = partial(de.select,capture=True)
    timing, admission = _dense_timing(inputs,t.nm,t.spec.layouts,dense_incumbent,
                                      bind_contact_prices=bind_contact_prices)
    docs = remote(select,tuple(steps),t.nm,de.imem_paging.default_model(),timing)
    if dense_incumbent is not None:
        waves = docs["decision_waves"]
        waves["audit"]["dense_incumbent"] = _dense_comparison(waves,t.nm,dense_incumbent,admission)
    if dense_cache is not None:
        docs["decision_waves"]["audit"]["dense_cache"] = dict(
            mode=dense_cache, head="rsp", timing="inclusive service, modeled contact positions",
            unknown_secondary="trailer union sensitivity, not measured traffic or a time bound",
            experts="selected templates" if expert_schedule is not None else "preselection")
    return docs


def _groups(waves,sector):
    # Preserve the exact winning Tick rows, including a serial decision.
    layout = waves["layout"]
    groups = []
    for w in waves["waves"]:
        role,layer = w["role"],max(0,w["layer"])
        requests = []
        slots = {j:d for j,op,c,d in w["actions"] if op=="USE"}
        for j,p in enumerate(w["packets"]):
            if p["bytes"]%sector:
                raise ValueError("unbacked dense packet")
            requests.append(dict(role=role,row=p["row"],lba=p["lba"],sectors=p["bytes"]//sector,
                                 valid_bytes=p["valid"],pi_bytes=p["bytes"],cart=p["source"],
                                 ram=layout[slots[j]][0],skip=0,offset=0))
        groups.append(dict(id=f"dense.{role}.{layer}",kind="dense",mode="resident",layer=layer,
                           role=role,requests=requests,actions=w["actions"],ticks=w["end"]-w["start"]))
    v6.annotate(groups)
    return groups


def _place_dense(dense, memory, sector, options, seconds):
    import dense_cart
    dense["cart_selection"] = dense_cart.select(
        dense,memory,sector,options.get("dense_cart_bank_costs",{}),seconds,
        bank_bytes=options.get("dense_cart_bank_bytes", 1 << 24))
    return _groups(dense,sector)


def _seal(inp, nm, layout, clocks, lane, phase, dense, options):
    model = shape_cases.v6_model(inp.description,read(lane/"shape_v6_binding.json"))
    grant = read(lane/"shape_v6_grant.json")
    control = read(inp.placement)
    first,second = inp.native_sequence(nm)[0]
    unit = inp.description["sector_bytes"]
    maximum = min(second-first,inp.native_cart[1]-inp.native_cart[0])
    cap = options.get("native_capacity",maximum)
    if type(cap)!=int or not 0<cap<=maximum or cap%unit:
        raise ValueError("native scratch capacity outside linked grant")
    cold = {}
    for n in dict.fromkeys((cap,cap//(2*unit)*unit)):
        if not n:
            continue
        rows = list(v6.native(inp,nm,n,phase[0]))
        v6.annotate(rows)
        cold[n] = rows
    # Compare a bounded credit neighborhood. Reprice the bypass on the
    # already-open session, so it does not pay one shutdown per admitted miss.
    profiles = []
    limit = options.get("credits",4)
    if type(limit)!=int or not 1<=limit<=4:
        raise ValueError("invalid rolling credit")
    packed = {}
    for early in (True,False):
        groups = list(v6.expert(inp,layout,clocks,early))
        v6.annotate(groups)
        packed[early] = groups
    for credit in dict.fromkeys((limit,1)):
        bypass = {g["id"]:dict(g) for g in packed[True] if g["mode"]=="miss"}
        whole_queue_v6.compile_credit(inp,layout,clocks,bypass,credit,
                                      ring_issue=options.get("ring_issue", "auto"))
        for n,native in cold.items():
            base = [g for g in native if not g["bootstrap"]]+dense
            for early,rows in packed.items():
                groups = [bypass.get(g["id"],g) for g in rows]
                profiles.append((f"{n}/{int(early)}/{credit}",base+groups))
    scale = sum(range(1,inp.description["top_k"]+1))
    repeats = options.get("repeats",3)
    if type(repeats)!=int or repeats<1:
        raise ValueError("invalid planning horizon")
    args = dict(model=model,grant=grant,control=control,windows=layout,repeats=repeats,
                prefix_ticks=sum(p["ticks"] for p in phase[:2]),scale=scale,
                seconds=options.get("seconds",.25),contention=options.get("contention",0),
                lock=options.get("lock",False))
    policy = remote(_select,v6.sequence(inp.description),profiles,args)
    choice = policy["selection"]
    row = choice["rows"][choice["index"]]
    n = int(row["label"].split("/")[0])
    policy["bootstrap"] = v6.compact([g for g in cold[n] if g["bootstrap"]])
    groups = policy["bootstrap"]+[g for g in policy["groups"] if g["kind"]!="dense"]
    whole = dict(schema="tick-whole-v1",layout=layout,image=inp.description["image"],
                 native_capacity=n,groups=groups)
    return policy,whole


def _select(steps,profiles,args):
    return wp.seal(steps,profiles,**args)


def _q4s_plan(source, options, out):
    """Bind a single image for all tag-8 calls. Preserve the calibrated role mask."""
    document = read(source)
    plan = document.get("program",document)
    initial,_ = pages.q4s_choice(plan)  # Validate even if a new image was requested.
    issue = None
    model = options.get("issue_model")
    if (model is not None and plan["q4s_mask"] and "q4s_backing" not in options
            and "q4s_zhash" not in options):
        from codesign.tick_e2e.issue_choice import choose_image
        # choose_image treats uploads as common. A different extent needs
        # replay of the page loads and a fresh sized link via rebind_link.
        catalog = {k: v[1] for k, v in pages.Q4S_ARTIFACTS.items()
                   if pages.Q4S_SIZES[k] == pages.Q4S_SIZES[initial]}
        selected = options.get("issue_incumbent", initial)
        if not isinstance(selected, str) or selected not in catalog:
            raise ValueError("invalid Q4S incumbent")
        if model["q4s_mask"] == plan["q4s_mask"]:
            windows, linked = pages.layout(pages.strip_choice(plan), initial)
            slot, = (p for p in linked if p.name == "q4s")
            excluded = {v[1] for k,v in pages.Q4S_ARTIFACTS.items() if k not in catalog}
            prices = {k:v for k,v in model["images"].items() if k not in excluded}
            selected, issue = choose_image(windows, slot, catalog, selected, dict(model, images=prices))
        if selected != initial:
            options = dict(options, q4s_backing=selected)
    name = options.get("q4s_backing",initial)
    if not isinstance(name,str) or name not in pages.Q4S_ARTIFACTS:
        raise ValueError("invalid Q4S selection")
    if pages.Q4S_SIZES[name] != pages.Q4S_SIZES[initial]:
        raise ValueError("different Q4S extent requires rebind_link --scout-q4s")
    if name!="q" and not plan["q4s_mask"]:
        raise ValueError("no Q4S roles selected")
    digest = pages.Q4S_ARTIFACTS[name][1]
    if options.get("q4s_zhash",digest)!=digest:
        raise ValueError("Q4S option and catalog disagree")
    identity = dict(q4s_backing=name,q4s_zhash=digest)
    if ("q4s_backing" in options or "q4s_zhash" in options) and (
            any(plan.get(k)!=v for k,v in identity.items())):
        plan.update(identity)
        source = out/"selected-program.json"
        v6.save(source,document)
    identity["q4s_zhash"] = plan.get("q4s_zhash")
    if issue is not None:
        identity["issue_choice"] = issue
    return source,plan["q4s_mask"],identity


def _prefill_attention(work, chunks, costs, capacity, local_kv, seconds):
    """Solve whole cold layers. Reuse the emitted chunk incumbent on ties."""
    from codesign.tick_e2e import whole_split
    if type(capacity) is not int or not 1 <= capacity <= 32:
        raise ValueError("attention cursor capacity outside the linked guest ABI")
    whole_split_v6.check_chunks(work, chunks, costs, capacity)
    runs, trials = [], []
    def layer(item):
        band = item[0][2].requests[0].band
        return None if band.role == "head" else band.layer
    for index, rows in groupby(zip(work, chunks, costs, strict=True), layer):
        if index is None:
            continue
        tasks, incumbent, price = zip(*rows)
        groups = list(dict.fromkeys(name for name, _, _ in tasks))
        roles = tuple(dict.fromkeys(w.requests[0].band.role for _, _, w in tasks))
        if roles not in (("q", "k", "v", "o"), ("k", "v")) or len(groups) != len(roles):
            raise ValueError("unexpected attention packet order")
        # No cross-layer launches. KV traffic can interrupt V → O.
        links = tuple((left, right) for left, right in pairwise(groups)
                      if local_kv or not (left.endswith('.v') and right.endswith('.o')))
        joint = whole_split.joint(tasks, cart_states=capacity, links=links, seconds=seconds)
        baseline = joint.pop("chunks")
        selected = joint.pop("runs")
        prior = sum(c["early"] for c in price)
        if baseline != list(incumbent) or joint["verified_chunks"] != sum(c["selected"] for c in price):
            raise ValueError("attention incumbent failed same-input replay")
        if selected:
            if joint["abi"] != "split-run-1" or joint["savings"] <= 0:
                raise ValueError("unsupported or non-improving joint attention selection")
            runs.extend(dict(layer=index, **({'roles': list(roles)} if roles != ('q','k','v','o') else {}), **run)
                        for run in selected)
        trials.append(dict(joint, layer=index, extra=joint["early_sd"]-prior))
    return runs, trials


def produce(*, inputs, link, timed, lane, score, out, options, dense_capture=None):
    """Return (planner_build input paths, JSON audit). Only the link envelope is mutable."""
    import joint_placement_v8 as placement
    import joint_whole_schedule as reader
    import joint_ring_v8 as ring
    import joint_session_v8 as session
    link,timed,lane,score,out = map(Path,(link,timed,lane,score,out))
    if dense_capture is not None:
        dense_capture.clear()
    opts = dict(options)
    files = {"model-description":Path(opts.get("model_description",lane/"description_v8.json")),
             "producer-evidence":Path(opts.get("producer_evidence",lane/"multi_actions.json")),
             "imem-plan":Path(opts["imem_plan"]),
             "session-plan":Path(opts.get("session_plan",lane/"token_session.json"))}
    doc = v6.v.desc.load_description(files["model-description"])
    if inputs.description!=doc or inputs.landing_count!=2:
        raise ValueError("requires the mixed two-landing model and matching catalog")
    out.mkdir(parents=True,exist_ok=True)
    files["session-plan"] = session.select_receive(files["session-plan"],doc,out,opts.get("sd_profile"))
    files["imem-plan"],program_mask,q4s = _q4s_plan(files["imem-plan"],opts,out)
    program = imem.load(files["imem-plan"],doc)
    program_doc = read(files["imem-plan"])
    q6_down = pages.q6_down_choice(program_doc.get("program", program_doc), doc)
    if (program.q4s_backing,program.q4s_zhash)!=(q4s["q4s_backing"],q4s["q4s_zhash"]):
        raise ValueError("reader did not bind the selected Q4S image")
    symbols = imem.verify_symbols(link.read_text(), program.strip_backing, program.q4s_backing)
    backings = {k:list(v) for k,v in symbols.items()}
    if program.link!=backings or session.load(files["session-plan"],doc)["lifetime"]!="handback":
        raise ValueError("different linked program or controller lifecycle")
    positions = {r["position"] for r in inputs.routes if r["phase"]==inputs.prompt_phase}
    position = opts.get("position",len(positions))
    if type(position)!=int or position<0 or (not positions and "position" not in opts):
        raise ValueError("supply known position when no prompt prefix is available")
    cut = first_tile_rows(opts, position)
    inp = _Position(**dict(vars(inputs),routes=()),position=position)
    seconds = opts.get("seconds",.25)
    if seconds<0 or type(opts.get("lock",False))!=bool:
        raise ValueError("invalid selector settings")
    mask,clocks = v6.calibrated(timed)
    if mask!=program_mask:
        raise ValueError("mismatched calibrated kernel selection")
    base, = read(score)["baseline"]["captures"].values()
    nm = v6.hv.pv.link(link)
    bind_stages = opts.get("bind_dense_stages")
    if "dense_contacts" in opts:
        from codesign.tick_e2e.linked_contacts import LinkedContacts
        if bind_stages is not None:
            raise ValueError("choose one dense contact source")
        contacts = LinkedContacts.from_document(read(opts["dense_contacts"]))
        bind_stages = contacts.bind
    docs = _dense(inp,link,timed,lane,clocks,seconds,program.strip_backing,q4s=program.q4s_backing,
                  bind_stage=opts.get("bind_entry_stage"),
                  bind_stages=bind_stages,dense_cache=opts.get("dense_cache"),
                  dense_incumbent=opts.get("dense_incumbent"),
                  bind_contact_prices=opts.get("bind_contact_prices"),
                  capture=opts.get("dense_cache")==4)
    capture = docs.pop("_dense_capture",None)
    dense = docs["decision_waves"]
    layout = dense["layout"]
    memory = inp.memory(layout)
    for d in docs.values():
        d["memory"] = memory
    policy,whole = _seal(inp,nm,layout,clocks,lane,base["result"]["phases"],
                         _place_dense(dense,memory,doc["sector_bytes"],opts,seconds),opts)
    if opts.get("dense_cache")==4:
        dense["audit"]["dense_cache"]["fixed_winner"] = replay_dense(
            capture,dense,whole,doc,nm["buffer"][0])
        if dense_capture is not None:
            dense_capture.update(winner=capture,marker=nm["buffer"][0])

    def emit(key,name,document):
        target = out/(name+".json")
        v6.save(target,document)
        files[key] = target

    rule = whole_selection.bind(policy,doc["experts"],opts.get("placement_tie","lower_id"))
    policy["placement_rule"] = rule
    selector = out/"placement_policy.inc"
    with selector.open("x") as stream:
        stream.write(whole_selection.emit(rule))
    files["placement-policy"] = selector
    emit("placement","policy",policy)
    emit("whole-schedule","whole_compact",whole)
    emit("precision-plan","decision_plan",docs["decision_plan"])
    emit("token-waves","decision_waves",dense)
    packed = placement.load(files["placement"],description=doc)
    controller = Path(ring.__file__).resolve().parent.parent/"tinybrain"/"v8_image_c_roll.h"
    pages_,_ = ring.check_cart(controller.read_text(),packed)
    skeleton = dict(schema="tick-mixed-issue-v1",layout=layout,image=doc["image"],
                    linked=str(link),memory=memory,q4s_mask=mask)
    _,mixed,start,capacity = reader.load(whole,skeleton,doc,pages_)
    reader.verify_link(link.read_text(),start,capacity)
    emit("mixed-issue-plan","decision",mixed)
    emit("cold-schedule","whole_cold",whole_cold.build(policy,doc))
    limit = opts.get("chunk_size",8)
    states = opts.get("cart_states",limit)
    extra = opts.get("extra_post",0)
    active_demand = opts.get('active_demand', False)
    if type(active_demand) is not bool:
        raise ValueError('active_demand must be a boolean')
    tile_length = cut or (min(position, whole_split_v6.tile_capacity()) if active_demand else position)
    header,work = whole_split_v6.tasks(timed,lane,out,score,limit,prompt_length=tile_length,inputs=inputs)
    joint_states = opts.get("prefill_attention_states", 0)
    chunks,cost = remote(whole_split_v6.compile_rows,work,states,extra,seconds,bool(joint_states))
    schedule = dict(header,chunks=chunks)
    if active_demand:
        # Keep every canonical packet and its fallback chunks. Only combine
        # final K/V, because Q/O may first be requested on a later tile.
        schedule['active_demand'] = True
        if cut is not None:
            schedule.update(first_tile_rows=cut, prompt_rows=position)
    trials = []
    joint_seconds = opts.get("prefill_seconds", seconds)
    if joint_states:
        if extra or states < limit or joint_states < limit:
            raise ValueError("joint prefill requires the same eligible zero-surcharge chunk controls")
        local_kv = opts.get("local_history_capacity", 0) >= position
        if active_demand:
            _, active = whole_split_v6.tasks(timed,lane,out,score,limit,prompt_length=tile_length,
                                              inputs=inputs,predict=False)
            wanted = {(name,first) for name,first,_ in active}
            selected = [(w,c,p) for w,c,p in zip(work,chunks,cost,strict=True)
                        if (w[0],w[1]) in wanted]
            work_active,chunks_active,cost_active = map(list,zip(*selected,strict=True))
        else:
            work_active,chunks_active,cost_active = work,chunks,cost
        runs,trials = remote(_prefill_attention,work_active,chunks_active,cost_active,
                             joint_states,local_kv,joint_seconds)
        if runs:
            schedule["attention_runs"] = runs
    enabled = opts.get("expert_split",True)
    if type(enabled)!=bool:
        raise ValueError("expert_split must be a boolean")
    expert = dict(early_expert_sd_templates=0,early_expert_sd_capacity=0,
                  modeled_expert_saving_at_capacity=0,
                  **whole_split_v6.split.split_counts([], [], prefix="expert_split_"))
    if enabled:
        jobs = whole_expert_v6.tasks(out,doc,base["result"]["phases"][1],clocks,limit,
                                     prompt_length=tile_length)
        expert_states = opts.get("prefill_expert_states", 0)
        schedule,expert = whole_expert_v6.extend(schedule,jobs,states,extra,
                                                joint_seconds if expert_states else seconds,
                                                joint_states=expert_states)
    emit("split-schedule","whole_split",schedule)
    audit = policy["selection"]
    chosen = audit["rows"][audit["index"]]
    saving = sum(x["control"]-x["selected"] for x in cost) + sum(x["savings"] for x in trials)
    details = dict(candidate=chosen["label"],slots=chosen["slots"],status=audit["status"],
                   alternatives=len(audit["rows"]),control_scaled=audit["rows"][0]["wall"],
                   selected_scaled=chosen["wall"],scale=policy["scale"],layout=layout,
                   dense_candidates=len(dense["audit"]["rows"]),dense_status=dense["audit"]["status"],
                   prefix_ticks=policy["prefix_ticks"],modeled_split_saving=saving,
                   modeled_ticks=chosen["wall"]/policy["scale"]-saving,
                   early_sd=sum(x["early"] for x in cost)+sum(x["extra"] for x in trials),
                   prefill_attention=trials,split_states=states,
                   **whole_split_v6.split.split_counts(cost, trials),
                   relink=tuple(layout[1])!=nm["hp_second"],position=position)
    if "dense_incumbent" in dense["audit"]:
        details["dense_incumbent"] = dense["audit"]["dense_incumbent"]
    if cut is not None:
        details['first_tile_rows'] = cut
    # Occupancy is unknown before prefill. Keep capacity sensitivity separate.
    details.update(placement_rule=rule,expert_split=enabled,ring_issue=opts.get("ring_issue","auto"),**expert)
    if "dense_contacts" in opts:
        details["dense_contacts"] = dict(link_id=contacts.link_id,
            stages=[stage.index for stage in contacts.stages],
            accesses=sum(len(interval.contacts) for stage in contacts.stages
                         for interval in stage.intervals))
    details.update(q4s, q4s_price_basis="q",
                   sd_profile=read(files["session-plan"])["selected"].get("sd_receive","ordinary"),
                   sd_price_basis="ordinary")
    if q6_down == "scheduled":
        details.update(q6_down_backing=q6_down, q6_down_kernel_ticks=None,
                       q6_down_price_basis="stock Q6 scheduling proxy")
    _emit_text_placement(opts,files,out,details)
    return {k:v.resolve() for k,v in files.items()},details


# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
