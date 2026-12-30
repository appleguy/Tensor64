"""Prepare Q/K-shared, V and O from a checked single-tile reader plan.

Call after the V, dense, cold and split decisions and before link emission.
The builder retains ownership of joint scheduling, binding, page verification
and deployment. No corpus, capture or post-selection rank data are read here.
"""
import json
import re
from types import SimpleNamespace

ROLES = "qvo"


def _geometry(split, cold, waves, program, description, prompt, steps):
    from v6_tile_geometry import tile_capacity
    from router_choice_v6 import _tiles
    from planner_build import reconcile_split
    from joint_imem_v8 import load
    from activation_choice import _early
    capacity = tile_capacity()
    if (type(prompt) is not int or type(steps) is not int or not 1 <= prompt <= capacity or
            steps < 1 or prompt+steps+1 > 128):
        raise ValueError("requires one predicting tile within TILE and total context")
    tiles = _tiles(split, prompt)
    if tiles != (prompt,):
        raise ValueError("requires one predicting tile")
    layers = len(description["attention"])
    if layers != 12 or layers != description["layers"] or description["sector_bytes"] != 512:
        raise ValueError("unsupported reader geometry")
    if (split["image"] != cold["image"] or cold["image"] != description["image"]
            or cold["landing"] != split["landing"] or split.get("matrix_handoffs")):
        raise ValueError("changed image, landing or incoming matrix ownership")
    # Check the low-page drains and unconditional head reload from the same
    # executable program, including all uses following the last O return.
    load(SimpleNamespace(read_text=lambda: json.dumps(program)),description)
    if not any(p["id"]=="head" and p["rule"]=="head_begin" and p["load"] for p in program["pages"]):
        raise ValueError("head might rely on upper residency")
    if any(p["address"]+p["size"]>2048 for p in program["pages"] if p["id"]!="head"):
        raise ValueError("low program conflicts with preparation overlay")
    before = reconcile_split(split,cold,waves)
    groups = {(g["layer"],g["role"]):g for g in cold["groups"]}
    edges, cursor = [], 0
    for l,attn in enumerate(description["attention"]):
        start = cursor
        sites = {}
        for i,r in enumerate("qkvo"):
            shape = attn[r]
            w = waves[4*l+i]
            group = groups[l,r]
            packets = group["requests"]
            if ((group["kind"],group["mode"],group["id"])!=("cold","fill",f"cold.{l}.{r}") or
                    (w["layer"],w["role"])!=(l,r) or len(packets)!=shape["bands"] or
                    not packets or shape["lookup_role"]!=i+1 or shape["rows"]!=64 or
                    shape["cols"]!=768 or shape["format"]!=(3 if r=="v" else 1)):
                raise ValueError("unsupported attention geometry")
            for n,(p,t) in enumerate(zip(packets,w["packets"],strict=True)):
                if (p["id"]!=f'{group["id"]}.{n}' or p["skip"] or p["offset"] or
                    p["lba"]!=shape["first_lba"]+n*p["sectors"] or
                    (p["ordinal"],p["role"],p["row"],p["valid_bytes"],p["pi_bytes"],
                     p["lba"],p["cart"],p["sectors"]*description["sector_bytes"]) !=
                    (n,r,n*shape["rows"],t["valid"],t["bytes"],t["lba"],t["source"],t["bytes"]) or
                    (t["row"],t["rows"],t["valid"],t["bytes"]) !=
                    (p["row"],shape["rows"],shape["valid_bytes"],shape["padded_bytes"])):
                    raise ValueError("changed request identity or extent")
            if r in "vo":
                offset = cursor-start
                packet = packets[0]
                site = dict(index=cursor,cut=offset,local=0,run=None,early=False,
                            request=packet["id"],lba=packet["lba"],cart=packet["cart"],
                            bytes=packet["pi_bytes"],sectors=packet["sectors"])
                for j,run in enumerate(split.get("attention_runs",())):
                    pos = offset-run["first"]
                    if run["layer"]==l and 0<pos<run["count"]:
                        site.update(local=pos,run=j,early=_early(run["actions"],pos))
                sites[r]=site
            cursor += len(packets)
        edges.append(sites)
    return dict(prompt=prompt,steps=steps,layers=layers,capacity=capacity,edges=edges,
                tiles=list(tiles),before=before)


def _footprint(nm,g,program,split):
    """Read nm -S from the actual link. Never treat a missing grant as space."""
    from joint_imem_v8 import verify_symbols
    from linked_pages_v8 import V_FOLD, value_choice, strip_choice, q4s_choice
    if not isinstance(nm,str) or not nm:
        raise ValueError("missing AP-linked map")
    syms = {}
    for line in nm.splitlines():
        row = line.split()
        if len(row) in (3,4) and re.fullmatch("[0-9a-fA-F]{8}",row[0]):
            a=int(row[0],16)
            syms[row[-1]]=[a,a+(int(row[1],16) if len(row)==4 else 0)]
    phases=g["steps"]+1
    cap=g["capacity"]
    # Full projection_input is live across Q and K. The router may reuse it
    # only after the O drain. The raw projection buffers remain separate.
    spans = {}
    def check(name,size=None,align=16):
        a,b=syms[name]
        if (not 0x80000000<=a<b<=0x80800000 or a%align or
                (size is not None and b-a!=size)):
            raise ValueError("invalid AP grant "+name)
        spans[name]=[a,b]
    # gate_input is the CPU tb_v8_input vector, separate from packed_gate_input.
    for name,size in (("ap_cmd",288),("ap_flags",96),("projection_input",cap*1680),
                      ("tile",None),("jp_landing_arena",None),("scratch",None),
                      ("buffer",None),("q4s_raw",None),("strip_raw",None),("raw",None),
                      ("keys",None),("values",None),("packed_gate_input",None),
                      ("gate_input",None),("head_scores",None)):
        check(name,size,4 if name=="gate_input" else 16)
    if syms["projection_input"][0]%64 or syms["tile"][1]-syms["tile"][0]!=cap*0x5820:
        raise ValueError("input stride or alignment")
    for name,size in (("jpa_plan",2*(1+3*phases+3+4*g["layers"])),("jpa",60*phases),
                      ("jpa_loads",4),("tb_pk_ap_repairs",4)):
        check(name,size,2 if name=="jpa_plan" else 4)
    lo,hi=syms["hp_second"]
    a,b=split["landing"]
    if (a!=syms["buffer"][0] or b>syms["buffer"][1] or b-a!=65536 or
            not syms["jp_landing_arena"][0]<=lo<hi<=syms["jp_landing_arena"][1]
            or hi-lo!=65536 or (lo|a)%64):
        raise ValueError("unbound landing")
    if value_choice(program)==V_FOLD:
        check("tb_pk_value_parts",1024)
        if list(program.get("v_fold_table",()))!=spans["tb_pk_value_parts"]:
            raise ValueError("V fold table displaced")
    for name,(lo,hi,_) in verify_symbols(nm,strip_choice(program),q4s_choice(program)[0]).items():
        spans[name]=[int(lo,16),int(hi,16)]
    for stem,n in (("tb_pk_ap",816),("tb_pk_rt",504)):
        if stem=="tb_pk_rt" and stem+"_start" not in syms:
            continue
        syms[stem]=[syms[stem+"_start"][0],syms[stem+"_end"][0]]
        check(stem,n)
    for name in ("jpa_prepare","tb_pk_prepare_rsp"):
        check(name,align=4)
    if "jrt_rows" in syms:
        check("jrt_rows",align=4)
    ordered=sorted((a,b,k) for k,(a,b) in spans.items())
    for left,right in zip(ordered,ordered[1:]):
        if left[1]>right[0]:
            raise ValueError(f"live overlap {left[2]}/{right[2]}")
    return spans


def _sites(g):
    for phase in range(1,g["steps"]+2):
        for l in range(g["layers"]):
            for r in ROLES:
                # The predicting tile computes final Q and O only for its last
                # position. Q preparation still serves every unpruned K.
                n=g["tiles"][0] if phase==1 and not (r=="o" and l==g["layers"]-1) else 1
                yield (phase,l,r),n


def _prices(prices,g):
    if prices is None:
        return {},{}
    info=prices.get("workload",prices)
    if (info.get("prompt",info.get("position"))!=g["prompt"] or
            info.get("steps",info.get("cap"))!=g["steps"] or
            prices.get("clock_hz",46875000)!=46875000):
        raise ValueError("preparation price workload mismatch")
    counts=dict(_sites(g))
    def index(rows,*,require_calls):
        result={}
        for row in rows:
            key=row["phase"],row["layer"],row["role"]
            if (type(key[0]) is not int or type(key[1]) is not int or key not in counts
                    or key in result or (require_calls and type(row.get("calls")) is not int)
                    or row.get("calls",counts[key])!=counts[key]):
                raise ValueError("mismatched or duplicate AP price site")
            result[key]=row
        return result
    return (index(prices["rows"],require_calls=True),
            index(prices.get("deferred_candidates",()),require_calls=False))


def _choose(split,cold,waves,g,prices,enabled):
    from codesign.tick_e2e.issue_choice import choose_kernel_schedule
    from activation_choice import _defer
    from planner_build import reconcile_split
    rows,lost=_prices(prices,g)
    result=dict(split)
    if "attention_runs" in split:
        result["attention_runs"]=[dict(r,actions=list(r["actions"])) for r in split["attention_runs"]]
    masks=[[0]*len(ROLES) for _ in range(g["steps"]+1)]
    actions,audit,deferred=[],[],[]
    for key,n in _sites(g):
        phase,l,r=key
        edge=g["edges"][l].get(r) if phase==1 else None
        early=bool(edge and edge["early"])
        base=("cpu","early" if early else "clear")
        alt=("rsp","defer" if early else "clear")
        costs=rows.get(key,{})
        options={base:costs.get("cpu",{})}
        rsp=costs.get("rsp",{})
        # A cold ticket may move only if its price covers the very same
        # request. Never credit loss of an overlap on an unrelated edge.
        displacement=lost.get(key)
        legal=not early and displacement is None
        if early and displacement is not None:
            legal=(displacement["cut"]==edge["cut"] and displacement["bytes"]==edge["bytes"]
                   and all(displacement.get(k,edge[k])==edge[k] for k in
                           ("request","lba","sectors","cart","index","local"))
                   and displacement["project"]==("k" if r=="v" else "v")
                   and displacement["modeled_lost_overlap_ticks"]==rsp.get("sd_ticks"))
        if enabled and legal:
            options[alt]=rsp
        if any(p.get("kernel_ticks")==0 for p in options.values()):
            raise ValueError("empty AP time")
        choice,ticks=choose_kernel_schedule(options,base)
        active=choice==alt
        if active:
            masks[phase-1][ROLES.index(r)] |= 1<<l
            if early:
                _defer(result["attention_runs"][edge["run"]]["actions"],edge["local"])
                deferred.append(dict(edge,phase=phase,layer=l,role=r,sd_ticks=rsp["sd_ticks"]))
        actions.append(dict(phase=phase,layer=l,role=r,calls=n,kernel=choice[0],order=choice[1],
                            loads=n if active else 0,imem_bytes=n*816 if active else 0,
                            dmem_bytes=n*(4992 if r=="v" else 4752) if active else 0,
                            extra_matrix_loads=0))
        audit.append(dict(phase=phase,layer=l,role=r,cpu=ticks[base],rsp=ticks.get(alt),
                          chosen_ticks=ticks[choice]["total_ticks"]))
    after=reconcile_split(result,cold,waves)
    before=g["before"]
    if dict(before,planned_early_sd=before["planned_early_sd"]-len(deferred))!=after:
        raise ValueError("unexpected split transition")
    return dict(g,applicable=True,reason="joined",split=result,actions=actions,audit=audit,
                after=after,deferred=deferred,mode=int(enabled),masks=masks)


def _cpu(split,prompt,steps,policy,reason):
    # Keep the original uninstrumented reader. No overlay, counters or split edit.
    return dict(applicable=False,mode=0,policy=policy,reason=reason,split=split,
                actions=[],audit=[],deferred=[],masks=[],footprint={},prompt=prompt,steps=steps)


def _plan(split,cold,waves,program,description,linked,prices,prompt,steps,policy):
    try:
        if isinstance(waves,dict):
            if waves["layout"][0]!=split["landing"]:
                raise ValueError("unbound attention landing")
            waves=waves["waves"]
        program=program.get("program",program)
        g=_geometry(split,cold,waves,program,description,prompt,steps)
        layout={} if policy=="scout" else _footprint(linked,g,program,split)
        result=_choose(split,cold,waves,g,prices,policy=="selected")
    except (ValueError,TypeError,IndexError,KeyError,AttributeError) as exc:
        return _cpu(split,prompt,steps,policy,str(exc))
    return dict(result,policy=policy,footprint=layout)


def scout(split,cold,waves,program,description,*,prompt,steps):
    """Sizing only. Keep CPU and the original split, with the AP symbols linked."""
    return _plan(split,cold,waves,program,description,None,None,prompt,steps,"scout")


def select_actions(split,cold,waves,program,description,linked,prices,*,prompt,steps,policy="selected"):
    """Inputs are checked documents, pre-AP split, full nm -S text and Count rows.

    The producer must supply strict joined matrix visits (no HP handoffs).
    Missing individual prices retain the CPU. Unsupported bindings leave the
    original CPU reader entirely untouched. Never emit an unchecked AP plan.
    """
    if policy not in ("cpu","selected"):
        raise ValueError("unknown AP policy")
    return _plan(split,cold,waves,program,description,linked,prices,prompt,steps,policy)


def rebind(plan,split,cold,waves,program,description,linked,prices,*,prompt,steps):
    """Recompute on the final linked placement without charging a second deferral."""
    from activation_choice import _early
    if not plan["applicable"]:
        if split!=plan["split"] or (prompt,steps)!=(plan["prompt"],plan["steps"]):
            raise ValueError("unbound CPU fallback")
        return plan
    source=dict(split)
    if "attention_runs" in split:
        source["attention_runs"]=[dict(r,actions=list(r["actions"])) for r in split["attention_runs"]]
    for e in plan["deferred"]:
        actions=source["attention_runs"][e["run"]]["actions"]
        cut=e["local"]
        if _early(actions,cut):
            raise ValueError("lost AP deferral")
        pos=actions.index([cut,"SD_ISSUE",cut,0])
        if pos<2 or actions[pos-2:pos]!=[[cut-1,k,cut-1,0] for k in ("USE","RELEASE")]:
            raise ValueError("changed AP cut")
        actions.insert(pos-2,actions.pop(pos))
    checked=select_actions(source,cold,waves,program,description,linked,prices,
                           prompt=prompt,steps=steps,policy=plan["policy"])
    if not checked["applicable"]:
        raise ValueError("lost AP grant: "+checked["reason"])
    if checked["split"]!=split or any(checked[k]!=plan[k] for k in
            ("prompt","steps","tiles","layers","masks","mode","actions","deferred","edges","audit")):
        raise ValueError("changed AP preparation plan")
    return checked


def compact(plan):
    if not plan["applicable"]:
        raise ValueError("ordinary CPU reader has no AP rows")
    return {k:plan[k] for k in ("mode","masks","layers","steps","prompt")}


def prepare(remote,mac,sdk):
    from activation_choice import prepare as assemble
    assemble(remote,mac,sdk)


def _consume(plan):
    from resident_frequency_build import edit
    import activation_choice as ac
    def array(values):
        return "{"+",".join(map(str,values))+"}"
    early=[0]*3
    masks=[[0]*3 for _ in plan["masks"]]
    for (key,n),a in zip(_sites(plan),plan["actions"],strict=True):
        phase,l,r=key
        if (a["phase"],a["layer"],a["role"],a["calls"])!=(*key,n):
            raise ValueError("changed AP action order")
        op=ROLES.index(r)
        if a["kernel"]=="rsp":
            masks[phase-1][op]|=1<<l
        elif a["kernel"]!="cpu":
            raise ValueError("unknown AP kernel")
        pending=False
        if phase==1 and r in "vo":
            e=plan["edges"][l][r]
            if e["local"]:
                run=plan["split"]["attention_runs"][e["run"]]
                pending=ac._early(run["actions"],e["local"])
        if pending:
            early[op]|=1<<l
        if pending!=(a["order"]=="early") or (pending and a["kernel"]!="cpu"):
            raise ValueError("action conflicts with split ticket")
    if masks!=plan["masks"] or (not plan["mode"] and any(map(any,masks))):
        raise ValueError("changed AP mask")
    # An index is global to jc_attention. A cut is local to this exact JG run.
    # No cross-run ticket is implied by an absolute index alone.
    def coords(k):
        return array(array(layer[r][k] for r in "vo") for layer in plan["edges"])
    phases=plan["steps"]+1
    layers=plan["layers"]
    table=array([plan["mode"],array(map(array,masks)),array(early),coords("index"),coords("local")])
    code=(ac.HERE/"activation_choice.inc").read_text()
    for old,new in (
        ("One b18 attention-preparation","One attention-preparation"),
        ("rsp[4][3], early[3]",f"rsp[{phases}][3], early[3], index[{layers}][2], cut[{layers}][2]"),
        ("JPA_PLAN",table),("jpa[4];",f"jpa[{phases}];"),
        ("phase>4 || layer>=12",f"phase>{phases} || layer>={layers}"),
        ("unsigned layer, unsigned cut, bool early","unsigned index, unsigned cut, bool early"),
        ("    unsigned index=32*layer+cut;",""),
        ("js.chunk->first!=32*layer || js.chunk->count!=32", "js.chunk->first+cut!=index || cut>=js.chunk->count"),
        ("const unsigned cut=(phase==1 && op) ? (op==1 ? 16 : 20) : 0;",
         "const unsigned index=(phase==1 && op) ? jpa_plan.index[layer][op-1] : 0;\n"
         "    const unsigned cut=(phase==1 && op) ? jpa_plan.cut[layer][op-1] : 0;"),
        ("!(layer==11 && op==2) ? 23 : 1",f"!(layer=={layers-1} && op==2) ? {plan['prompt']} : 1")):
        code=edit(code,old,new)
    if code.count("jpa_boundary(layer,cut,early)")!=2:
        raise ValueError("missing AP ticket fences")
    return code.replace("jpa_boundary(layer,cut,early)","jpa_boundary(index,cut,early)")


def apply(unit,data,plan):
    """Call after the existing router pass. Bypass entirely for unbound CPU."""
    if not plan["applicable"]:
        return data
    import activation_choice as ac
    if unit.name!="native.c":
        return ac.apply(unit,data,plan)
    from resident_frequency_build import edit
    h,_=ac._parts()
    anchor="void jva_close(void)\n{"
    data=edit(data,anchor,h+"\n"+_consume(plan)+"\n"+anchor)
    return edit(data,"        jrt_report();","        jrt_report();\n        jpa_report(end);")


_FIELDS="i mode q v o tq tv to loads rep max joined mq mv mo".split()
_AP=re.compile("AP,"+",".join(k+"=(0|[1-9][0-9]{0,9})" for k in _FIELDS))


def validate(lines,plan,steps):
    """Stdlib-only decoder. Validate actual roles/masks through early stop."""
    if not isinstance(lines,(list,tuple)) or not all(isinstance(s,str) for s in lines):
        raise ValueError("expected text lines")
    mode,bits=plan.get("mode"),plan.get("masks")
    cap,layers,prompt=(plan.get(k) for k in ("steps","layers","prompt"))
    if (any(type(n) is not int for n in (mode,steps,cap,layers,prompt))
            or mode not in (0,1) or not 0<=steps<=cap or layers!=12 or
            prompt<1 or prompt+cap+1>128 or not isinstance(bits,list) or len(bits)!=cap+1 or
            any(not isinstance(t,list) or len(t)!=3 or any(type(v) is not int or
                not 0<=v<1<<(layers*mode) for v in t) for t in bits)):
        raise ValueError("bad AP workload, mode or masks")
    src=[s.removesuffix("\n").removesuffix("\r") for s in lines]
    ends=[i for i,s in enumerate(src) if re.match("^[A-Z0-9]+,IDS,",s)]
    if len(ends)!=1:
        raise ValueError("expected IDS")
    stop=ends[0]
    prefix=src[stop].partition(",")[0]+","
    start=stop-steps-1
    if (start<1 or not src[start-1].startswith(prefix+f"RID,l={layers-1},") or
            [i for i,s in enumerate(src) if s.startswith(prefix+"AP")]!=list(range(start,stop))):
        raise ValueError("AP block order")
    rows=[]
    for phase,line in enumerate(src[start:stop],1):
        m=_AP.fullmatch(line[len(prefix):])
        if not m:
            raise ValueError("bad AP fields")
        row=dict(zip(_FIELDS,map(int,m.groups())))
        counts=[0]*3
        calls=[0]*3
        selected=bits[phase-1]
        for l in range(layers):
            for op in range(3):
                n=prompt if phase==1 and not (op==2 and l==layers-1) else 1
                counts[op]+=n
                if selected[op]&(1<<l):
                    calls[op]+=n
        expected=dict(i=phase,mode=mode,q=counts[0],v=counts[1],o=counts[2],loads=sum(calls),
                      joined=sum(counts),mq=selected[0],mv=selected[1],mo=selected[2])
        if (max(row.values())>0xffffffff or any(row[k]!=v for k,v in expected.items()) or
                not min(row["tq"],row["tv"],row["to"]) or
                not (row["max"]<=96 and row["max"]<=row["rep"]<=calls[1]*row["max"])):
            raise ValueError("AP receipt differs from selected preparation")
        rows.append(row)
    return dict(clean_lines=list(lines[:start])+list(lines[stop:]),rows=rows)
# Author · rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
