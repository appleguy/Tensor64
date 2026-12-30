"""Opt-in b18 Q6D preparation actions. Emit through the ordinary split loader.

Pass the original pre-choice bundle and Sim's disjoint per-boundary prices to
select. Bind the returned split before ordinary placement/cache lowering. Apply
the source pass last, after the router. No device or reader entry point here.
"""
import json
from pathlib import Path
import re


HERE = Path(globals().get("__file__", ".")).resolve().parent
DIGEST = "9d72990f84bf2812d2b4526fa26f8b1c7945e642e461a37b4045c1bedd138b73"
ROLES = "qvo"  # K consumes Q's prepared vector without another call.
CUT = {"v": 16, "o": 20}
SITES = tuple((phase, layer, role) for phase in range(1, 5)
              for layer in range(12) for role in ROLES)


def _calls(phase, layer, role):
    return 1 if phase > 1 or (layer == 11 and role == "o") else 23


def _tables(bundle_path):
    """Constrain this pass to the deployed four-credit, single-tile workload."""
    import joint_imem_v8
    import planner_build
    path = Path(bundle_path)
    bundle = json.loads(path.read_text())
    paths = {k: path.parent / v for k, v in bundle["inputs"].items()}
    def read(name):
        return json.loads(paths[name].read_text())
    whole, split, cold = map(read, ("whole-schedule", "split-schedule", "cold-schedule"))
    if (whole.get("matrix_handoffs") or len(whole["rolling_pages"]) != 4 or
            split.get("active_demand") or not bundle.get("strict_tickets") or
            whole["image"] != split["image"] or split["image"] != cold["image"] or
            split["landing"] != cold["landing"]):
        raise ValueError("requires joined matrices and the single-tile four-credit split")
    desc, program = map(read, ("model-description", "imem-plan"))
    joint_imem_v8.load(paths["imem-plan"], desc)  # verifies every visit and drain
    program = program.get("program", program)
    if (program.get("q6_down_backing") != "scheduled" or len(desc["attention"]) != 12
            or not any(p["id"] == "head" and p["rule"] == "head_begin"
                       and p["address"] == 2048 and p["load"] for p in program["pages"])
            or any(p["address"] + p["size"] > 2048 for p in program["pages"] if p["id"] != "head")):
        raise ValueError("incompatible IMEM owner or head reload")
    waves = read("token-waves")["waves"]
    before = planner_build.reconcile_split(split, cold, waves)
    groups = {(g["layer"], g["role"]): g for g in cold["groups"]}
    runs = split["attention_runs"]
    if len(runs) != 12 or [r["layer"] for r in runs] != list(range(12)):
        raise ValueError("expected one ordered attention run per layer")
    for layer, run in enumerate(runs):
        if (run["first"], run["count"], "".join(run.get("roles", "qkvo"))) != (0, 32, "qkvo"):
            raise ValueError("requires full Q/K/V/O T4 run")
        for i, (role, bands) in enumerate(zip("qkvo", (12, 4, 4, 12))):
            w = waves[4*layer+i]
            g = groups[layer, role]
            shape = desc["attention"][layer][role]
            valid, padded, fmt = (52224, 52224, 3) if role=="v" else (28416, 28672, 1)
            if ((w["layer"], w["role"], len(w["packets"])) != (layer, role, bands) or
                    tuple(shape[k] for k in ("lookup_role","bands","rows","cols","format")) !=
                    (i+1, bands, 64, 768, fmt)):
                raise ValueError("changed attention role or band geometry")
            for n,(p,t) in enumerate(zip(g["requests"], w["packets"], strict=True)):
                if ((p["id"], p["role"], p["ordinal"], p["row"], p["lba"], p["cart"],
                     p["valid_bytes"], p["pi_bytes"], p["sectors"]*512) !=
                    (f"cold.{layer}.{role}.{n}", role, n, 64*n, t["lba"], t["source"],
                     valid, padded, padded) or
                    (t["row"], t["rows"], t["valid"], t["bytes"]) != (64*n,64,valid,padded)):
                    raise ValueError("cold and resident extent disagreement")
    return split, cold, waves, before


def _early(rows, cut):
    return rows.index([cut,"SD_ISSUE",cut,0]) < rows.index([cut-1,"USE",cut-1,0])


def _defer(rows, cut):
    # js_release pauses at this exact issue when consumed. js_cold resumes it
    # after the next matrix's preparation. Keep every other row in place.
    pos = rows.index([cut,"SD_ISSUE",cut,0])
    i = cut-1
    if rows[pos-1:pos+4] != [[i,"PI_JOIN_RESTORE",i,0], [cut,"SD_ISSUE",cut,0],
                             [i,"USE",i,0], [i,"RELEASE",i,0], [cut,"SD_READY",cut,0]]:
        raise ValueError("ineligible split cut")
    rows.insert(pos+2,rows.pop(pos))


def _index(rows):
    records = {}
    for row in rows:
        key = row["phase"],row["layer"],row["role"]
        if (type(key[0]) is not int or type(key[1]) is not int or
                key not in SITES or key in records):
            raise ValueError("invalid or duplicate preparation price")
        records[key] = row
    return records


def select(bundle_path, prices, *, enable=True):
    """Prices cover all calls at one (phase,layer,role), in Count.

    kernel_ticks includes all AP preparation, cache, 816-byte uploads, repairs
    and joins. sd_ticks covers only newly exposed wait. Incremental reloads
    belong in other_ticks. Drains and the head's unconditional reload are
    already paid. Unknown, tied or disabled alternatives retain the CPU order.
    """
    import planner_build
    from codesign.tick_e2e.issue_choice import choose_kernel_schedule
    if type(enable) is not bool:
        raise ValueError("expected enable boolean")
    split, cold, waves, before = _tables(bundle_path)
    if prices is None:
        prices = {}
    if prices.get("clock_hz",46875000) != 46875000:
        raise ValueError("expected CP0 Count")
    by_site = _index(prices.get("rows", ()))
    expected = _index(prices.get("deferred_candidates", ()))
    actions, audit = [], []
    for phase, layer, role in SITES:
        key = phase,layer,role
        count = _calls(*key)
        rows = split["attention_runs"][layer]["actions"]
        pending = phase==1 and role in CUT and _early(rows,CUT[role])
        controls = by_site.get(key,{})
        cpu = "cpu", "early" if pending else "clear"
        rsp = "rsp", "defer" if pending else "clear"
        options = {cpu:controls.get("cpu",{})}
        candidate = controls.get("rsp",{})
        if key in expected:
            e = expected[key]
            if (not pending or (e["cut"],e["project"],e["bytes"]) !=
                    (CUT[role],"k" if role=="v" else "v",52224 if role=="v" else 28672) or
                    candidate.get("sd_ticks") not in (None,e["modeled_lost_overlap_ticks"])):
                raise ValueError("deferred price does not match T4 cut")
        if enable and (not pending or "deferred_candidates" not in prices or key in expected):
            options[rsp] = candidate
        for costs in options.values():
            if costs.get("kernel_ticks")==0:
                raise ValueError("empty preparation wall")
        choice, costs = choose_kernel_schedule(options,cpu)
        active = choice == rsp
        if active and pending:
            _defer(rows,CUT[role])
        action = dict(phase=phase, layer=layer, role=role, calls=count,
                      kernel=choice[0], order=choice[1], loads=count if active else 0,
                      imem_bytes=count*816 if active else 0,
                      dmem_bytes=count*(4992 if role=="v" else 4752) if active else 0,
                      extra_matrix_loads=0)
        actions.append(action)
        audit.append(dict(phase=phase,layer=layer,role=role,cpu=costs[cpu],
                          rsp=costs.get(rsp),chosen_ticks=costs[choice]["total_ticks"]))
    after = planner_build.reconcile_split(split,cold,waves)
    if dict(before,planned_early_sd=before["planned_early_sd"]-
            sum(a["order"]=="defer" for a in actions)) != after:
        raise ValueError("changed unrelated split work")
    return dict(mode=int(enable),split=split,actions=actions,audit=audit,before=before,after=after)


def masks(plan):
    """Actual RSP choices by phase, then Q/V/O, with bit i for layer i."""
    ans = [[0]*3 for _ in range(4)]
    if type(plan["mode"]) is not int or plan["mode"] not in (0,1):
        raise ValueError("invalid AP mode")
    for site, action in zip(SITES,plan["actions"],strict=True):
        phase,layer,role = site
        if site != tuple(action[k] for k in ("phase","layer","role")) or action["calls"]!=_calls(*site):
            raise ValueError("unexpected AP site")
        active = action["kernel"]=="rsp"
        cross = phase==1 and role in CUT
        early = cross and _early(plan["split"]["attention_runs"][layer]["actions"],CUT[role])
        if ((action["kernel"],action["order"]) not in
                (("cpu","early"),("cpu","clear"),("rsp","defer"),("rsp","clear")) or
                early != (action["order"]=="early") or
                (action["order"]=="defer" and not cross) or (active and not plan["mode"])):
            raise ValueError("unexecutable AP/split order")
        if active:
            ans[phase-1][ROLES.index(role)] |= 1<<layer
    return ans


def prepare(remote,mac,sdk):
    from joint_imem_v8 import assemble_payload
    assemble_payload(remote,mac,sdk,"activation",(HERE/"activation.S").read_text(),DIGEST)


def compact(plan):
    return dict(mode=plan["mode"], masks=masks(plan))


def _parts():
    from resident_frequency_build import edit
    h = (HERE/"activation.h").read_text().replace('#include "packed_kernels.h"', '')
    c = (HERE/"activation.c").read_text().split('#include "activation.h"',1)[1]
    c = edit(c,'if (!size || size > 4096-AP_PC','if (size!=816 || size > 4096-AP_PC')
    c = edit(c,'    AP_MARK(loaded);','    ++jpa_loads;\n    AP_MARK(loaded);')
    return '#define TB_PK_AP_AUDIT\n'+h, '\nvolatile unsigned jpa_loads;\n'+c


def _consume(plan):
    def array(items):
        return "{"+",".join(map(str,items))+"}"
    early = [0]*3
    for action in plan["actions"]:
        if action["order"]=="early":
            early[ROLES.index(action["role"])] |= 1<<action["layer"]
    table = array([plan["mode"],array(map(array,masks(plan))),array(early)])
    return (HERE/"activation_choice.inc").read_text().replace("JPA_PLAN",table)


def apply(unit,data,plan):
    """Source pass after placement, Q6D, observation and router lowering."""
    from resident_frequency_build import edit
    if unit.name=="embed.S":
        return data+'\n#define TB_PK_AP_BIN "build/activation.bin"\n'+(HERE/"activation_embed.S").read_text()
    if unit.name=="packed_kernels.c":
        h,c = _parts()
        return data+'\n'+h+c
    if unit.name=="native.c":
        h,_ = _parts()
        anchor = "void jva_close(void)\n{"
        data = edit(data,anchor,h+'\n'+_consume(plan)+'\n'+anchor)
        return edit(data,"        jrt_report();","        jrt_report();\n        jpa_report(end);")
    if unit.name=="tinybrain.c":
        anchor = 'static int project_matrix('
        data = edit(data,anchor,'''extern bool jpa_prepare(struct tb_pk_sp *,struct tb_pk_input *,enum tb_pk_format,const float *,unsigned,unsigned);
_Static_assert(V8_ATTN_Q==1 && V8_ATTN_K==2 && V8_ATTN_V==3 && V8_ATTN_O==4, "AP roles");
_Static_assert(sizeof(struct tb_pk_input)==1680 && _Alignof(struct tb_pk_input)>=16, "AP layout");
'''+anchor)
        return edit(data,'            if (!tb_pk_prepare(&projection_input[i],f,jobs[i].in,cols)) goto fault;',
                    '''            if (!(down ? tb_pk_prepare(&projection_input[i],f,jobs[i].in,cols)
                          : jpa_prepare(&packed_sp,&projection_input[i],f,jobs[i].in,layer,role))) goto fault;''')
    return data


_FIELDS = "i mode q v o tq tv to loads rep max joined mq mv mo".split()
_AP = re.compile("AP,"+",".join(k+"=(0|[1-9][0-9]{0,9})" for k in _FIELDS))


def validate(lines,plan,steps):
    """Validate only AP, leaving all other lines to the linked joint verifier."""
    if "actions" in plan:
        plan = compact(plan)
    mode, bits = plan.get("mode"),plan.get("masks")
    if (type(mode) is not int or mode not in (0,1) or type(steps) is not int or not 0<=steps<=3
            or not isinstance(bits,list) or len(bits)!=4 or any(
                not isinstance(t,list) or len(t)!=3 or any(type(n) is not int or not 0<=n<=4095*mode
                for n in t) for t in bits)):
        raise ValueError("bad AP mask or step count")
    if not isinstance(lines,(list,tuple)) or not all(isinstance(s,str) for s in lines):
        raise ValueError("expected text lines")
    src = [s.removesuffix("\n").removesuffix("\r") for s in lines]
    ids = [i for i,s in enumerate(src) if re.match(r"^[A-Z0-9]+,IDS,",s)]
    if len(ids)!=1:
        raise ValueError("expected one IDS")
    stop = ids[0]
    prefix = src[stop].partition(",")[0]+","
    first = stop-steps-1
    if (first<1 or not src[first-1].startswith(prefix+"RID,l=11,") or
            [i for i,s in enumerate(src) if s.startswith(prefix+"AP")]!=list(range(first,stop))):
        raise ValueError("AP must follow final RID and precede IDS")
    rows = []
    for phase,s in enumerate(src[first:stop],1):
        m = _AP.fullmatch(s[len(prefix):])
        if not m:
            raise ValueError("bad AP fields")
        r = dict(zip(_FIELDS,map(int,m.groups())))
        selected = bits[phase-1]
        calls = [sum(_calls(phase,l,role) for l in range(12) if mask & (1<<l))
                 for role,mask in zip(ROLES,selected)]
        q,v,o = (276,276,254) if phase==1 else (12,12,12)
        expected = dict(i=phase,mode=mode,q=q,v=v,o=o,loads=sum(calls),joined=q+v+o,
                        mq=selected[0],mv=selected[1],mo=selected[2])
        if (any(v>0xffffffff for v in r.values()) or any(r[k]!=v for k,v in expected.items())
                or not min(r["tq"],r["tv"],r["to"]) or
                not (r["max"]<=96 and r["max"]<=r["rep"]<=calls[1]*r["max"])):
            raise ValueError("AP action or counter mismatch")
        rows.append(r)
    return dict(clean_lines=list(lines[:first])+list(lines[stop:]),rows=rows)
# Author · rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
