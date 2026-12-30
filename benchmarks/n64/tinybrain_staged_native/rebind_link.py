"""Move an existing V6 action stream to a new instrumentation link."""
import json
import os
from pathlib import Path

import joint_precision_v8 as precision
import joint_whole_schedule
import planned_session


def scout(bundle, out, q4s=None, *, q6_down=False, comparison=None, objective="answer"):
    """Replay a different code image without inheriting upload costs or addresses."""
    from planner_build import options
    import joint_imem_v8 as imem
    options(bundle)
    document = json.loads(bundle.read_text())
    paths = {k:(bundle.parent/p).resolve() for k,p in document["inputs"].items()}
    if q4s == "auto":
        from plan_measurements import exported_plan, variant_proposal
        if comparison is None:
            raise ValueError("automatic selection needs matched measurements")
        context = dict(plan=exported_plan(paths), route_cpu=document.get("route_cpu"),
                       observed=document.get("observe", False), workload=document.get("workload_info"))
        variants = comparison["images"]
        if any(imem.Q4S_ARTIFACTS[k][1] != digest for k,digest in variants.items()):
            raise ValueError("measured image changed")
        q4s = variant_proposal(comparison, context, variants, objective=objective)
        if q4s is None:
            raise ValueError("different workload or schedule for measured Q4 comparison")
    description = json.loads(paths["model-description"].read_text())
    old = imem.load(paths["imem-plan"], description)
    source = json.loads(paths["imem-plan"].read_text())
    previous = source.get("program", source)
    variant = old.q4s_backing if q4s is None else q4s
    program = planned_session.resize_program(description, previous, old.strip_backing, variant,
                                             q6_down="scheduled" if q6_down else None)
    program.update(rebound_from=old.q4s_backing, scope="fixed placement, kernel wall unpriced")
    out.mkdir(parents=True)
    paths["imem-plan"] = out/"program.json"
    paths["imem-plan"].write_text(json.dumps(program)+"\n")
    imem.load(paths["imem-plan"], description)
    return _emit(bundle, document, paths, out)


def bind(bundle, link, out, *, before_emit=None):
    from planner_build import options
    options(bundle)
    document = json.loads(bundle.read_text())
    paths = {k:(bundle.parent/p).resolve() for k,p in document["inputs"].items()}
    def read(key):
        return json.loads(paths[key].read_text())
    mixed = read("mixed-issue-plan")
    old = precision.symbols((paths["mixed-issue-plan"].parent/mixed["linked"]).read_text())
    text = link.read_text()
    new = precision.symbols(text)

    def span(name, interval):
        lo, hi = old[name]
        base, end = new[name]
        a,b = interval
        if hi-lo != end-base or not lo <= a < b <= hi:
            raise ValueError(f"changed or unbound range for {name}")
        return [base+a-lo,base+b-lo]

    def layout(row):
        first,second = row
        return [span("buffer",first),span(precision.ARENA,second)]

    dense = read("token-waves")
    whole = read("whole-schedule")
    policy = read("placement")
    plan = read("precision-plan")
    # The original scout declared a provisional alias. The selected offset
    # within the arena belongs to the actual precision plan.
    offset = plan["homes"][precision.LANDING][0]-old[precision.ARENA][0]
    for name, interval in plan["homes"].items():
        if span(precision.ARENA,interval) != list(new[name]):
            raise ValueError("changed physical envelope")
        plan["homes"][name] = list(new[name])
    precision.verify_link(text,None,scout_offset=offset)
    target = layout(mixed["layout"])
    if target[1] != list(new[precision.LANDING]):
        raise ValueError("selected landing moved inside its arena")
    scratch = new["scratch"][0]+64
    joint_whole_schedule.verify_link(text,scratch,whole["native_capacity"])
    bases = {old["scratch"][0]+64:scratch}
    for before,after in zip(mixed["layout"],target,strict=True):
        bases[before[0]] = after[0]
    for obj in (dense,whole,mixed):
        obj["layout"] = layout(obj["layout"])
    for obj in (policy,whole):
        for group in [*obj["groups"],*obj.get("bootstrap",[])]:
            for req in group["requests"]:
                req["ram"] = bases[req["ram"]]
    for row in policy["selection"]["rows"]+dense["audit"]["rows"]:
        row["windows"] = layout(row["windows"])
    for wave in dense["waves"]:
        wave["holds"] = [[*span("tile",(a,b)),end] for a,b,end in wave["holds"]]
    mixed["linked"] = str(link.resolve())
    updated = {"placement":policy,"token-waves":dense,"whole-schedule":whole,
               "mixed-issue-plan":mixed,"precision-plan":plan}
    for key in ("cold-schedule","split-schedule"):
        if key in paths:
            data = read(key)
            data["landing"] = span("buffer",data["landing"])
            updated[key] = data
    out.mkdir(parents=True)
    if "history-plan" in paths:
        history = read("history-plan")
        paths["history-plan"] = planned_session.history(history["demand"],link,out)
        if planned_session.read_history(paths["history-plan"]).capacity != history["selected"]["capacity"]:
            raise ValueError("history capacity changed")
    paths["imem-plan"] = planned_session.rebind(paths["imem-plan"],read("model-description"),link,out)
    for key,data in updated.items():
        paths[key] = out/(key+".json")
        paths[key].write_text(json.dumps(data)+"\n")
    if before_emit is not None:
        before_emit(paths)
    return _emit(bundle, document, paths, out)


def _emit(bundle, document, paths, out):
    from planner_build import options
    document["inputs"] = {k:os.path.relpath(v,out) for k,v in paths.items()}
    for key in ("workload","binding"):
        if key in document:
            document[key] = os.path.relpath(bundle.parent/document[key],out)
    if "dense_backing" in document:
        for key in ("manifest","source"):
            document["dense_backing"][key] = os.path.relpath(bundle.parent/document["dense_backing"][key],out)
    document.pop("reference_rom",None)
    result = out/"bundle.json"
    result.write_text(json.dumps(document,indent=2)+"\n")
    options(result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("link",type=Path,nargs="?")
    parser.add_argument("out",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scout-q4s", choices=("q","qi","qw","auto"))
    mode.add_argument("--scout-q6-down", action="store_true")
    parser.add_argument("--comparison",type=Path,help="matched image measurements for auto")
    parser.add_argument("--objective",choices=("answer","decode"),default="answer")
    args = parser.parse_args()
    scouting = args.scout_q4s is not None or args.scout_q6_down
    if scouting == (args.link is not None):
        parser.error("provide a link or select a scout")
    if (args.scout_q4s == "auto") != (args.comparison is not None):
        parser.error("--scout-q4s auto and --comparison must be supplied together")
    table = json.loads(args.comparison.read_text()) if args.comparison else None
    print(scout(args.bundle,args.out,args.scout_q4s,q6_down=args.scout_q6_down,
                comparison=table,objective=args.objective) if scouting
          else bind(args.bundle,args.link,args.out))

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
