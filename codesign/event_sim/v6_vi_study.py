"""Score frozen .13.3 transport and compare legal placements on fixed8 v6."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

from .sc64_tail.vi_transport import score
from .v6_discovery import inputs as prices
from .v6_schedule import MS, Service, summarize, read_trace
from .v6_search_adapter import Model
from .v6_vi import BAND, HALF, MIB, ORIGINS, Placement, QUARTETS, choices
from .v6_window import TICKS, attention, window

PHASES = (0,64,128,146,148,196,256,320,384,402,430,480,524)


def inputs(root):
    def read(path):
        return json.loads((root/path).read_text())
    folder = "console-cycle-20261227/"
    pair = folder+"v6/vi-origin/"
    fit = read("v6-window-transport-20261227/transport.json")["fit"]
    measurements = read(pair+"score.json")
    tracked = {}
    for name,key,origin in zip(("near","far"),("origin","far"),ORIGINS):
        data = read(pair+key+"/comparison.json")
        held = score(data,fit)
        if len(held["cases"])!=8 or any(c["origin"]!=origin for c in held["cases"]):
            raise ValueError("expected two matched origin arms")
        cells = {}
        for c in held["cases"]:
            arm = c["case"].split("_")[0]
            cells.setdefault(arm,[]).append(sum(p["predictions"]["origin"]["elapsed"]
                                                   for p in c["rows"] if p["band"]<4))
        predicted = sum(sign*mean(cells[k]) for sign,k in
                        ((1,"high196"),(-1,"low196"),(-1,"high430"),(1,"low430")))
        tracked[name] = dict(origin=origin,metrics=held["metrics"],predicted=predicted,
                             measured=measurements[name]["contrast"]["wire"]["interaction"],
                             heads=[c["first_head"] for c in data["cases"]])
    plans = read(folder+"search/baseline/full.json")["folds"]
    control = [dict(i=f["hold"], **f["data"]["full_usb"]["fixed8"]) for f in plans]
    old = read("chain-resident-measured/comparison.json")["cases"][1]["buffers"]
    slots = [a & 0x1fffffff for a in old["addresses"]]
    return dict(fit=fit,control=control,tracked=tracked,observed=measurements["effect"],
                previous=slots,**prices(root))


def candidate_pairs(fit, origin, previous):
    bases = sum(QUARTETS,())
    areas = tuple((a-16,a+BAND+16) for a in bases)
    groups = {}
    for p in choices(fit,origin,bases,areas):
        key = "".join("L" if a<MIB*2 else "H" for a in p.slots)
        groups.setdefault(key,[]).append(p)
    # .282 is a different guest. Explicit prior only, with its own slot arenas.
    groups["prior282"] = [Placement(fit,origin,tuple(previous),
                            tuple((a-16,a+BAND+16) for a in previous),prior=True)]
    return groups


def grid(model, service, groups):
    """Same entry phase for a layer in isolation. Four cart phases repeat."""
    pi = model.transport[service.name]
    media = model.media[service.name]["8"]
    cases = {}
    for name,pairs in groups.items():
        # All pairs in a group have identical affected bytes per fragment.
        p = pairs[0]
        rows = []
        for phase in PHASES:
            for i in range(4):
                base = model._attention(service.name)[i]
                plan = attention(i,pi,placement=p,phase_count=phase*HALF)
                if phase==196 and i==0:
                    example = plan["transfers"]
                deltas,late = [],[]
                for stress in TICKS:
                    ref = window(service,base,8,stress,endpoints=media)
                    w = window(service,plan,8,stress,endpoints=media)
                    deltas.append(w["count"]-ref["count"])
                    late.append(w["late"])
                rows.append(dict(phase=phase,layer=i,wire=sum(q["extra"] for q in plan["transfers"]),
                                 body=plan["count"]-base["count"],exposed=deltas,late=late))
        cases[name] = dict(pairs=len(pairs),slots=p.slots,matched=p.matched,example=example,
                           wire=summarize([r["wire"] for r in rows]),
                           body=summarize([r["body"] for r in rows]),rows=rows,
                           exposed={k:summarize([r["exposed"][j] for r in rows])
                                    for j,k in enumerate(TICKS)})
    return cases


def replay(model, folds, refs, service, phase=None):
    totals,wires,late,changes = [],[],0,[]
    wraps = useful = peak_ram = 0
    for fold,spec in folds:
        plan = spec["plan"]
        n = len(fold["steps"])
        if phase is not None:
            plan = dict(plan,entry_counts=[phase*HALF]*n)
        output = model.replay(fold,plan,service)
        saved = spec["runs"][service]
        if (output["wraps"], output["useful_bytes"], output["wasted_bytes"]) != (
                saved["ring_wraps"],saved["used"],saved["wasted"]):
            raise ValueError("fixed8 trace or publication diverged")
        wraps += output["wraps"]
        useful += output["useful_bytes"]
        peak_ram = max(peak_ram,output["rdram"])
        for ticks,fixed,baseline,layers in zip(output["ticks"],refs[spec["i"]],saved["wall"],
                                                output["layers"],strict=True):
            total = ticks+fixed
            # The fixed reference includes half-Count medians. Compare the
            # original .11 wall expression without rounding it to whole ticks.
            delta = total*MS-baseline
            if phase is None and delta:
                raise ValueError(f"fixed8 {service} fold {spec['i']} delta {delta} ms")
            totals.append(total*MS)
            changes.append(delta)
            wires.append(sum(a.get("wire_extra",0) for a in layers)*MS)
            late += sum(a["late"] for a in layers)
    return dict(wall_ms=summarize(totals),delta_ms=summarize(changes),wire_ms=summarize(wires),
                late=late,steps=len(totals),wraps=wraps,useful=useful,ram=peak_ram)


def study(stream, data):
    arms,_ = read_trace(stream)
    services = [Service(**dict(row,pi={int(k):v for k,v in row["pi"].items()}))
                for row in data["services"]]
    args = (list(arms[8,"free"].values()),services,data["transport"])
    media = data["media"]["r"]
    base = Model(*args,media=media)
    folds = [(base.fold(s["i"],tuple(s["pins"])),s) for s in data["control"]]
    result = dict(tracked=data["tracked"],observed=data["observed"],profiles={},metrics={})
    metrics = result["metrics"]
    for key,t in data["tracked"].items():
        metrics[key+"_mae"] = t["metrics"]["origin_all_elapsed_mae"]
        metrics[key+"_wire"] = t["measured"]
        metrics[key+"_forecast"] = t["predicted"]
    for service in services:
        s = service.name
        refs = data["reference"]["full_usb"][s]
        profile = result["profiles"][s] = dict(default=replay(base,folds,refs,s))
        for label,origin in zip(("near","far"),ORIGINS):
            groups = candidate_pairs(data["fit"],origin,data["previous"])
            table = grid(base,service,groups)
            valid = [k for k,v in table.items() if v["matched"]]
            rank = min(valid,key=lambda k:(table[k]["body"]["mean"],table[k]["body"]["worst"]))
            profile[label] = dict(grid=table,best=rank,
                                  pairs=sum(len(groups[k]) for k in valid))
            # Near LL and every far pair lie outside the display MiB. A full
            # matched LL replay checks baseline equality, also for far HH.
            runs = profile[label]["runs"] = {}
            for k in (("LL","LH","HL","HH","prior282") if label=="near" else ("HH",)):
                model = Model(*args,media=media,placement=groups[k][0])
                runs[k] = {}
                for phase in ((196,430) if label=="near" and k!="LL" else (196,)):
                    r = replay(model,folds,refs,s,phase)
                    runs[k][phase] = r
                    prefix = f"{s}_{label}_{k}_{phase}"
                    metrics[prefix+"_delta_ms"] = r["delta_ms"]["mean"]
                    metrics[prefix+"_wire_ms"] = r["wire_ms"]["mean"]
                    metrics[prefix+"_p95_ms"] = r["wall_ms"]["p95"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(study(sys.stdin,inputs(parser.parse_args().root))))


if __name__ == "__main__":
    main()
