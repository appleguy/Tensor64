"""One RDRAM calibration from observer B and 1 KiB D; score the other arms once."""
import argparse
from fractions import Fraction
import json
from math import ceil
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory

from observer import install_measured
from r7 import Model, comparisons, dma_parts, evaluate, point
from r8 import COUNT, PS_PER_COUNT, compact as compact_abc, r8_calibration
from reground import R7_CASES, prospective

SOURCE = "observer console B and 1 KiB D, 2026-12-31 r8"
TYPES = {"fill": ("refill", 16, "read", "fill"),
         "writeback": ("writeback", 16, "write", "wb"),
         "uncached": ("uncached", 4, "read", "uc")}
CYCLE_COUNT = Fraction(3, 4)


def compact_d(path):
    groups = {}
    for line in path.read_text().splitlines():
        if "OBS1,SAMPLE" not in line:
            continue
        row = dict(re.findall(r"(\w+)=([^,\s]+)", line))
        if row["ok"] != "1" or not row["id"].startswith("d_"):
            raise ValueError("unexpected observer D record")
        groups.setdefault(row["id"], []).append(row)
    if len(groups) != 8 or any(len(rows)!=32 for rows in groups.values()):
        raise ValueError("expected 256 checked D samples")

    def lap(row, start, end):
        return (int(row[end])-int(row[start])) & 0xffffffff

    result = {}
    for key, rows in groups.items():
        out = result.setdefault(key,{})
        for metric, start, end in (("cpu","cpu0","cpu1"),("pi0","pi0","irq0"),
                                   ("pi1","pi1","irq1"),("sp","sp0","spirq"),
                                   ("cpu_start","origin","cpu0"),("sp_start","origin","sp0")):
            vals = [lap(r,start,end) for r in rows]
            out[metric] = [min(vals), mean(vals), max(vals)]
        out["irq_in_cpu"] = mean(int(row["irq_in_cpu"]) for row in rows)
    return result


def span_delta(upper, lower, count):
    return [(upper[0]-lower[2])/count, (upper[1]-lower[1])/count, (upper[2]-lower[0])/count]


def prices(b, d, output):
    entry = dict(path="work/grounding/probes/observer-r8.log", build="215950c77b02",
                 cartridge_image="r8", date="2026-12-31")
    other = dict(entry, path="work/grounding/probes/observer-d-r8.log",build="d5a3491b5629")
    rows = []

    def price(id, samples, unit, conditions, runs, derivation):
        lo, value, hi = samples
        rows.append(dict(id=id, value=value, unit=unit, conditions=conditions, runs=runs,
                         method="derived", derivation=derivation, spread=dict(low=lo,high=hi),
                         valid_levels=[2], replaces=None))

    for kind,(label,width,_,tag) in TYPES.items():
        prefix = f"b_{tag}"
        n = (16384 if label=="refill" else 4096)//width
        for suffix,active in (("pi",(True,False)),("sp",(False,True)),("both",(True,True))):
            price(f"cpu_{label}_added_{suffix}",span_delta(b[f"{prefix}_{suffix}"]["cpu"],b[prefix]["cpu"],n),
                  "Count/access", dict(access=label,access_bytes=width,pi=active[0],sp=active[1],
                                       same_bank=True,vi=False,pi_tuple="000f0028"),
                  [entry], "B mixed CPU minus B solo, divided by executed accesses")
        price(f"sp_added_by_cpu_{label}", span_delta(b[f"{prefix}_sp"]["sp"],b["c_sp"]["sp"],n),
              "Count/access", dict(access=label,access_bytes=width,pi=False,sp=True,same_bank=True,
                                 vi=False,sp_dma_bytes=4096,sp_rounds=128),
              [entry], "B SP callback minus C SP callback; same handler and train")
        price(f"pi_added_by_sp_cpu_{label}",span_delta(b[f"{prefix}_both"]["pi0"],b[f"{prefix}_pi"]["pi0"],131072),
              "Count/byte",dict(access=label,pi=True,sp=True,same_bank=True,vi=False,
                                pi_bytes=131072,pi_tuple="000f0028"),
              [entry], "B with the same CPU loop and one PI transfer; SP added")
        if kind!="fill":
            # Both CPU and PI move. This is the aggregate topology delta.
            a,b_arm=d[f"d_1k_same_{tag}"],d[f"d_1k_split_{tag}"]
            price(f"sp_added_same_bank_{label}_1k",span_delta(a["sp"],b_arm["sp"],n),
                  "Count/access",dict(access=label,access_bytes=width,sp=True,pi=True,same_bank=True,
                                      diff="CPU and PI both moved relative to SP",vi=False,sp_dma_bytes=1024),
                  [other],"D same minus split divided by total CPU accesses; approximate exposure for uncached")
    # PI is a 2 KiB diagnostic distinct from the 128 KiB streaming prices.
    price("pi_added_by_sp_2k",span_delta(b["c_both"]["pi0"],b["c_pi_irq"]["pi0"],2048),
          "Count/byte",dict(pi=True,sp=True,same_bank=True,vi=False,pi_bytes=2048,pi_tuple="000f0028"),
          [entry],"C matched PI callback intervals during register spin")
    output.write_text(json.dumps(dict(schema="ground.machine.v1",id="observer-r8.level2",
                                     clocks={"count_hz":COUNT},prices=rows,
                                     notes="Observed sample extrema; no estimator of out-of-domain spread. "
                                           "Condition-matched exposed costs are alternatives to detailed grants."),indent=2)+"\n")


def install(model, profile):
    model.sp_service = ("wire", Fraction(profile["sp_cycles_per_command"]))
    occupancy = profile["accesses"]
    def reopen_price(value, total_range):
        price = point(value,SOURCE+"; effective same-bank residual after standard row changes")
        price.update(low=0, high=max(value,total_range),
                     range_scope="shared D placement residual before assigning nominal row costs or directions")
        return price

    model.machine["detail"]["rdram"]["cpu_sp_reopen"] = {
        key: {who+"_cycles":reopen_price(value,row.get("reopen_budget_cycles",value))
              for who,value in row["reopen_cycles"].items()} for key,row in occupancy.items()}


def cpu_price(model, case, profile):
    kind=case.get("cpu_kind","fill")
    key=TYPES[kind][0]
    price=case.get("cpu_price",f"cpu_{kind}")
    base=model.machine["prices"][price]["duration_ps"]["value"]
    extra=profile["accesses"][key]["extra_wire_cycles"]
    duration=max(0,base-extra*model.bus["cycle_ps"])
    name=f"{price}_occupied"
    model._price(name,duration,SOURCE+": CPU private time after subtracting the extended grant",True)
    model.machine["prices"][name]["wire_cycles"]=point(extra,SOURCE+"; split-bank occupancy proxy")
    return dict(case,cpu_price=name)


def calibrate(binary,r7,b,d,score_path,price_path):
    scenario=json.loads(Path(__file__).with_name("r7-scenario.json").read_text())
    rule=dict(id="measured-occupancy",arbitration="fifo",sp_burst_bytes=128,pi_fifo_bytes=128)
    ratio=Fraction(COUNT,10**12)
    cases={row["id"]:row for row in prospective()}
    pi_irq=b["c_pi_irq"]["cpu"][1]-b["c_spin"]["cpu"][1]
    sp_irq=b["c_sp"]["cpu"][1]-b["c_spin"]["cpu"][1]
    status={reg:(b[f"a_{reg}_obs"]["cpu"][1]-b["a_fill"]["cpu"][1])/1024
            for reg in ("pi","sp","both")}
    with TemporaryDirectory(prefix="occupancy-",dir=Path.cwd()) as tmp:
        def measure(model,case):
            return evaluate(binary,model,case,Path(tmp),ratio)

        anchor=cases["c_sp"]
        base=Model(r7,scenario,rule)
        baseline=measure(base,anchor)["sp_busy"]
        commands=sum(len(bursts) for _,_,_,_,bursts in dma_parts(anchor,base.sp_burst,base.row))
        cycles=Fraction((b["c_sp"]["sp"][1]-sp_irq-baseline)/0.75/commands)
        base.sp_service=("wire",cycles)
        profile=dict(sp_cycles_per_command=float(cycles),accesses={})
        inferred=profile["accesses"]

        for kind in ("writeback","uncached"):
            label,width,direction,tag=TYPES[kind]
            n=4096//width
            effects={}
            for placement in ("split","same"):
                key=f"d_1k_{placement}_{tag}"
                case=cases[key]
                passive=measure(base,r8_calibration(base,dict(case,cpu_b="0",cpu_kind=""),b,pi_irq))["sp_busy"]
                observed=d[key]
                overlap=(observed["sp_start"][1]+observed["sp"][1]-sp_irq/2-observed["cpu_start"][1])
                # Exact access progress is unobserved when SP halts first. This
                # exposure estimate assumes uniform progress of the known loop.
                accesses=n*max(0,min(1,overlap/observed["cpu"][1]))
                effects[placement]=dict(passive_count=passive,accesses=accesses,
                    effective_count=(observed["sp"][1]-sp_irq/2-passive)/accesses)
            hit=base.bus[f"{direction}_hit_cycles"]
            ordinary=hit+width//8 if width>=8 else hit+1
            cpu_row=base.bus[f"{direction}_miss_cycles"]-hit
            sp_row=base.bus["read_miss_cycles"]-base.bus["read_hit_cycles"]
            bias=cpu_row/(cpu_row+sp_row)
            difference=(effects["same"]["effective_count"]-effects["split"]["effective_count"])/0.75
            extra_row=max(0, difference-(cpu_row+sp_row))
            gross=round(effects["split"]["effective_count"]/0.75)
            # A CPU request cannot consume more of its own isolated loop than
            # the observed isolating envelope under this blocking-issue model.
            limit=int(b[f"b_{tag}"]["cpu"][1]/n/0.75)
            inferred[label]=dict(ordinary_cycles=ordinary, gross_estimate_cycles=gross,
                extra_wire_cycles=max(0,min(gross,limit)-ordinary),
                reopen_cycles=dict(cpu=round(extra_row*bias),rsp=round(extra_row*(1-bias))),
                reopen_budget_cycles=max(0,ceil(difference)),
                d_1k=effects)

        label="refill"
        uc=inferred["uncached"]
        same_added=(b["b_fill_sp"]["sp"][1]-b["c_sp"]["sp"][1])/1024
        # B has same-bank refill only. Transfer the separately measured
        # read-side row deltas from 1 KiB D, including standard reopen.
        # B open-row conflict is per crossing, not guaranteed at each access.
        # Use one SP-side row turn per exposed fill as the counted anchor.
        row=base.bus["read_miss_cycles"]-base.bus["read_hit_cycles"]
        ordinary=base.bus["read_hit_cycles"]+2
        gross=round(same_added/0.75)-row-uc["reopen_cycles"]["rsp"]
        inferred[label]=dict(ordinary_cycles=ordinary,gross_estimate_cycles=gross,
                             extra_wire_cycles=max(0,gross-ordinary),reopen_cycles=uc["reopen_cycles"],
                             reopen_budget_cycles=uc["reopen_budget_cycles"],
                             b_same_added_count=same_added)

        model=Model(r7,scenario,rule)
        install(model,profile)
        diagnostics={}
        for key,case in cases.items():
            if not key.startswith(("b_","d_")):
                continue
            desc=r8_calibration(model,case,b,pi_irq)
            pred=measure(model,cpu_price(model,desc,profile))
            observed=(d if key.startswith("d_") else b)[key]
            if "sp" in pred:
                pred["sp"]=pred["sp_busy"]+sp_irq/2
            if key.startswith("d_"):
                # Add only the C-measured whole interruption for callbacks
                # that are actually predicted inside the modeled CPU window.
                pi_entries=0
                if pred["pi0"] < pred["cpu"]:
                    pi_entries+=1
                if pred["pi0"]+pred["pi1"]+model.machine["prices"]["handover"]["duration_ps"]["value"]*float(ratio)<pred["cpu"]:
                    pi_entries+=1
                pred["cpu"]+=pi_entries*pi_irq
            diagnostics[key]={k:dict(console=v,modeled=pred[k],error_percent=100*(pred[k]/v[1]-1))
                              for k,v in observed.items() if k in pred}

        model=Model(r7,scenario,rule)
        install(model,profile)
        install_measured(model,status)
        def replay(case):
            desc=dict(case,observer=True,measured_observer=True,observer_tail_ps=192000)
            if int(desc["cpu_b"]):
                desc=cpu_price(model,desc,profile)
            return measure(model,desc)
        held_r7=comparisons(rule["id"],R7_CASES,r7,replay)
    score_path.write_text(json.dumps(dict(profile=profile,checks=diagnostics,r7=held_r7),indent=2)+"\n")
    prices(b,d,price_path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    export=sub.add_parser("compact")
    export.add_argument("abc",type=Path)
    export.add_argument("d",type=Path)
    check=sub.add_parser("check")
    check.add_argument("binary",type=lambda p:Path(p).resolve())
    check.add_argument("r7")
    check.add_argument("obs")
    check.add_argument("report",type=Path)
    check.add_argument("prices",type=Path)
    args=parser.parse_args()
    if args.mode=="compact":
        print(json.dumps(dict(abc=compact_abc(args.abc),d=compact_d(args.d)),separators=(",",":")))
    else:
        data=json.loads(args.obs)
        calibrate(args.binary,json.loads(args.r7),data["abc"],data["d"],args.report,args.prices)


if __name__=="__main__":
    main()
