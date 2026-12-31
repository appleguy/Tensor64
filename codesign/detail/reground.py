"""Select arbitration using status-free November console windows only."""
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import tempfile

from observer import CPU_CYCLE_PS, install
from r7 import Model, PAIRS, TRIPLE, SOLO, comparisons, evaluate, pieces, upcoming

SOURCE = "November CPU data path probe, console C3"
PS_IN_MB = 10**6
R7_CASES = (*SOLO, *PAIRS, TRIPLE)


def candidates(scenario):
    standard = [rule for rule in scenario["rules"]
                if rule["id"] in ("fifo-128", "fifo-256", "fifo-512", "pi-first-256", "row-hit-256")]
    fifo = next(row for row in standard if row["id"] == "fifo-256")
    for scope in ("channel", "bank"):
        standard.append(dict(fifo, id=f"fifo-256-recovery-{scope}", recovery=scope))
    return standard


def apply_recovery(model, clean, scope):
    if not scope:
        return
    idle = clean["rows"]["idle"]["sp"][2]
    params = {}
    for label, op in (("ld_line", "read"), ("hwbi_8k", "write")):
        row = clean["rows"][label]
        cpu_rate = row["cpu"][2] / row["width"]
        lost_ps = PS_IN_MB * (1 - row["sp"][2] / idle) / cpu_rate
        grant_ps = model.bus[f"{op}_hit_cycles"] * model.bus["cycle_ps"] + 32000
        effective = round(lost_ps - grant_ps)
        params[f"{op}_ps"] = dict(value=effective, low=0, high=500000,
                                   source=f"{SOURCE}: {label} SP bytes lost per CPU operation, less CPU hit grant")
    params["same_bank"] = scope == "bank"
    model.machine["detail"]["rdram"]["cpu_sp_recovery"] = params


def historical_case(model, clean, name, column):
    row = clean["rows"][name]
    mode = clean["columns"][column]
    cpu_base, sp_base, pi_base = 0x120000, 0x140000, 0x160000
    # Layout is an alignment and same-bank proxy because the November link map
    # was unavailable. The span/ring shapes and PI tuple come from the guest.
    pi, sp = bool(row["pi"][column]), bool(row["sp"][column])
    case = dict(id=f"{name}/{mode}", historical=True, path="0", pi_count=1,
                pi=str(524288 if pi else 0), dst=f"{pi_base:x}",
                sp="2048" if sp else "0", sp_n="512", sp_src=f"{sp_base:x}",
                cpu_b=str(row["bytes"]), cpu_kind=name, cpu_addr=f"{cpu_base:x}",
                cpu_width=row["width"], cpu_op=row["op"], cpu_price="nov_cpu", stream=sp)
    if not row["bytes"]:
        case["window_ps"] = 2_000_000_000
    else:
        n = row["bytes"] // row["width"]
        costs = sum(model.grant_costs((cpu_base + offset, row["width"], row["op"])
                                    for offset in range(0,row["bytes"],row["width"])))
        model._price("nov_cpu", round((row["bytes"] * PS_IN_MB / row["cpu"][0] - costs) / n),
                     SOURCE + f": {name} solo minus addressed grants", True)
    if pi:
        # The input retains the 512 KiB DMA. Only its prefix can contribute
        # requests inside the measured window, which ends well before 128 KiB.
        case["pi_prefix"] = 131072
        isolated = round(524288 * PS_IN_MB / clean["rows"]["idle"]["pi"][1])
        costs = list(model.grant_costs((pi_base + offset, width, "write") for offset,width in
                                     pieces(pi_base, 524288, model.pi_burst, model.row)))
        case["pi_private_ps"] = isolated - (sum(costs) if model.pi_slots == 1 else costs[-1])
    if sp:
        # Charge the measured residual as private progress between admitted
        # bursts in the active descriptor, while the next descriptor is queued.
        sizes = list(pieces(sp_base, 2048, model.sp_burst, model.row))
        costs = sum(model.grant_costs((sp_base + offset, width, "read") for offset,width in sizes))
        nominal = 2048 * PS_IN_MB / clean["rows"]["idle"]["sp"][2]
        model._price("nov_sp_gap", round((nominal - costs) / len(sizes)),
                     SOURCE + ": idle 2 KiB back-to-back SP read ring", True)
        case["sp_request_price"] = "nov_sp_gap"
    return case


def clean_checks(model, clean, measure):
    rows, exhausted = [], []
    for name, row in clean["rows"].items():
        for column, mode in enumerate(clean["columns"]):
            if name=="idle" and mode=="solo":
                continue
            case = historical_case(model, clean, name, column)
            observed = measure(model, case)
            if case.get("pi_prefix") and observed["pi_bytes"]>=case["pi_prefix"]:
                raise ValueError(f"November PI prefix ended inside {case['id']}")
            if case.get("stream") and observed["sp_bytes"]>=int(case["sp_n"])*int(case["sp"]):
                # Some arbitration rules starve the CPU until the bounded ring
                # approximation stops. The prototype cannot score their full
                # overlap as a completed window.
                exhausted.append(case["id"])
                continue
            ps = observed["cpu"] * (10**12 / 46875000)
            for key in ("cpu","pi","sp"):
                ref = row[key][column]
                if not ref:
                    continue
                size = row["bytes"] if key=="cpu" else observed[f"{key}_bytes"]
                pred = size * PS_IN_MB / ps
                rows.append(dict(case=name, mode=mode, resource=key, console_mb_s=ref,
                                 modeled_mb_s=pred, error_percent=100 * (pred / ref - 1)))
    return rows, exhausted


def prospective():
    suffixes = ("", "_pi", "_sp", "_both")
    kinds = (("fill","fill",16384),("wb","writeback",4096),("uc","uncached",4096))
    for tag, kind, size in kinds:
        for i, suffix in enumerate(suffixes):
            yield dict(id=f"b_{tag}{suffix}", pi="131072" if i&1 else "0", pi_count=1,
                       cpu_b=str(size), cpu_kind=kind, cpu_addr="324000",
                       sp="4096" if i&2 else "0", sp_n="128", sp_src="32c000",sp_dst="32e020",
                       dst="302020", prospective=True)
    for tag, pi, sp in (("spin",False,False),("pi_irq",True,False),
                        ("sp",False,True),("both",True,True)):
        yield dict(id=f"c_{tag}", pi="2048" if pi else "0", pi_count=1, cpu_b="0",
                   window_ps=64_000_000_000,
                   sp="4096" if sp else "0", sp_n="128", sp_src="32c000", sp_dst="32e020",
                   dst="302020", prospective=True)
    for case in upcoming():
        width, placement, cpu = case["id"].split("-")
        size = "1k" if width=="sp1024" else "2k"
        kind = "wb" if cpu=="writeback" else "uc"
        yield dict(case, id=f"d_{size}_{placement}_{kind}", prospective=True)


def price_prospective(model, case):
    if not case.get("cpu_kind"):
        return case
    kind = case["cpu_kind"]
    # Matched steady 16-byte steps from the linked r7 loop and
    # observer.elf / observer-arb.elf clean_cpu. Each uncached step has
    # four transactions. The faster loop still does the same data work.
    cycles_removed = {"fill":19, "writeback":24, "uncached":19}[kind]
    requests_per_step = 4 if kind=="uncached" else 1
    old = model.machine["prices"][f"cpu_{kind}"]["duration_ps"]["value"]
    private = old - round(cycles_removed * CPU_CYCLE_PS / requests_per_step)
    price = f"clean_cpu_{kind}"
    model._price(price, private, "linked r7 and new clean_cpu loop issue-count difference", True)
    return dict(case, cpu_price=price)


def score(args):
    data=json.loads(args.cases)
    scenario=json.loads(args.scenario.read_text())
    clean=json.loads(Path(__file__).with_name("november.json").read_text())
    ratio=Fraction(data["clock_hz"],10**12)
    rankings, r7, forecasts = [], {}, {}
    with tempfile.TemporaryDirectory(prefix="detail-observer-", dir=Path.cwd()) as temp, \
         ThreadPoolExecutor(max_workers=4) as workers:
        rules={rule["id"]:rule for rule in candidates(scenario)}

        def make_model(name):
            rule=rules[name]
            model=Model(data, scenario, rule)
            install(model)
            apply_recovery(model, clean, rule.get("recovery"))
            return model

        def measure(model, case):
            directory=Path(temp) / model.machine["id"]
            directory.mkdir(exist_ok=True)
            return evaluate(args.binary, model, case, directory, ratio)

        def rank(name):
            check, exhausted=clean_checks(make_model(name),clean,measure)
            # Published median rates have no sample extrema in this table.
            rms=math.sqrt(sum(x["error_percent"]**2 for x in check) / len(check))
            outside=sum(abs(x["error_percent"])>10 for x in check)
            return dict(rule=name, rms_percent=rms, outside_10pct=outside, exhausted=exhausted, rows=check)

        def forecast(name):
            model=make_model(name)
            rows=[dict(case=case, count=measure(model,price_prospective(model,case)))
                  for case in prospective()]
            return name, rows

        def predict_r7(name):
            model=make_model(name)
            reads={}
            def replay(case):
                with_observer=dict(case, observer=True, observer_tail_ps=192000)
                result=measure(model,with_observer)
                reads[case["id"]]={key: result.get(key,0) for key in ("pi-status","sp-status")}
                return result
            scores=comparisons(name,R7_CASES,data,replay)
            return name, dict(results=scores, reads=reads)

        if args.forecast_only and not args.clean_receipt:
            # Pre-run freeze of every stated candidate, independent of selection.
            survivors=[]
            reported=list(rules)
        else:
            rankings=(json.loads(args.clean_receipt.read_text())["clean"] if args.clean_receipt
                      else sorted(workers.map(rank,rules), key=lambda r:(bool(r["exhausted"]),r["rms_percent"],r["rule"])))
            survivors=[row["rule"] for row in rankings if row["outside_10pct"]==0 and not row.get("exhausted")]
            reported=survivors or [row["rule"] for row in rankings[:2]]
        if not args.no_forecasts:
            forecasts=dict(workers.map(forecast,reported))
        if not args.forecast_only:
            r7=dict(workers.map(predict_r7,reported))
    args.output.write_text(json.dumps(dict(clean=rankings, survivors=survivors, reported=reported,
                                           clean_source=clean["source"], r7=r7, forecasts=forecasts),
                                      indent=2)+"\n")
