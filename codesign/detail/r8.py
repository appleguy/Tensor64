"""Separate A–C console re-grounding, with r7 and D outside rule selection."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import math
import re

from observer import install_measured
from r7 import Model, comparisons, evaluate, point, dma_parts
from reground import R7_CASES, apply_recovery, prospective

COUNT = 46_875_000
PS_PER_COUNT = Fraction(10**12, COUNT)


def compact(path):
    rows = defaultdict(list)
    for line in path.read_text().splitlines():
        if "OBS1,SAMPLE" in line:
            sample = dict(re.findall(r"(\w+)=([^,\s]+)", line))
            if sample["id"][0] not in "abc":
                raise ValueError("the D blind input cannot be read during selection")
            rows[sample["id"]].append(sample)
    if len(rows) != 20 or any(len(group) != 32 for group in rows.values()):
        raise ValueError("expected all 640 r8 A–C console samples")
    receipt = {}
    for arm, group in rows.items():
        if any(row["ok"] != "1" for row in group):
            raise ValueError(f"{arm}: probe did not pass")
        if arm.startswith("b_") and any(
            row[flag] != "1" for row in group for flag in ("fullpi", "fullsp")
        ):
            raise ValueError(f"{arm}: timing window did not fully overlap")
        receipt[arm] = {}
        for metric, start, end in (("cpu", "cpu0", "cpu1"),
                                   ("pi0", "pi0", "irq0"), ("sp", "sp0", "spirq")):
            if all(row[start] != "0" for row in group):
                values = [(int(row[end])-int(row[start])) & 0xffffffff for row in group]
                receipt[arm][metric] = [min(values), sum(values)/len(values), max(values)]
    return receipt


def mean(receipt, arm, metric="cpu"):
    return Fraction(receipt[arm][metric][1])


def sourced_price(model, key, ps, source, memory=False):
    model.machine["prices"][key] = dict(memory=memory, duration_ps=point(round(ps), source))


def setup_observer_machine(model, clean, mode, recovery):
    if recovery != "none":
        apply_recovery(model, clean, recovery)
        setting = model.machine["detail"]["rdram"]["cpu_sp_recovery"]
        setting["write_ps"] = point(0, "B write-back has no separately queued refill response")
        setting["min_cpu_bytes"] = 16
    if mode != "baseline":
        model.sp_reservation_bytes = 256
        model.machine["detail"]["rdram"]["yield_to_cpu_write_bytes"] = dict(
            value=16, low=0, high=16,
            source="B hypothesis: one dirty D-cache line can interrupt a paired SP reservation")


def r8_calibration(model, case, receipt, pi_irq):
    # Two chained transfers in D share the callback entry path. The arm C spin
    # measures the whole interruption. Midpoint is only a scenario for the
    # unmeasured entry/exit split. Handler issue/handover stays separately priced.
    for i in range(2):
        sourced_price(model, f"pi{i}_irq", pi_irq * PS_PER_COUNT / 2,
                      "r8 C total PI interruption, midpoint of callback-entry uncertainty")
    if not case.get("cpu_kind"):
        return case
    kind = case["cpu_kind"]
    width, direction, reference = {
        "fill": (16, "read", "fill"), "writeback": (16, "write", "wb"),
        "uncached": (4, "read", "uc"),
    }[kind]
    size = int(case["cpu_b"])
    addr = int(case["cpu_addr"], 16)
    count = size // width
    bus = sum(model.grant_costs((addr+i*width, width, direction) for i in range(count)))
    price = f"r8_cpu_{kind}"
    private = (mean(receipt, f"b_{reference}") * PS_PER_COUNT - bus) / count
    sourced_price(model, price, private, "r8 B isolated CPU path minus addressed grants", True)
    return dict(case, cpu_price=price)


def selection_error(rows, receipt, pi_irq, sp_irq):
    cells = []
    for arm, measured in receipt.items():
        if not arm.startswith(("b_", "c_")):
            continue
        predicted = rows[arm]
        base = "_".join(arm.split("_")[:2])
        if arm.startswith("b_") and arm != base:
            actual = mean(receipt, arm) - mean(receipt, base)
            model = predicted["cpu"] - rows[base]["cpu"]
            cells.append(dict(arm=arm, metric="cpu_added", console=float(actual),
                              modeled=model, error=float(model-actual), distance=abs(float(model-actual))))
        for metric, span in (("pi0", pi_irq), ("sp", sp_irq)):
            if metric not in measured or arm=="c_sp":
                continue
            _, actual, _ = measured[metric]
            busy = predicted["pi0_busy" if metric=="pi0" else "sp_busy"]
            # Device end preceded entry to the guest callback by an unknown
            # fraction of the whole measured interruption.
            miss = max(actual - float(span) - busy, busy - actual, 0)
            cells.append(dict(arm=arm, metric=metric, console=actual, modeled=busy,
                              error=busy-actual, distance=miss))
    rms = math.sqrt(sum((r["distance"]/r["console"])**2 for r in cells)/len(cells))
    return dict(rms_percent=100*rms, cells=cells)


def check(args):
    r7 = json.loads(args.r7)
    receipt = json.loads(args.r8)
    scenario = json.loads(Path(__file__).with_name("r7-scenario.json").read_text())
    clean = json.loads(Path(__file__).with_name("november.json").read_text())
    base_rule = dict(id="r8", arbitration="fifo", sp_burst_bytes=128, pi_fifo_bytes=128)
    spin = mean(receipt, "c_spin")
    pi_irq = mean(receipt, "c_pi_irq") - spin
    sp_irq = mean(receipt, "c_sp") - spin
    costs = {key: (mean(receipt, f"a_{key}_obs") - mean(receipt, "a_fill")) / 1024
             for key in ("pi", "sp", "both")}
    cases = {case["id"]: case for case in prospective()}
    settings = [("baseline", "none"), ("wire", "none"), ("private", "none"),
                ("wire", "bank"), ("wire", "channel"), ("private", "bank"), ("private", "channel")]
    ratio = Fraction(COUNT,10**12)
    with TemporaryDirectory(prefix="detail-r8-", dir=Path.cwd()) as temp, \
         ThreadPoolExecutor(max_workers=4) as workers:
        def measure(model, case):
            directory = Path(temp) / model.machine["id"]
            directory.mkdir(exist_ok=True)
            return evaluate(args.binary, model, case, directory, ratio)

        # One isolated device trace sets the command-level residual. Choosing
        # the low limit of the possible halt bracket avoids pricing the whole
        # interrupt as DMA. No mixed-device total sets a service price.
        baseline = Model(r7, scenario, base_rule)
        anchor = cases["c_sp"]
        initial = measure(baseline, anchor)["sp_busy"]
        commands = sum(len(segments) for _, _, _, _, segments in
                       dma_parts(anchor, baseline.sp_burst, baseline.row))
        anchor_count = mean(receipt, "c_sp", "sp") - sp_irq
        command_cycles = (anchor_count - Fraction(initial)) * Fraction(4, 3) / commands
        if not 0 <= command_cycles <= 6:
            raise ValueError("isolated r8 RSP residual outside stated scenario")

        def make(mode, recovery, id):
            model = Model(r7, scenario, dict(base_rule,id=id))
            setup_observer_machine(model, clean, mode, recovery)
            if mode != "baseline":
                model.sp_service = (mode, command_cycles)
            return model

        def select(rule):
            mode, recovery = rule
            id = f"{mode}-{recovery}"
            model = make(mode, recovery, id)
            rows = {key: measure(model, r8_calibration(model, case, receipt, pi_irq))
                    for key, case in cases.items() if key.startswith(("b_", "c_"))}
            return id, dict(mode=mode, recovery=recovery, predictions=rows,
                            **selection_error(rows, receipt, pi_irq, sp_irq))

        selected = dict(workers.map(select, settings))
        # Carry the best wire and requester-private hypothesis, including
        # both recovery scopes when their B/C observations are equivalent.
        finalists = []
        for modes in ("wire", "private"):
            family = {key: row["rms_percent"] for key, row in selected.items() if row["mode"]==modes}
            finalists += [key for key, score in family.items() if score == min(family.values())]
        def blind_and_r7(id):
            row = selected[id]
            model = make(row["mode"], row["recovery"], id)
            install_measured(model, costs)
            def replay(case):
                return measure(model, dict(case, observer=True, measured_observer=True, observer_tail_ps=192000))
            mixed_check = comparisons(id, R7_CASES, r7, replay)
            d = {key: measure(model, r8_calibration(model, case, receipt, pi_irq))
                 for key, case in cases.items() if key.startswith("d_")}
            return id, dict(r7=mixed_check, forecasts_d=d)
        blind = dict(workers.map(blind_and_r7, finalists))
    result = dict(anchor_count=float(anchor_count), base_sp_count=initial, sp_commands=commands,
                  extra_cycles_per_command=float(command_cycles), status_count={k:float(v) for k,v in costs.items()},
                  pi_irq_count=float(pi_irq), sp_irq_count=float(sp_irq), selection=selected, check=blind)
    args.output.write_text(json.dumps(result,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="cmd",required=True)
    exporter=sub.add_parser("compact")
    exporter.add_argument("log",type=Path)
    scorer=sub.add_parser("check")
    scorer.add_argument("binary",type=lambda path:Path(path).resolve())
    scorer.add_argument("r7")
    scorer.add_argument("r8")
    scorer.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.cmd=="compact":
        print(json.dumps(compact(args.log),separators=(",",":")))
    else:
        check(args)


if __name__=="__main__":
    main()
