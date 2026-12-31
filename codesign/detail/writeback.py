"""Check the VR4300 write-buffer hypothesis without resetting the bus prices."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from observer import CPU_CYCLE_PS
from occupancy import cpu_price, install
from r7 import Model, evaluate, point
from r8 import COUNT, r8_calibration
from reground import prospective


MANUAL = "NEC VR4300 User’s Manual, seventh edition, §4.9 p.120"
LOOP = "observer.dis clean_cpu at 0x8000ee60, write-back branch at 0x8000ef28"


def buffered_loop(model, job, request, size, start, price, paced):
    """Launch one 16 B write as two buffered doublewords, drain in order."""
    if size % 16 or paced not in ("inherited", "linked"):
        raise ValueError("expected whole dirty lines and a named issue pace")
    # §4.9 gives four 8-byte entries and at most one doubleword per PClock.
    # Treat both entries of a line as available again at grant completion.
    entries, entry_bytes, line_bytes = 4, 8, 16
    words = line_bytes // entry_bytes
    capacity = entries // words
    admit = round(words * CPU_CYCLE_PS)
    interface = model.machine["prices"][price]
    hold = f"{price}/buffered"
    model.machine["prices"][hold] = dict(interface, duration_ps=point(0, MANUAL))

    if paced == "linked":
        # The steady instruction path has 12 instructions including CACHE.
        # Assign its two data-copy cycles to admission, and count the 11
        # other instructions before the next enqueue. No per-case residual.
        first, step, last = (round(cycles * CPU_CYCLE_PS) for cycles in (18, 11, 10))
        source = LOOP
    else:
        first = step = interface["duration_ps"]["value"]
        last = 0
        source = "Task 21 inherited r8 B writeback private time"
    model._price("writeback_first", first, source)
    model._price("writeback_step", step, source)
    model._price("writeback_last", last, source)
    model._price("writeback_admit", admit, MANUAL)

    prev = start
    drained = []
    for i, offset in enumerate(range(0, size, line_bytes)):
        ready = job(f"cpu/{offset}/issue", "writeback_step" if i else "writeback_first", "cpu", [prev])
        credit = [drained[i - capacity]] if i >= capacity else []
        prev = job(f"cpu/{offset}/buffer", "writeback_admit", "cpu", [ready, *credit])
        drained.append(request(f"cpu/{offset}", "cpu", offset, line_bytes, "cpu", "write",
                               [prev, *drained[-1:]], hold, "cpu"))
    # The loop's SYNC is a NOP on VR4300 (manual §16, p.524). The measured CPU
    # endpoint is the function's return. The board still drains the writes.
    return job("cpu/return", "writeback_last", "cpu", [prev])


def score(binary, r7, receipt, profile, out):
    scenario = json.loads(Path(__file__).with_name("r7-scenario.json").read_text())
    rule = dict(id="writeback-buffer", arbitration="fifo", sp_burst_bytes=128, pi_fifo_bytes=128)
    abc, d = receipt["abc"], receipt["d"]
    pi_irq = abc["c_pi_irq"]["cpu"][1] - abc["c_spin"]["cpu"][1]
    sp_irq = abc["c_sp"]["cpu"][1] - abc["c_spin"]["cpu"][1]
    ratio = Fraction(COUNT, 10**12)
    rows = []
    with TemporaryDirectory(prefix="detail-writeback-", dir=Path.cwd()) as directory:
        for case in prospective():
            if case.get("cpu_kind") != "writeback":
                continue
            key = case["id"]
            measured = (d if key.startswith("d_") else abc)[key]
            scores = {}
            for pace in (None, "inherited", "linked"):
                model = Model(r7, scenario, rule)
                install(model, profile)
                desc = cpu_price(model, r8_calibration(model, case, abc, pi_irq), profile)
                if pace is not None:
                    desc["writeback_buffer"] = pace
                result = evaluate(binary, model, desc, Path(directory), ratio)
                if "sp" in result:
                    result["sp"] = result["sp_busy"] + sp_irq / 2
                if key.startswith("d_"):
                    # Keep the Task 21 observer accounting unchanged.
                    entry0 = result["pi0"]
                    handover = model.machine["prices"]["handover"]["duration_ps"]["value"] * float(ratio)
                    entry1 = entry0 + handover + result["pi1"]
                    result["cpu"] += sum(at < result["cpu"] for at in (entry0, entry1)) * pi_irq
                scores[pace or "blocking"] = {
                    metric: dict(count=result[metric], percent=100 * (result[metric] / stats[1] - 1))
                    for metric, stats in measured.items() if metric in result
                }
            rows.append(dict(case=key, console_count=measured, cases=scores))
    out.write_text(json.dumps(dict(source=MANUAL, issue_source=LOOP, rows=rows), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: Path(p).resolve())
    parser.add_argument("r7")
    parser.add_argument("observer")
    parser.add_argument("profile")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.binary, json.loads(args.r7), json.loads(args.observer), json.loads(args.profile), args.output)


if __name__ == "__main__":
    main()
