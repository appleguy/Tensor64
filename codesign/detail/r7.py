"""Calibrate private service from r7 solos, rank on pairs, and check one triple."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import tempfile

SOLO = ("pi27648_irq", "fill16", "sp4096")
CALIBRATION = ("pi27648_0", "pi4096_0", "sp256", "wb", "ucr")
PAIRS = ("mix_s0r0c1_d0", "mix_s0r1c0_d0", "sp_cpu")
TRIPLE = "mix_s0r1c1_d0"
SOURCE = "work/grounding/probes/PHYSICAL.md, r7-standard.observation.json and probe.c"


def compact(observation):
    cases = observation["probe"]["cases"]
    return dict(clock_hz=observation["clock"]["tick_hz"], run=observation["run"],
                source=observation["source"]["path"],
                cases={row["id"]: row for row in cases
                       if row["id"] in (*SOLO, *CALIBRATION, *PAIRS, TRIPLE)
                       and row["status"] == "ok"})


def point(value, source):
    return dict(value=value, low=value, high=value, source=source)


def ticks(row, metric):
    return tuple(map(int, row[f"t_{metric}"].split("/")))


def mean_ps(data, case, metric):
    return round(Fraction(ticks(data["cases"][case], metric)[1] * 10**12, data["clock_hz"]))


def divide(a, b):
    return (a + b - 1) // b


def pieces(base, size, burst, row_bytes):
    """Partition each descriptor at the grant and row limits."""
    offset = 0
    while offset < size:
        width = min(burst, size - offset, row_bytes - (base + offset) % row_bytes)
        yield offset, width
        offset += width


def dma_parts(case, burst, row_bytes):
    size, rounds = int(case["sp"]), int(case["sp_n"])
    for pair in range(rounds):
        for direction, obj in (("read", "sp_src"), ("write", "sp_dst")):
            addr = int(case[obj], 16)
            yield (f"sp/{pair}/{direction}", obj, direction, size,
                   list(pieces(addr, size, burst, row_bytes)))


def scenario_value(scenario, key, override=None):
    setting = scenario[key]
    value = setting["value"] if override is None else override
    if not setting["low"] <= value <= setting["high"] or not setting["source"]:
        raise ValueError(f"value outside scenario: {key}={value}")
    return value


class Model:
    def __init__(self, data, scenario, rule):
        self.data = data
        self.scenario = scenario
        self.sp_burst = scenario_value(scenario, "sp_burst_bytes", rule["sp_burst_bytes"])
        self.pi_burst = scenario_value(scenario, "pi_burst_bytes")
        capacity = scenario_value(scenario, "pi_fifo_bytes", rule["pi_fifo_bytes"])
        self.pi_slots, leftover = divmod(capacity, self.pi_burst)
        if leftover or not self.pi_slots:
            raise ValueError("PI FIFO capacity must be a whole number of staging blocks")
        self.bus = {key: scenario_value(scenario["rdram"], key) for key in scenario["rdram"]}
        self.row = 1 << self.bus["row_shift"]
        self.offset = {key: scenario_value(scenario["launch_offsets_ps"], key)
                       for key in scenario["launch_offsets_ps"]}
        periods = dict(cpu=(32000, 3), rsp=(16000, 1), pi=(16000, 1), vi=(16000, 1),
                       cartridge=(10000, 1))
        clocks = {key: dict(numerator_ps=n, denominator=d,
                            phase_ps=scenario_value(scenario["phase_ps"], key))
                  for key, (n, d) in periods.items()}
        arbitration = dict(value=rule["arbitration"], allowed=["fifo", "pi_first", "row_hit"],
                           source="Candidate ordering; arbitration was not directly observed on N64")
        self.machine = dict(schema="ground.machine.v1", id=rule["id"],
                            detail=dict(clocks=clocks,
                                        rdram=dict(**scenario["rdram"], arbitration=arbitration)),
                            prices={})
        self._calibrate()

    def grant_costs(self, accesses):
        """Isolated grant accounting. SystemC determines costs again under contention."""
        banks = {}
        for address, size, direction in accesses:
            bank = (address >> self.bus["bank_shift"]) & self.bus["bank_mask"]
            row = address >> self.bus["row_shift"]
            state = "hit" if banks.get(bank) == row else "miss"
            banks[bank] = row
            commands = divide(size, self.bus["command_bytes"])
            cycles = (self.bus[f"{direction}_{state}_cycles"] +
                      (commands - 1) * self.bus[f"{direction}_hit_cycles"] +
                      divide(size, self.bus["bytes_per_cycle"]))
            yield cycles * self.bus["cycle_ps"]

    def _price(self, key, ps, detail, memory=False):
        if ps < 0:
            raise ValueError(f"{key}: private work would be negative ({ps} ps)")
        self.machine["prices"][key] = dict(memory=memory, duration_ps=point(ps, f"{SOURCE}: {detail}"))

    def _calibrate(self):
        data, cases = self.data, self.data["cases"]
        self._price("grant", 0, "all access timing belongs to the arbiter", memory=True)
        for case_id, cpu_kind, op, width in (("fill16", "fill", "read", 16),
                                             ("wb", "writeback", "write", 16),
                                             ("ucr", "uncached", "read", 4)):
            row = cases[case_id]
            base, size = int(row["cpu_addr"], 16), int(row["cpu_b"])
            n = size // width
            bus = sum(self.grant_costs((base + j * width, width, op) for j in range(n)))
            private = mean_ps(data, case_id, "cpu") - bus
            self._price(f"cpu_{cpu_kind}", round(Fraction(private, n)), f"{case_id} minus solo grants", True)

        sp_by_size = {}
        for case_id in ("sp256", "sp4096"):
            row = cases[case_id]
            accesses = ((int(row[obj], 16) + offset, width, op)
                        for _, obj, op, _, bursts in dma_parts(row, self.sp_burst, self.row)
                        for offset, width in bursts)
            private = mean_ps(data, case_id, "sp") - sum(self.grant_costs(accesses))
            sp_by_size[int(row["sp"])] = Fraction(private, 2 * int(row["sp_n"]))
        self.sp_private_per_byte = (sp_by_size[4096] - sp_by_size[256]) / (4096 - 256)
        self.sp_private_fixed = sp_by_size[256] - self.sp_private_per_byte * 256

        pi_polls = ("pi4096_0", "pi27648_0")
        self.pi_rate = {}
        for i in range(2):
            by_size = {}
            for case_id in pi_polls:
                row = cases[case_id]
                base, size = int(row["dst"], 16) + i * 0x11000, int(row["pi"])
                drains = list(self.grant_costs((base + offset, width, "write")
                                             for offset, width in pieces(base, size, self.pi_burst, self.row)))
                # One reserved block serializes fill and drain. Two let the
                # next fill overlap a prior drain, leaving the final drain exposed.
                visible = sum(drains) if self.pi_slots == 1 else drains[-1]
                by_size[size] = mean_ps(data, case_id, f"pi{i}") - visible
            rate = Fraction(by_size[27648] - by_size[4096], 27648 - 4096)
            self.pi_rate[i] = rate
            self._price(f"pi{i}_setup", round(by_size[4096] - rate * 4096),
                        "polling at 4 KiB and 27,648 B, fixed time after removing exposed grants")
            self._price(f"pi{i}_byte", round(rate * 27648),
                        "polling at 4 KiB and 27,648 B, size-dependent cartridge service")
            delta = mean_ps(data, "pi27648_irq", f"pi{i}") - mean_ps(data, "pi27648_0", f"pi{i}")
            self._price(f"pi{i}_irq", delta, "solo IRQ minus polling observation (proxy, not ISR latency)")
        self._price("handover", mean_ps(data, "pi27648_irq", "handover"), "solo IRQ handover")
        self._price("poll_handover", mean_ps(data, "pi27648_0", "handover"), "solo poll handover")

    def inputs(self, case):
        jobs, homes, scopes = [], {}, []

        def job(id, price="", clock=None, after=(), **fields):
            jobs.append(dict(id=id, price=price, clock=clock, after=list(after), **fields))
            return id

        def region(id, address, size):
            homes[id] = dict(object=id, space="rdram", address=int(address, 16), bytes=size)

        def request(id, obj, offset, width, who, op, prev, price="grant", clock=None):
            return job(id, price, clock, prev, request=dict(id=obj, object=obj, offset=offset,
                                                           bytes=width, requester=who, direction=op))

        def scope(id, start, end):
            scopes.append(dict(id=id, start=start, end=end))

        count = int(case["pi"])
        if count:
            interrupt = case.get("path", "1") == "1"
            prev = []
            for i in range(2):
                obj = f"pi{i}"
                start = job(f"{obj}/issue", f"{obj}_setup", "pi", prev, at=self.offset["pi"])
                base = int(case["dst"], 16) + i * 0x11000
                region(obj, f"{base:x}", count)
                basis = max(27648, count)
                byte_price = f"{obj}_byte"
                if count > 27648:
                    byte_price = f"{obj}_wide"
                    self._price(byte_price, round(self.pi_rate[i] * basis), "extrapolated solo PI byte price")
                fills, drains = [], []
                for n, (offset, width) in enumerate(pieces(base, count, self.pi_burst, self.row)):
                    # A source fill reserves a FIFO block until its RDRAM grant
                    # completes. Backpressure cannot restart elapsed cartridge work.
                    after = [fills[-1] if fills else start]
                    if n >= self.pi_slots:
                        after.append(drains[n - self.pi_slots])
                    fills.append(job(f"{obj}/fill{n}", byte_price, "cartridge", after,
                                     basis=[offset, offset + width, basis]))
                    drain_after = [fills[-1], *drains[-1:]]
                    drains.append(request(f"{obj}/drain{n}", obj, offset, width, "pi", "write", drain_after))
                end = job(f"{obj}/irq", f"{obj}_irq", "cpu", [drains[-1]]) if interrupt else drains[-1]
                scope(f"{obj}_busy", start, drains[-1])
                scope(obj, start, end)
                if not i:
                    prev = [job("handover", "handover" if interrupt else "poll_handover", "cpu", [end])]
        size = int(case["cpu_b"])
        if size:
            kind = case["cpu_kind"] if "cpu_kind" in case else {
                "1": "fill", "2": "writeback", "3": "uncached"
            }[case["cpu"]]
            width = 4 if kind == "uncached" else 16
            op = "write" if kind == "writeback" else "read"
            region("cpu", case["cpu_addr"], size)
            start = job("cpu/launch", at=self.offset["cpu"], clock="cpu")
            prev = start
            for offset in range(0, size, width):
                prev = request(f"cpu/{offset}", "cpu", offset, width, "cpu", op, [prev],
                               f"cpu_{kind}", "cpu")
            scope("cpu", start, prev)
        size = int(case["sp"])
        if size:
            for obj in ("sp_src", "sp_dst"):
                region(obj, case[obj], size)
            start = job("sp/launch", at=self.offset["rsp"], clock="rsp")
            prev = start
            self._price("sp_private", round(self.sp_private_fixed + self.sp_private_per_byte * size),
                        "difference of the r7 256 B and 4 KiB DMA-train solos after solo grants")
            for desc, obj, op, _, bursts in dma_parts(case, self.sp_burst, self.row):
                # The measured residual is private at the descriptor boundary.
                # The next burst can issue only after the previous grant releases.
                issue = job(f"{desc}/issue", "sp_private", "rsp", [prev])
                dma_start = prev = job(f"{desc}/dma", clock="rsp", after=[issue])
                for offset, width in bursts:
                    prev = request(f"{desc}/{offset}", obj, offset, width, "rsp", op, [prev], clock="rsp")
            scope("sp_last_busy", dma_start, prev)
            scope("sp", start, prev)
        work = dict(schema="ground.workload.v1", id=case["id"], phase="probe", jobs=jobs, scopes=scopes)
        return work, dict(schema="ground.layout.v1", homes=list(homes.values())), self.machine


def evaluate(binary, model, case, directory, counts_per_ps):
    paths = []
    for key, value in zip(("work", "layout", "machine"), model.inputs(case), strict=True):
        path = directory / f"{key}.json"
        path.write_text(json.dumps(value))
        paths.append(path)
    raw = subprocess.run([binary, *paths, "--summary"], capture_output=True, text=True)
    if raw.returncode:
        raise RuntimeError(f"{model.machine['id']}/{case['id']}: {raw.stderr}")
    return {metric: float(counts_per_ps * duration) for metric, duration in json.loads(raw.stdout).items()}


def comparisons(rule, cases, data, evaluate_case):
    rows = []
    for key in cases:
        case = data["cases"][key]
        for metric, pred in evaluate_case(case).items():
            if f"t_{metric}" not in case:
                continue
            lo, mid, hi = ticks(case, metric)
            rows.append(dict(rule=rule, case=key, metric=metric, predicted_count=round(pred, 3),
                             console_low=lo, console_mean=mid, console_high=hi,
                             error_count=round(pred - mid, 3),
                             outside_count=round(max(lo - pred, pred - hi, 0), 3)))
    return rows


def upcoming():
    # Addresses are physical. Only PI and CPU move in different-bank arms.
    for width in (1024, 2048):
        for placement in ("same", "split"):
            bank = 3 if placement == "same" else 4
            for kind in ("writeback", "uncached"):
                yield dict(id=f"sp{width}-{placement}-{kind}", sp=str(width), sp_n="64",
                           pi="20480", dst=f"{bank:x}41020", cpu_b="4096",
                           cpu_kind=kind, cpu_addr=f"{bank:x}6c000",
                           sp_src="360400", sp_dst="364420")


def run(args):
    data = json.loads(args.cases)
    scenario = json.loads(args.scenario.read_text())
    ratio = Fraction(data["clock_hz"], 10**12)
    scores, ranking, forecasts = [], [], {}
    with tempfile.TemporaryDirectory(prefix="detail-scenarios-", dir=Path.cwd()) as temp:
        directory = Path(temp)
        models = {rule["id"]: Model(data, scenario, rule) for rule in scenario["rules"]}

        def measure(rule, cases):
            model = models[rule]
            return comparisons(rule, cases, data,
                               lambda case: evaluate(args.binary, model, case, directory, ratio))

        for rule in models:
            solos = measure(rule, (*SOLO, *CALIBRATION))
            pairs = measure(rule, PAIRS)
            scores.extend(solos + pairs)
            rms = 100 * math.sqrt(sum((row["error_count"] / row["console_mean"]) ** 2
                                      for row in pairs) / len(pairs))
            ranking.append(dict(rule=rule, rms_percent=rms,
                                in_spread=sum(row["outside_count"] == 0 for row in pairs)))
        ranking.sort(key=lambda row: (row["rms_percent"], row["rule"]))
        winner = ranking[0]["rule"]
        # Comparable models differ by at most one RMS percentage point, a
        # reporting band only. The minimum alone gets the triple check.
        comparable = [row["rule"] for row in ranking if row["rms_percent"] <= ranking[0]["rms_percent"] + 1]
        if not args.pairs_only:
            scores.extend(measure(winner, [TRIPLE]))
        diagnostic = list(dict.fromkeys([*comparable, ranking[1]["rule"]]))
        for rule in diagnostic:
            forecasts[rule] = [dict(case=case, count=evaluate(args.binary, models[rule], case, directory, ratio))
                               for case in upcoming()]
    args.output.write_text(json.dumps(dict(source=data["source"], run=data["run"], scenario=scenario,
                                          pair_ranking=ranking, comparable=comparable, winner=winner,
                                          results=scores, forecasts=forecasts), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("compact")
    export.add_argument("receipt", type=Path)
    score = sub.add_parser("score")
    score.add_argument("binary", type=lambda p: Path(p).resolve())
    score.add_argument("cases")
    score.add_argument("output", type=Path)
    score.add_argument("--scenario", type=Path, default=Path(__file__).with_name("r7-scenario.json"))
    score.add_argument("--pairs-only", action="store_true", help="omit the already published triple check")
    args = parser.parse_args()
    if args.command == "compact":
        print(json.dumps(compact(json.loads(args.receipt.read_text())), separators=(",", ":")))
    else:
        run(args)


if __name__ == "__main__":
    main()
