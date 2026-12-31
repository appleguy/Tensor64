"""Build addressed probe programs for the detailed simulator."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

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
    if case.get("stream"):
        addr = int(case["sp_src"], 16)
        for n in range(rounds):
            base = n * size % 65536
            yield (f"sp/{n}/read", "sp_src", "read", size,
                   [(base + offset, width) for offset, width in pieces(addr + base, size, burst, row_bytes)])
        return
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
        self.sp_service = ("private", Fraction(0))
        self.sp_reservation_bytes = 0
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
        for name, cycles in (("sp_start", 8), ("sp_to_write", 6), ("sp_to_read", 9), ("sp_halt", 8)):
            self._price(name, cycles * 16000, "RSP descriptor-boundary instructions in rsp_probe.S")
        for name, cycles in (("sp_start", 10), ("sp_to_write", 7), ("sp_to_read", 10), ("sp_halt", 11)):
            self._price(f"observer_{name}", cycles * 16000,
                        "RSP descriptor-boundary instructions in rsp_observer.S")
        for case_id, cpu_kind, op, width in (("fill16", "fill", "read", 16),
                                             ("wb", "writeback", "write", 16),
                                             ("ucr", "uncached", "read", 4)):
            row = cases[case_id]
            base, size = int(row["cpu_addr"], 16), int(row["cpu_b"])
            n = size // width
            bus = sum(self.grant_costs((base + j * width, width, op) for j in range(n)))
            private = mean_ps(data, case_id, "cpu") - bus
            self._price(f"cpu_{cpu_kind}", round(Fraction(private, n)), f"{case_id} minus solo grants", True)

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
        jobs, homes, scopes, counters = [], {}, [], []

        def job(id, price="", clock=None, after=(), **fields):
            jobs.append(dict(id=id, price=price, clock=clock, after=list(after), **fields))
            return id

        def region(id, address, size):
            homes[id] = dict(object=id, space="rdram", address=int(address, 16), bytes=size)

        def request(id, obj, offset, width, who, op, prev, price="grant", clock=None, **fields):
            return job(id, price, clock, prev, request=dict(id=obj, object=obj, offset=offset,
                                                           bytes=width, requester=who, direction=op), **fields)

        def scope(id, start, end):
            scopes.append(dict(id=id, start=start, end=end))

        count = int(case["pi"])
        if count:
            interrupt = case.get("path", "1") == "1"
            prev = []
            for i in range(case.get("pi_count", 2)):
                obj = f"pi{i}"
                start = job(f"{obj}/issue", f"{obj}_setup", "pi", prev, at=self.offset["pi"])
                base = int(case["dst"], 16) + i * 0x11000
                region(obj, f"{base:x}", count)
                basis = max(27648, count)
                byte_price = f"{obj}_byte"
                if count > 27648:
                    byte_price = f"{obj}_wide"
                    self._price(byte_price, round(self.pi_rate[i] * basis), "extrapolated solo PI byte price")
                if case.get("historical"):
                    byte_price = "nov_pi_byte"
                    self._price(byte_price, case["pi_private_ps"], "November PI idle window, DOM1 (5,4,15,0)")
                    start = jobs[-1]["id"]
                    jobs[-1]["price"] = ""
                fills, drains = [], []
                for n, (offset, width) in enumerate(pieces(base, case.get("pi_prefix", count),
                                                           self.pi_burst, self.row)):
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
                if not i and case.get("pi_count", 2)==2:
                    prev = [job("handover", "handover" if interrupt else "poll_handover", "cpu", [end])]
        size = int(case["cpu_b"])
        if size:
            kind = case["cpu_kind"] if "cpu_kind" in case else {
                "1": "fill", "2": "writeback", "3": "uncached"
            }[case["cpu"]]
            width = case.get("cpu_width", 4 if kind == "uncached" else 16)
            op = case.get("cpu_op", "write" if kind == "writeback" else "read")
            region("cpu", case["cpu_addr"], size)
            start = job("cpu/launch", at=self.offset["cpu"], clock="cpu")
            prev = start
            price = case.get("cpu_price", f"cpu_{kind}")
            if case.get("writeback_buffer"):
                if (kind, op, width) != ("writeback", "write", 16) or case.get("observer"):
                    raise ValueError("this write buffer path requires clean 16 B cache writebacks")
                from writeback import buffered_loop
                prev = buffered_loop(self, job, request, size, start, price, case["writeback_buffer"])
            else:
                for offset in range(0, size, width):
                    if case.get("observer") and offset % 16 == 0:
                        from observer import step
                        prev = step(job, case, offset, prev)
                    prev = request(f"cpu/{offset}", "cpu", offset, width, "cpu", op, [prev], price, "cpu")
            scope("cpu", start, prev)
            cpu_end = prev
        elif case.get("window_ps"):
            source = "linked 2,000,000-iteration C register spin, three instructions each" if case.get("prospective") else "November idle window"
            self._price("window", case["window_ps"], source)
            start = cpu_end = job("cpu/window", "window", "cpu")
            scope("cpu", start, cpu_end)
        if case.get("observer") and size:
            for register in ("pi-status", "sp-status"):
                counters.append(dict(id=register, start="cpu/launch", end=cpu_end,
                                     kind="start", prefix="obs/", suffix=f"/{register}"))
        size = int(case["sp"])
        if size:
            region("sp_src", case["sp_src"], 65536 if case.get("stream") else size)
            if not case.get("stream"):
                region("sp_dst", case["sp_dst"], size)
            start = job("sp/launch", at=self.offset["rsp"], clock="rsp")
            prev = start
            service_kind, cycles_per_command = self.sp_service
            command = 0
            for n, (desc, obj, op, _, bursts) in enumerate(dma_parts(case, self.sp_burst, self.row)):
                if case.get("stream"):
                    # The 2048 B buffer is queued one descriptor ahead.
                    # Private DMA pacing remains between grants in the active descriptor.
                    prev = job(f"{desc}/dma", clock="rsp", after=[prev])
                else:
                    price = "sp_start" if not n else ("sp_to_write" if op=="write" else "sp_to_read")
                    if case.get("prospective"):
                        price = f"observer_{price}"
                    prev = job(f"{desc}/dma", price, "rsp", [prev])
                dma_start = prev
                for offset, width in bursts:
                    price = case.get("sp_request_price","grant")
                    reserve = self.sp_reservation_bytes
                    fields = {"reservation": f"{desc}/{offset//reserve}"} if reserve else {}
                    if cycles_per_command:
                        cycles = round((command+1) * cycles_per_command) - round(command * cycles_per_command)
                        price = f"rsp_{service_kind}_{cycles}"
                        if price not in self.machine["prices"]:
                            self._price(price, cycles * self.bus["cycle_ps"] if service_kind=="private" else 0,
                                        "observer C isolated SP command residual", True)
                            if service_kind=="wire":
                                self.machine["prices"][price]["wire_cycles"] = point(cycles,
                                    "observer C isolated SP command residual, wire-service hypothesis")
                    command += 1
                    prev = request(f"{desc}/{offset}", obj, offset, width, "rsp", op, [prev],
                                   price=price, clock="rsp", **fields)
            scope("sp_last_busy", dma_start, prev)
            halt = "observer_sp_halt" if case.get("prospective") else "sp_halt"
            prev = job("sp/halt", "" if case.get("stream") else halt, "rsp", [prev])
            scope("sp_busy", start, prev)
            if case.get("observer"):
                job("obs/tail/sp-status", "mmio_sp_status", "cpu", [cpu_end] if int(case["cpu_b"]) else [],
                    signal=prev, retry_ps=case["observer_tail_ps"],
                    observe_flag=prev, latch_flag="obs/sp-seen", unless_flag="obs/sp-seen",
                    io_address=0x04040010)
                scope("sp", start, "obs/sp-seen")
            else:
                scope("sp", start, prev)
        if case.get("historical"):
            for key, requester in (("pi_bytes", "pi"), ("sp_bytes", "rsp")):
                counters.append(dict(id=key, start="cpu/launch" if int(case["cpu_b"]) else "cpu/window",
                                     end=cpu_end, kind="release", requester=requester, amount="bytes"))
        work = dict(schema="ground.workload.v1", id=case["id"], phase="probe", jobs=jobs,
                    scopes=scopes, window_counts=counters)
        if case.get("historical"):
            work["scopes"] = [row for row in scopes if row["id"]=="cpu"]
            work["stop_after"] = cpu_end
        return work, dict(schema="ground.layout.v1", homes=list(homes.values())), self.machine


def evaluate(binary, model, case, directory, counts_per_ps):
    values = model.inputs(case)
    paths = []
    for key, value in zip(("work", "layout", "machine"), values, strict=True):
        path = directory / f"{key}.json"
        path.write_text(json.dumps(value))
        paths.append(path)
    raw = subprocess.run([binary, *paths, "--summary"], capture_output=True, text=True)
    if raw.returncode:
        raise RuntimeError(f"{model.machine['id']}/{case['id']}: {raw.stderr}")
    counters = {row["id"] for row in values[0].get("window_counts", ())}
    return {metric: value if metric in counters else float(counts_per_ps * value)
            for metric, value in json.loads(raw.stdout).items()}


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
    from reground import score
    score(args)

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
    score.add_argument("--forecast-only", action="store_true", help="generate independent future arms")
    score.add_argument("--no-forecasts", action="store_true", help="keep an existing frozen forecast receipt")
    score.add_argument("--clean-receipt", type=Path, help="reuse a clean calibration receipt")
    args = parser.parse_args()
    if args.command == "compact":
        print(json.dumps(compact(json.loads(args.receipt.read_text())), separators=(",", ":")))
    else:
        run(args)


if __name__ == "__main__":
    main()
