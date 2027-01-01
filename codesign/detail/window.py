"""Lower an ordered CPU/device window to SystemC and compare the planner replay.

Times are integer ps in the detailed input, microseconds in the planner IR.
Source adapters supply work, linked requests, and causal edges separately from
the observations used to score. A missing address leaves a coarse device job.
"""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from occupancy import install
from observer import install_measured
from r7 import Model, pieces, point


PS_PER_US = 10**6
CPU_PS = 32000 / 3
RCP_PS = 16000
ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def measured_model(probe, calibration, status):
    model = Model(probe, read(ROOT / "r7-scenario.json"),
                  dict(id="expert-window", arbitration="fifo", sp_burst_bytes=128, pi_fifo_bytes=128))
    install(model, calibration["profile"])
    install_measured(model, status)
    return model


class Window:
    def __init__(self, model, name, occupancy):
        self.model = model
        self.name = name
        self.occupancy = occupancy
        self.jobs = []
        self.homes = {}
        self.edges = {}
        self.lanes = {}
        self.scopes = []
        self.unpriced = set()

    def add(self, key, lane=None, after=(), *, ps=0, price=None, source=None, remember=False, **fields):
        if price is None:
            if ps and not source:
                raise ValueError(f"{key}: priced work needs a source")
            if ps:
                price = f"window/{key}"
                self.model._price(price, round(ps), source)
            else:
                price = ""
        self.jobs.append(dict(id=key, price=price, clock=lane,
                              after=list(dict.fromkeys(x for x in after if x)), **fields))
        if remember:
            self.edges[key] = key, key
        return key

    def ordered(self, key, lane, after=(), **fields):
        out = self.add(key, lane, [self.lanes.get(lane), *after], **fields)
        self.lanes[lane] = out
        return out

    def request(self, key, lane, address, size, direction, after, price="grant"):
        base = dict(object=key, space="rdram", address=address, bytes=size)
        self.homes[key] = base
        return self.add(key, lane, after, price=price, basis=[0, size, size],
                        request=dict(id=key, object=key, bytes=size, requester=lane,
                                     direction=direction))

    def poll(self, key, flag, register, after=(), retry_cycles=4):
        price = {0x04040010: "mmio_sp_status", 0x04600010: "mmio_pi_status"}[register]
        return self.ordered(key, "cpu", after, price=price, io_address=register,
                            signal=flag, retry_ps=round(retry_cycles * CPU_PS))

    def cache(self, key, kind, address, width, direction, source_ps, source):
        # Cache reference includes issue. The raw CPU stream charges issue once.
        gross = round(source_ps - CPU_PS)
        overhead = next(self.model.grant_costs([(address, width, direction)]))
        type_name = {"cpu.cache.d.refill": "refill", "cpu.cache.d.writeback": "writeback",
                     "cpu.cache.u.uncached.4": "uncached"}.get(kind)
        occupied = self.occupancy["accesses"][type_name]["extra_wire_cycles"] if type_name else 0
        private = max(0, gross - overhead - occupied * RCP_PS)
        price = "window/" + key
        self.model._price(price, private, source, True)
        self.model.machine["prices"][price]["wire_cycles"] = point(occupied, "Task 21 occupancy profile")
        out = self.request(key, "cpu", address, width, direction, [self.lanes.get("cpu")], price)
        self.lanes["cpu"] = out
        return out

    def sp(self, key, address, size, direction, after):
        previous = list(after)
        for i, (offset, width) in enumerate(pieces(address, size, self.model.sp_burst, self.model.row)):
            cycles = round(self.occupancy["sp_cycles_per_command"] * (i + 1))
            cycles -= round(self.occupancy["sp_cycles_per_command"] * i)
            price = f"window/sp-burst-{cycles}"
            if price not in self.model.machine["prices"]:
                self.model._price(price, 0, "observer C solo SP command", True)
                self.model.machine["prices"][price]["wire_cycles"] = point(cycles, "observer C solo SP command")
            previous = [self.request(f"{key}/grant{i}", "rsp", address + offset, width,
                                     direction, previous, price)]
        return self.add(key, after=previous)

    def pi(self, key, address, size, after, service, source, direction="write", first_at=0):
        issue = self.add(f"{key}/issue", "pi", after, at=first_at, remember=True)
        chunks = list(pieces(address, size, self.model.pi_burst, self.model.row))
        # During streaming, hide solo drains behind the next cartridge fill up
        # to FIFO capacity. Use the referenced idle PI price once per command.
        drains = list(self.model.grant_costs((address + at, n, direction) for at, n in chunks))
        exposed = sum(drains) if self.model.pi_slots == 1 else drains[-1]
        budget = round(service.occupancy(size) * PS_PER_US) - exposed
        setup = round(service.fixed_us * PS_PER_US)
        if budget < setup:
            raise ValueError(f"{key}: PI price shorter than solo grant model")
        previous = self.add(f"{key}/setup", "pi", [issue], ps=setup, source=source)
        price = f"window/{key}/source"
        self.model._price(price, budget - setup, source)
        destinations = []
        for i, (offset, width) in enumerate(chunks):
            deps = [previous]
            if i >= self.model.pi_slots:
                deps.append(destinations[i - self.model.pi_slots])
            previous = self.add(f"{key}/fill{i}", "cartridge", deps, price=price,
                                basis=[offset, offset + width, size])
            destinations.append(self.request(f"{key}/drain{i}", "pi", address + offset, width,
                                             direction, [previous, *destinations[-1:]]))
        end = self.add(key, after=[destinations[-1]])
        self.edges[key] = issue, end
        return end

    def program(self, jobs, pi_price, sd_price, source):
        """The planner IR, retaining resource order, data and issue dependencies."""
        done, started = {}, {}
        for spec in jobs:
            name, resource = spec["id"], spec["resource"]
            deps = [done[key] for key in (*spec.get("after", ()), *spec.get("post_after", ()))]
            deps += [started[key] for key in spec.get("after_start", ())]
            if resource != "fence":
                deps += [self.lanes.get(resource)]
            start = self.add(f"{name}/start", after=deps, at=round(spec.get("ready_us", 0) * PS_PER_US))
            started[name] = start
            if resource == "PI":
                price = pi_price(spec["pi_class"])
                count, size = spec["starts"], spec["bytes"]
                if size % count:
                    raise ValueError("partial PI command")
                size //= count
                previous = start
                for i in range(count):
                    command = f"{name}/command{i}"
                    if "ram_address" in spec:
                        task = self.pi(command, spec["ram_address"] + i * size, size, [previous],
                                       price, source)
                    else:
                        self.unpriced.add("PI linked address unavailable; used aggregate idle price")
                        task = self.add(command, "pi", [previous], ps=price.occupancy(size)*PS_PER_US,
                                        source=source)
                    previous = self.add(command+"/handover", "cpu", [task],
                                        ps=price.handover_us*PS_PER_US, source=source)
                done[name] = self.add(name, after=[task])
                self.lanes[resource] = previous
            elif resource == "SD":
                price = sd_price(spec["sd_class"])
                if any(k in spec for k in ("sd_policy", "bank_samples", "join_after")):
                    raise ValueError("dynamic card joins/bank service need a cartridge producer")
                from prices import card_jump_us

                setup = spec["starts"] * price.fixed_us + card_jump_us(price, spec.get("jumps", 0))
                posted = self.add(name+"/command", "cartridge", [start],
                                  ps=setup * PS_PER_US, source=source)
                payload = spec["bytes"] / price.rate_MBps
                done[name] = self.add(name, "cartridge", [posted], ps=payload * PS_PER_US, source=source)
                self.lanes[resource] = name
            elif resource == "RSP" and spec.get("requests"):
                previous = start
                for i, req in enumerate(spec["requests"]):
                    key = f"{name}/dma{i}"
                    after = [previous]
                    if req.get("private_ps"):
                        after = [self.add(key+"/issue", "rsp", after, ps=req["private_ps"], source=source)]
                    previous = self.sp(key, req["address"], req["bytes"], req["direction"], after)
                done[name] = self.add(name, "rsp", [previous], ps=spec["work_us"]*PS_PER_US, source=source)
                self.lanes[resource] = name
            else:
                lane = {"CPU": "cpu", "RSP": "rsp", "fence": None}[resource]
                if lane == "rsp" and spec.get("work_us"):
                    self.unpriced.add("RSP DMA requests unavailable for aggregate kernels")
                done[name] = self.add(name, lane, [start], ps=spec.get("work_us", 0)*PS_PER_US,
                                      source=source)
                if resource != "fence":
                    self.lanes[resource] = name
            self.edges[name] = start, done[name]

    def input(self, selected=None):
        selected = self.edges if selected is None else {key:self.edges[key] for key in selected}
        work = dict(id=self.name, jobs=self.jobs,
                    report_edges=sorted({job for pair in selected.values() for job in pair}),
                    scopes=self.scopes)
        layout = dict(homes=self.homes)
        return dict(work=work, layout=layout, machine=self.model.machine, edges=selected,
                    unpriced=sorted(self.unpriced))


def run(binary, scratch, inputs):
    selected = inputs["edges"]
    with TemporaryDirectory(dir=scratch, prefix="window-") as directory:
        files = []
        for name in ("work", "layout", "machine"):
            p = Path(directory)/f"{name}.json"
            p.write_text(json.dumps(inputs[name], separators=(",", ":")))
            files.append(p)
        out = subprocess.run([binary, *files, "--edges"], capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(out.stderr.strip())
    receipt = json.loads(out.stdout)
    actual = receipt["edges_ps"]
    return {key: (actual[begin][0] / PS_PER_US, actual[end][1] / PS_PER_US)
            for key, (begin, end) in selected.items()}


def planner_edges(jobs, pi_price, sd_price):
    from io_program import run_program

    intervals = []
    total, work, transfers = run_program(jobs, pi_price, sd_price=sd_price, intervals=intervals)
    edges = {}
    pi = iter(transfers)
    for job, (_, start, end) in zip((j for j in jobs if j["resource"] != "fence"),
                                  intervals, strict=True):
        if job["resource"] == "PI":
            for _ in range(job["starts"]):
                _, end, _ = next(pi)
        edges[job["id"]] = (start, end)
    return total, work, edges


def errors(detail, replay, observed):
    rows = []
    for key in sorted(set(observed) & (detail.keys() | replay.keys())):
        measured = observed[key]
        row = dict(job=key, observed_us=measured)
        for label, values in (("systemc", detail), ("replay", replay)):
            if key in values:
                row[label+"_us"] = values[key]
                row[label+"_error_us"] = [a-b if a is not None and b is not None else None
                                          for a, b in zip(values[key], measured)]
        rows.append(row)
    return rows
