"""The units the token replay left out: the SD card's queue, the graphics chip (RDP) and the picture, as tasks on tensor64-speed's clock beside CPU, RSP and
card bus. A task is put before an operation of the decoder's program; everything after it moves. Simulated with costs measured on the console.

    python3 -B system.py            what each new task costs in the token at position 55
    python3 -B system.py --freeze   data/prediction-system.json, once
    python3 -B system.py --record F data/forecasts-token.json from the FC and TR lines of an emulator log of the token ROM
    python3 -B system.py --check    against console figures that no constant here comes from, every miss shown

Resources: queueing holds CPU and card bus; the SD card works through its list alone; the CPU sees a finished read only while the card bus is idle, so at the
end of the transfer that runs then; collecting holds CPU and card bus. A drawing holds the CPU while its list is built, then the RDP. The picture is no task
but a constant share of memory. Memory: the RSP's time per byte grows with the RDP's traffic and with the picture, the RDP's with the RSP's and the card's
(pairs measured by tensor64-sc64, each weighted with the traffic that is there, as in model.shares()).

Three effects measured on the console on 12-24. The first is on in positions() and mean(): without it every position has position 55's CPU work, early positions get
card time the console does not have, and extra reads cost too little (62 against 69 slots: +4.62 ms, console +5.28; with it +5.25). token() is position 55 either way.
grow=True      attention costs the CPU more at later positions: attention(). Reads stay exact. grow=False gives the model of data/prediction-system.json.
               The absolute mean is about 3 ms lower with it, further from the console: a cost is missing that position 55's CPU work had partly hidden.
The other two are options, off by default, because the default reads exactly the bytes the console read:
card=True      the card's transfers take about 3% longer beside a large RSP launch: transfers(). Reads stay exact.
shared=True    the CPU's loops take longer beside an RSP launch: misses(). Reads one or two experts too many; RESULT.md says where and why.

The display is counted once: timing.calibration() was taken with the 320x240 16-bit picture on, so that picture adds nothing here. "off" takes its share away."""
import functools, math, sys
from dataclasses import dataclass
import model, shape as S, timing as T
from timing import speed

@functools.lru_cache(None)
def memory():
    """ms per byte. Fit rows only."""
    b = model.rows("bus", lambda r: r["set"] == "fit"); z = dict(cpu="0", cpu_gap="0", rsp_bytes="0", rsp_delay="0", rsp_write="0", rdp="0", pi_bytes="0")
    def c(u, vi=1, **k): w = dict(z, vi=str(vi), **{a: str(v) for a, v in k.items()}); return 1 / float(next(r for r in b if all(r[a] == v for a, v in w.items()))[u + "_MBps"]) / 1000
    R, D, P = dict(rsp_bytes=2048), dict(rdp=1), dict(pi_bytes=65536); full = dict(rsp=c("rsp", **R, **D), rdp=c("rdp", **R, **D), pi=c("pi", **D, **P))
    return dict(rsp_off=c("rsp", 0, **R) - c("rsp", **R), cpu_off=c("cpu", 1, cpu=1) / c("cpu", 0, cpu=1),
                fill=c("rdp", **D), blend=c("rdp", rdp=2), rdp_by_rsp=(c("rdp", **R, **D) - c("rdp", **D), full["rsp"]), rdp_by_pi=(c("rdp", **D, **P) - c("rdp", **D), full["pi"]),
                rsp_by_rdp=(full["rsp"] - c("rsp", **R), full["rdp"]), pi_by_rdp=(full["pi"] - c("pi", **P), c("rdp", **D, **P)))
C32 = 1 / 320.26e3 - 1 / 337.00e3                                    # planner-measure-20261224: RSP reads with the 32-bit picture against the 16-bit one, same probe

CPU_CYCLES_PER_MS = 93_750
RSP_CYCLES_PER_MS = 62_500

# Occupancy from NEC Table 7-14 and the physical FPU probe. The generic FPU
# kinds use normal operands. Use fmul_pow2 only for a known normal fast path.
_CPU_LATENCY = {
    "integer": 1, "branch": 1, "store": 1, "load": 2, "cop_move": 2,
    "imul32": 5, "imul64": 8, "idiv32": 37, "idiv64": 69,
    "fmove": 1, "fadd": 3, "fmul32": 5, "fmul64": 8, "fmul_pow2": 2,
    "fdiv32": 29, "fdiv64": 58,
}
_CPU_FP_BYPASS = {"fadd", "fmul32", "fmul64", "fmul_pow2", "fdiv32", "fdiv64"}
_CPU_PIPELINE_STALL = {"imul32", "imul64", "idiv32", "idiv64"} | _CPU_FP_BYPASS
_CPU_SHARED_UNIT = _CPU_PIPELINE_STALL | {"fmove"}


@dataclass(frozen=True)
class Vr4300Op:
    """One issued instruction on the actual path, including branch delay slots."""

    kind: str
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()


def vr4300_cycles(path):
    """Estimate a warm-cache VR4300 path with single issue and data interlocks.

    Name HI/LO, the FP condition bit and other implicit operands explicitly.
    Supply the taken path, with any executed delay-slot instruction in place.
    RDRAM misses, exceptions and interrupt costs need separate measurements.
    """
    issue = shared_until = dcache_until = 0
    ready = {}
    for op in path:
        latency = _CPU_LATENCY[op.kind]
        issue = max(issue, 0, *(ready.get(reg, (0, 0))[1] for reg in op.reads),
                    *(ready.get(reg, (0, 0))[0] for reg in op.writes))
        if op.kind in ("load", "store"):
            issue = max(issue, dcache_until)
        if op.kind == "store":
            dcache_until = issue + 2
        if op.kind in _CPU_SHARED_UNIT:
            issue = max(issue, shared_until)
            shared_until = issue + latency
        for reg in op.writes:
            completed = issue + latency
            ready[reg] = completed, completed + (op.kind in _CPU_FP_BYPASS)
        issue += latency if op.kind in _CPU_PIPELINE_STALL else 1
    return max(issue, shared_until, *(completed for completed, _ in ready.values()))


@dataclass(frozen=True)
class CpuSlice:
    """One indivisible, ordered render step, priced in VR4300 cycles.

    cycles includes instruction hazards and the work of entering the slice
    and checking completion again. ram_bytes counts fills and writebacks
    outside that cost, including instruction-cache fills when applicable.
    """

    name: str
    cycles: int
    ram_bytes: int = 0

    def __post_init__(self):
        if self.cycles <= 0 or self.ram_bytes < 0:
            raise ValueError("A CPU slice needs positive cycles and nonnegative RDRAM traffic")

    @classmethod
    def from_vr4300_path(cls, name, path, *, overhead_cycles=0, ram_bytes=0):
        return cls(name, vr4300_cycles(path) + overhead_cycles, ram_bytes)


def cpu_render_plan(machine, slices, *, ready_ms=0.0, deadline_ms=None, reserve_ms=0.0):
    """Place an ordered CPU render job in decoder waits on the existing replay.

    Earliest-fit preserves the most room for the remaining slices. The caller
    supplies a reserve for poll/IRQ jitter. A cache-missing slice can use a
    window free of RSP, RDP and PI work, priced at the console's CPU-only
    probe rate with the same VI mode. Cache-resident work can share the
    engines' windows. This is a forecast for a fixed trace and cache model.
    """
    bounds = (ready_ms, reserve_ms) if deadline_ms is None else (ready_ms, reserve_ms, deadline_ms)
    if any(not math.isfinite(t) or t < 0 for t in bounds):
        raise ValueError("CPU render times must be finite and nonnegative")
    end = machine.now if deadline_ms is None else min(machine.now, deadline_ms)
    async_waits = {"rsp", "rows", "w8", "load", "spin_rsp", "spin_load", "sd"}
    waits = [(max(a, ready_ms), min(b - reserve_ms, end), label)
             for a, b, label in machine.waits if label in async_waits]
    devices = sorted((a, b) for intervals in (machine.rsp, machine.bus, machine.rdp_spans)
                     for a, b, *_ in intervals if a < b)
    placements = []
    cursor = ready_ms
    for part in slices:
        duration = part.cycles / CPU_CYCLES_PER_MS
        for a, b, label in waits:
            start = max(a, cursor)
            if start + duration > b:
                continue
            cost = duration
            if part.ram_bytes:
                if machine.display not in ("16", "off"):
                    raise ValueError("CPU RDRAM cost has no measured rate for this VI mode")
                rate = pair_cost()["alone"]
                if machine.display == "off":
                    rate *= memory()["cpu_off"]
                cost += part.ram_bytes / rate
                for busy_from, busy_to in devices:
                    if busy_from >= start + cost:
                        break
                    if busy_to > start:
                        start = busy_to
            if start + cost <= b:
                cursor = start + cost
                placements.append((part.name, start, cursor, label))
                break
        else:
            break
    return placements


@functools.lru_cache(None)
def sd():
    """us. One list of n single sectors ends after start + n * each (fit rows 8 and 63); neighbours from the one-job fit rows. queue/take: sdmem-20261223, the probe's own counters at 8 and 63 records."""
    one, a, b = model.sd_us("one_job", "queued", 1), model.sd_us("batch", "queued", 8), model.sd_us("batch", "queued", 63); each = (b - a) / 55; boot = model.pi_us("boot", 72)
    q = (263 - 44) / 55; return dict(start=a - 8 * each, each=each, next=(model.sd_us("one_job", "queued", 16) - one) / 15, queue=44 - 8 * q, queue_job=q, take=(1060 - 138) / 55 - boot, limit=63)

BYTES = {speed.ROWS: 8256, speed.PAIR: 41280, speed.W8: 66048}          # weights an RSP launch reads, per block; those of attention are not known and count as 0

def counters(build):
    """P, K and T lines of tensor64-speed's four runs of one ROM (console or emu, plain or serial): {position: ms by counter}. The serial build waits out every RSP launch."""
    out, total = {}, {}
    for l in open(f"{T.SPEED}/{build}.log", errors="replace"):
        w = l.split()
        if l.startswith("P "): out[int(w[1])] = {k: float(v.rstrip("MB")) for k, v in (x.split("=") for x in w[2:])}
        elif l.startswith("K "): out[int(w[1])]["rsp"] = {k: float(v.split("/")[0]) for k, v in (x.split("=") for x in w[2:]) if "/" in v}
        elif l.startswith("T 0 "): total[int(w[2])] = float(w[5])
    for p, x in out.items(): x["ms"] = total[p]
    return out

@functools.lru_cache(None)
def attention():
    """What grows with the position, from the serial console build at 7, 23, 39 and 55: CPU ms inside the attentions (counter less the sums kernel, which it holds), and ms a token of the two attention kernels by 8 and 16 positions."""
    c = counters("console/serial"); return dict(cpu=[(p, x["attn"] - x["rsp"]["sums"]) for p, x in c.items()], dots=[(p // 8 + 1, x["rsp"]["dots"]) for p, x in c.items()], sums=[(p // 16 + 1, x["rsp"]["sums"]) for p, x in c.items()])
def grown(kind, p): a = attention()[kind]; by = dict(dots=8, sums=16)[kind]; return model.line(a, p // by + 1) / model.line(a, 55 // by + 1)

@functools.lru_cache(None)
def sections():
    """{operation: "attention" (softmax loops, from the end of the dots to the last sums launch) or "choose" (choice of the experts, beside a large ROWS launch)}; all other CPU work is "other"."""
    ops = T.program()[0]; out = {}; prev = None
    for i, o in enumerate(ops):
        if o == ("launch", speed.DOTS): a = next(j for j in range(i, len(ops)) if ops[j][0] == "sync"); b = [j for j in range(i, i + 40) if ops[j] == ("launch", speed.SUMS)][3]; out.update({j: "attention" for j in range(a, b)})
        if o == ("w8sum", 1) and prev == ("launch", speed.ROWS): out.update({j: "choose" for j in range(i, next(j for j in range(i, len(ops)) if ops[j][0] == "resume"))})
        if o[0] != "work": prev = o
    return out

@functools.lru_cache(None)
def softmax(): ops = T.program()[0]; return sum(ops[i][1] for i, x in sections().items() if x == "attention" and ops[i][0] == "work")

@functools.lru_cache(None)
def transfers(build="console/serial"):
    """How long the card's transfers take beside each kernel: least squares over the transfers of the serial trace, whose launches have a start and an end. ms per byte alone, ms a transfer, and extra ms per ms beside rows, pair and w8.
    Beside dots and sums no more than noise: 0. The emulator, the control, shows none."""
    import numpy as np; runs = []; X = []; y = []; at = go = None
    for t, c, a in T.load(f"{T.SPEED}/{build}.log"):
        if 0x10 <= c < 0x15: go = t
        elif 0x20 <= c < 0x25: runs.append((go, t, c - 0x20))
        elif c == 1: at = (t, a * 8)
        elif c == 2 and at: y.append((at[0], t, at[1])); at = None
    for a, e, n in y: x = [0.0] * 5; [x.__setitem__(k, x[k] + max(0, min(e, g) - max(a, f))) for f, g, k in runs]; X.append([n, 1] + x)
    c = np.linalg.lstsq(np.array(X), np.array([e - a for a, e, _ in y]), rcond=None)[0]; return dict(byte=float(c[0]), each=float(c[1]), beside={k: float(c[2 + k]) for k in range(3)}, all=[float(v) for v in c[2:]])

@functools.lru_cache(None)
def pair_cost():
    """The bus probe's pair of a CPU that only misses and an RSP that only moves memory: how much slower the CPU gets, ms per byte the RSP gets slower, and both rates in the pair (bytes/ms)"""
    r = lambda **k: next(x for x in model.rows("bus", lambda x: x["set"] == "fit" and x["vi"] == "1") if all(x[a] == k.get(a, "0") for a in ("cpu", "cpu_gap", "rsp_bytes", "rsp_delay", "rsp_write", "rdp", "pi_bytes")))
    c, v, both = float(r(cpu="1")["cpu_MBps"]), float(r(rsp_bytes="2048")["rsp_MBps"]), r(cpu="1", rsp_bytes="2048"); cb, vb = float(both["cpu_MBps"]), float(both["rsp_MBps"])
    return dict(cpu=c / cb - 1, rsp=(1 / vb - 1 / v) / 1000, alone=c * 1000, cpu_rate=cb * 1000, rsp_rate=vb * 1000)

@functools.lru_cache(None)
def misses(pick=None, both=False, card=False):
    """The part of the CPU's time that is memory misses, by section, from two console builds of one ROM: a counter in the plain build less the same in the serial build, where no RSP launch runs beside
    the CPU, less that difference in the emulator, which has the same code but no shared memory. choose: its own counter. other: the operand counter and what no counter holds. attention: the control, no more than noise.
    Solved with the RSP slowed too when both is set.
    pick: None for the mean of the four positions, min or max for the spread."""
    f = {b: counters(b) for b in ("console/plain", "console/serial", "emu/plain", "emu/serial")}; ratio = T.calibration()["cpu"]; waits = ("pi", "sd", "gemv", "idle", "pair", "load", "w8", "attn", "choose")
    def part(b, p, sec):
        x = f[b][p]; k = x.get("rsp", dict(rows=0, pair=0, dots=0, sums=0))
        return x["choose"] if sec == "choose" else x["attn"] - k["sums"] if sec == "attention" else x["gemv"] + x["ms"] - sum(x[w] for w in waits) - k["rows"] - k["pair"] - k["dots"]
    net = {sec: [part("console/plain", p, sec) - part("console/serial", p, sec) - ratio * (part("emu/plain", p, sec) - part("emu/serial", p, sec)) for p in f["console/plain"]] for sec in ("choose", "attention", "other")}
    take = pick or (lambda x: sum(x) / len(x)); spent = lambda m: {sec: sum(b - a for x, a, b in m.work_log if x == sec) for sec in net}; alone = spent(token(shared=False, card=card)); f = dict(attention=0.0, choose=0.3, other=0.1)
    for _ in range(12): got = spent(token(shared="both" if both else True, spread=f, card=card)); f = dict(attention=0.0, **{sec: f[sec] * take(net[sec]) / (got[sec] - alone[sec]) for sec in ("choose", "other")})      # until the recorded token shows what the console showed
    return dict(f, net=net)

class System(T.Cart):
    """cpu_mem: the part of the CPU's work that is memory reads (0 to 1, unknown). display: "16" as calibrated, "off" or "32"."""
    display = "16"; cpu_mem = 0.0; shared = False; card = False; spread = None; grow = False; position = 55
    rsp_cycle_delta = None
    def __init__(s, *a):
        super().__init__(*a); s.stall.update(sd=0.0, sd_bus=0.0); s.jobs = []; s.want = []; s.sd_end = 0.0; s.seen = 0; s.draws = []; s.rdp = []; s.at = 0.0; s.cpu_log = []; s.density = 0.0; s.work_log = []
        s.rdp_spans = []
        if s.display == "off": s.cpu *= 1 - s.cpu_mem * (1 - 1 / memory()["cpu_off"])
        elif s.display == "32": s.cpu *= 1 + s.cpu_mem * (C32 / (1 / 337.00e3))      # no CPU row for 32 bit: the RSP's share taken for it
    # the card beside the RSP
    def beside(s, a): f = transfers()["beside"].get(s.kind, 0); return f, max(0.0, s.rsp_end - max(a, s.rsp_from))
    def alongside(s):
        """A transfer that just started: the console's time alone, and longer for as long as the launch under way runs beside it"""
        c = transfers(); a, _, item, n = s.bus[-1]; f, left = s.beside(a); d = n * c["byte"] + c["each"]; end = a + d + f * min(d / (1 - f), left); s.cur = (end, n); s.bus[-1] = (a, end, item, n)
    # memory
    def rate(s, rsp, pi):                                             # ms per byte of the RDP, and its traffic, beside this RSP traffic (bytes/ms)
        m = memory(); return lambda base: base + m["rdp_by_rsp"][0] * min(1, rsp * m["rdp_by_rsp"][1]) + (m["rdp_by_pi"][0] if pi else 0)
    def rdp_to(s, t):
        """Let the RDP work until t. Which RSP launch and transfer ran is known up to now."""
        while s.rdp and s.at < t:
            j = s.rdp[0]; s.at = max(s.at, j[0])
            if s.at >= t: break
            busy = s.at < s.rsp_end and s.rsp_from <= s.at; pi = s.cur is not None; per = s.rate(s.density if busy else 0, pi)(j[2]); end = s.at + j[1] * per; stop = min([t, end] + ([s.rsp_end] if busy else []))
            s.rdp_spans.append((s.at, stop))
            j[1] -= (stop - s.at) / per; s.at = stop
            if stop == end: s.draws.append((j[3], end)); s.rdp.pop(0)
        if not s.rdp: s.at = max(s.at, t)
    def slowed(s, d, at):
        """d ms of RSP work that starts at `at`, beside what the RDP still has to do"""
        if not s.rdp or not s.density: return d
        m = memory(); per = s.rate(s.density, s.cur is not None)(s.rdp[0][2]); left = sum(j[1] for j in s.rdp) * per; f = 1 + s.density * m["rsp_by_rdp"][0] * min(1, m["rsp_by_rdp"][1] / per)
        return d * f if d * f <= left else left + d - left / f
    def work(s, i, ms):
        """CPU work of the program's operation i, ms alone. Beside an RSP launch it takes longer, by the pair's cost times the RSP's traffic.
        With shared="both" so does the launch. No console figure shows that half inside the decoder, so it is an estimate and not the default."""
        sec = sections().get(i, "other")
        if sec == "attention" and s.grow: ms *= 1 + (model.line(attention()["cpu"], s.position) - model.line(attention()["cpu"], 55)) / (s.cpu * softmax())
        if s.shared:
            left = s.rsp_end - s.now; f = (s.spread if isinstance(s.spread, dict) else misses(s.spread, s.shared == "both", s.card))[sec]
            if f and left > 0 and s.density:
                c = pair_cost(); F = 1 + f * c["cpu"] * min(1, s.density / c["rsp_rate"]); G = 1 + s.density * c["rsp"] * min(1, f * c["alone"] / F / c["cpu_rate"]) if s.shared == "both" else 1.0; v = min(ms * F, left * G)
                ms += v - v / F; s.rsp_end += v - v / G; s.rsp[-1] = (s.rsp[-1][0], s.rsp_end, s.rsp[-1][2])
        s.work_log.append((sec, s.now, s.now + ms)); return ms
    def launch(s, kind):
        j = s.n[kind]; d = s.dur[kind][j]; n = BYTES.get(kind, 0) * s.blk[kind][j]; e = d + n * (memory()["rsp_off"] if s.display == "off" else C32 if s.display == "32" else 0)
        if s.grow and kind in (speed.DOTS, speed.SUMS): e *= grown("dots" if kind == speed.DOTS else "sums", s.position)
        density = n / e  # Keep the calibrated DMA intensity for an issue-only change.
        cycle_delta = type(s).rsp_cycle_delta
        if cycle_delta is not None:
            e += cycle_delta(kind, s.blk[kind][j]) / RSP_CYCLES_PER_MS
            if not math.isfinite(e) or e <= 0:
                raise ValueError("The RSP issue delta needs a positive finite launch duration")
        s.until(s.rsp_end, "rsp"); s.run_to(s.now); s.rdp_to(s.now); s.density = density; s.dur[kind][j] = s.slowed(e, s.now)
        try: super().launch(kind)
        finally: s.dur[kind][j] = d
        if s.card and s.cur is not None:                              # the transfer under way when the launch starts
            f, left = s.beside(s.now); d = s.cur[0] - s.now; end = s.cur[0] + f * min(d / (1 - f), left); s.cur = (end, s.cur[1]); s.bus[-1] = (s.bus[-1][0], end, *s.bus[-1][2:])
    def run_to(s, t):
        while s.cur is not None and s.cur[0] <= t: x = s.cur[0]; s.rdp_to(x); super().run_to(x)
        s.rdp_to(t); super().run_to(t)
    def start(s, at):
        old = s.cur; super().start(at)
        if s.card and s.cur is not None and old is None: s.alongside()
        if s.cur is not None and old is None and s.rdp:
            m = memory(); end, n = s.cur; x = s.bus[-1]; per = s.rate(s.density, True)(s.rdp[0][2]); left = sum(j[1] for j in s.rdp) * per; end += min(1, left / (end - x[0])) * n * m["pi_by_rdp"][0] * min(1, m["pi_by_rdp"][1] / per)
            s.cur = (end, n); s.bus[-1] = (x[0], end, x[2], x[3])
    # tasks. Each is called at its place in the program
    def quiet(s, why="sd_bus"):                                       # no new transfer starts and the running one ends
        s.run_to(s.now); h = s.hold; s.hold = True
        if s.cur is not None: s.until(s.cur[0], why)
        return h
    def go(s, h): s.hold = h; s.kick()
    def hold_bus(s, us, name): a = s.now; s.now += us / 1000; s.cpu_log.append((a, s.now, name))
    def sd_queue(s, n, sectors=1):
        """n more jobs of so many neighbouring sectors. What does not fit into the card's list waits here for sd_pump()."""
        s.want += [sectors] * n; s.sd_pump()
    def sd_pump(s):
        if not s.want: return
        c = sd(); h = s.quiet(); s.seen = sum(e <= s.now for _, e, _ in s.jobs); n = min(len(s.want), c["limit"] - (len(s.jobs) - s.seen))
        if n > 0:
            s.hold_bus(c["queue"] + c["queue_job"] * n, "queue"); s.sd_end = max(s.sd_end, s.now + c["start"] / 1000)
            for k in s.want[:n]: a = s.sd_end; s.sd_end += (c["each"] + c["next"] * (k - 1)) / 1000; s.jobs.append((a, s.sd_end, k))
            del s.want[:n]
        s.go(h)
    def sd_ready(s, upto=None):
        """Wait until the first `upto` jobs are seen: at the end of the transfer that runs when the last one ends. Leaves the bus idle and held; returns the old hold."""
        upto = len(s.jobs) + len(s.want) if upto is None else upto
        while len(s.jobs) < upto: k = s.jobs[-1][1]; s.see(k); s.sd_pump()
        return s.see(s.jobs[upto - 1][1])
    def see(s, end):
        s.run_to(s.now)
        while True:
            if s.cur is None or end <= s.cur[0]:
                h = s.quiet(); s.until(end, "sd") if s.cur is None else None; s.hold = h; return h
            s.until(s.cur[0], "sd")
    def sd_collect(s, n, size, profile="boot", upto=None):
        """Wait, then copy n pieces of size bytes from the card's memory into RAM, with the bus held."""
        h = s.sd_ready(upto); s.hold = True; s.hold_bus(n * (model.pi_us(profile, size) + sd()["take"]), "collect"); s.go(h)
    def draw(s, cpu_us, size=0, kind="fill"):
        """cpu_us of list building, then size bytes for the RDP. Nothing in the decoder waits for the RDP."""
        a = s.now; s.now += cpu_us / 1000; s.cpu_log.append((a, s.now, "draw")); s.run_to(s.now)
        if size:
            s.rdp_to(s.now); s.rdp.append([s.now, size, memory()[kind], s.now])
            if s.rsp_end > s.now and len(s.rdp) == 1: s.rsp_end = s.now + s.slowed(s.rsp_end - s.now, s.now); s.rsp[-1] = (s.rsp[-1][0], s.rsp_end, s.rsp[-1][2])

@functools.lru_cache(None)
def places():
    """Where in the program a task can be put (index of the operation it comes before): "start", "rows" (the Engram rows are used), core visits 0 to 14, "coda", and -2, -1 as in N1_SITE."""
    ops = T.program()[0]; w = [i for i, o in enumerate(ops) if o == ("launch", speed.W8)]; first = [i for i, o in enumerate(ops) if o[0] == "pairfirst"]; needs = [i for i, o in enumerate(ops) if o[0] == "need"]
    def back(i):                                                       # the CPU work that prepares a launch belongs to it
        while ops[i - 1][0] == "work": i -= 1
        return i
    assert len(w) == 30 and all(first[v - 1] < w[2 * v] < first[v] for v in range(1, 15)); start = next(i for i, o in enumerate(ops) if o[0] == "resume")
    return {"start": start, -2: start, "rows": back(needs[5]), -1: back(needs[6]), **{v: back(w[2 * v]) for v in range(15)}, "coda": back(needs[-7]), "end": len(ops) - 1}

class Program:
    """The decoder's operations with tasks between them: speed's replay iterates, and each task runs on the machine when its place is reached."""
    def __init__(s, ops, m, tasks): s.ops, s.m, s.at = ops, m, {}; [s.at.setdefault(places()[p], []).append(f) for p, f in tasks]
    def __iter__(s):
        for i, o in enumerate(s.ops):
            for f in s.at.get(i, ()): f(s.m)
            yield ("work", s.m.work(i, o[1] * s.m.cpu) / s.m.cpu) if o[0] == "work" else o

def token(tasks=(), display="16", cpu_mem=0.0, shared=False, spread=None, card=False, rsp_cycle_delta=None):
    """The recorded token (position 55) with these tasks: [(place, function of the machine)]. As it stands: tensor64-speed's clock."""
    cls = type("Run", (System,), dict(display=display, cpu_mem=cpu_mem, shared=shared, spread=spread, card=card, rsp_cycle_delta=rsp_cycle_delta)); ops, needs, ticks, setup = T.program(); m = T.machine(cls); return speed.replay(Program(ops, m, tasks), needs, ticks, setup, m)

TEXT = f"{S.HERE}/data/forecasts-token.json"
def text(log=None):
    """Experts and forecasts of the words the console times. The token ROM takes the best word each time; data/forecasts.json is from the card build, which draws
    its words and leaves the token ROM's text at position 14. This is the token ROM itself in the emulator with the same log (tensor64-speed's fclog.py)."""
    import measured
    if log is None:
        return measured.recorded(TEXT)
    old, measured.DATA = measured.DATA, TEXT
    try:
        if log: measured.record(log)
        return measured.recorded()
    finally: measured.DATA = old

@dataclass(frozen=True)
class Screen:
    """N1 RGB16 at 240 lines. Padding changes placement, never scanout traffic."""
    width: int = 320
    buffers: int = 2
    padding: int = 0

    def __post_init__(self):
        if self.width not in (320, 640) or self.buffers < 1 or self.padding < 0:
            raise ValueError("expected a 320 or 640 pixel screen, allocated buffers and nonnegative padding")

    @property
    def allocated(self):
        return self.width * 240 * 2 * self.buffers + self.padding

    @property
    def traffic(self):
        # Existing double-traffic sensitivity for wide RGB16 scanout.
        return "32" if self.width == 640 else "16"


def positions(tasks=(), display="16", cpu_mem=0.0, at=range(6, 64), ahead=16, what="ms",
              grow=True, shared=False, spread=None, card=False, memory=0, boot=None, *,
              free=None, history=None, boot_screen=None):
    """Replay visits and forecasts on the traced N1 compute path.

    boot and free describe one measured heap after allocating boot_screen.
    Set display to a Screen to charge its *change* in bytes once. memory is
    extra simultaneous heap use. Explicit display strings preserve the old
    traffic-only controls. Addresses and allocator fragmentation are unpriced.
    history is the pair from measured.recorded(path), defaulting to the token
    build. The program still requires the traced 15 visits of 32 experts.
    """
    import ahead as A, measured
    route, fc = text() if history is None else history
    if isinstance(display, Screen):
        memory += display.allocated - (boot_screen or Screen()).allocated
        display = display.traffic
    elif boot_screen is not None:
        raise ValueError("boot_screen requires a target Screen")
    base = measured.BASE if boot is None else boot
    # Releasing a buffer alone does not prove the allocator can grow the
    # resident pool. Supply the measured new boot count to claim those slots.
    if memory > 0:
        base -= lost(memory, FREE if free is None else free)
    real = T.program(); old = (T.program, A.M, A.NS); made = []; now = []
    class Run(System, old[1]):
        def __init__(s, *a): super().__init__(*a); made.append(s); s.todo = iter(now)
    Run.display, Run.cpu_mem, Run.grow, Run.shared, Run.spread, Run.card = display, cpu_mem, grow, shared, spread, card
    class Lazy(Program):
        def __init__(s): super().__init__(real[0], None, tasks)
        def __iter__(s): s.m = made[-1]; s.m.position = next(s.m.todo); return super().__iter__()
    places(); softmax(); misses(spread, shared == "both", card) if shared and not isinstance(spread, dict) else None; out = {}
    try:
        T.program, A.M = (lambda: (Lazy(), *real[1:])), Run
        for p in at:
            A.NS = A.slots(p, base)
            ids = range(p - 2, p + 1)
            now[:] = ids
            visits, predictions = [route[i] for i in ids], [fc[i] for i in ids]
            if history is not None and any(len(token) != S.SITES or any(len(v) != S.TOPK for v in token)
                                           for token in visits + predictions):
                raise ValueError("route does not match the traced 15 visits of 32 experts")
            out[p] = A.run(visits, predictions, ahead)[-1][what]
            assert not faults(made[-1]), faults(made[-1])[:3]
    finally: T.program, A.M, A.NS = old
    return out
RESERVE = 0x9000    # n1_rsp.h N1_RESERVE
FREE = 74544        # heap left at start-up on the console once the slots are taken (sc64/sdcopy-20261224, 69 slots); n1_rsp.h keeps RESERVE of it back
def lost(bytes_, free=FREE):
    """Expert slots that a buffer of this size costs: what the heap holds above the reserve goes first, then whole slots"""
    return max(0, -(-(bytes_ - (free - RESERVE)) // T.SLOT))
def mean(tasks=(), **k): p = positions(tasks, **k); return sum(p.values()) / len(p)

def drawing(us, at, size=0, kind="fill"): return [(p, lambda m: m.draw(us / len(at), size / len(at), kind)) for p in at]
def reads(n, at, use, take=512, profile="boot", sectors=1, pump=()):
    return [(at, lambda m: m.sd_queue(n, sectors))] + [(p, lambda m: m.sd_pump()) for p in pump] + [(use, lambda m: m.sd_collect(n, take, profile))]

def faults(m):
    """The rules, checked on the finished run: one user of a unit at a time, the bus free while a job is queued or collected"""
    bad = []; e = 1e-9
    for name, xs in (("card bus", sorted([(a, b) for a, b, *_ in m.bus] + [(a, b) for a, b, n in m.cpu_log if n != "draw"])), ("RSP", m.rsp), ("SD card", m.jobs)):
        bad += [f"{name}: {y[0]:.4f} starts before {x[1]:.4f}" for x, y in zip(xs, xs[1:]) if y[0] < x[1] - e]
    return bad

WAVES = tuple(range(6))
def freeze(path=f"{S.HERE}/data/prediction-system.json"):
    """A blind prediction that needs the new tasks: builds nobody has run. Changes against the unchanged token ROM, not absolute times."""
    import hashlib, json, os, time
    assert not os.path.exists(path), "frozen: never written twice"
    b = mean(grow=False); f = lambda **k: round(mean(grow=False, **k) - b, 2); sha = lambda n: hashlib.sha256(open(f"{S.HERE}/{n}", "rb").read()).hexdigest(); extra = 1047 / 63 * 256 / 1000
    sectors = {p: f(tasks=reads(256, "start", 6, 512, p, pump=WAVES)) for p in ("boot", "fast")}; lo, hi = f(display="32", cpu_mem=0), f(display="32", cpu_mem=1)
    json.dump(dict(written=time.strftime("%Y-%m-%d %H:%M %Z"), label="simulated, written before any console run of these builds", measure="sc64/n1 token ROM, first card prompt, mean of positions 6 to 63, change in ms a token against the same ROM without the change (one power cycle, plain build)",
        cases=dict(
            sectors_boot=dict(build="T64_SDL list reads: 256 single random sectors queued at the start of the token in lists of at most 63, refilled at the start of core visits 0 to 5; all waited for and copied whole into RAM with sl_take (boot card timing) at the start of visit 6; no checking inside the timed part", change_ms=sectors["boot"], range_ms=[round(sectors["boot"] - 1.5, 1), round(sectors["boot"] + extra + 1.5, 1)]),
            sectors_fast=dict(build="the same with the copy at the fast card timing (0x28)", change_ms=sectors["fast"], range_ms=[round(sectors["fast"] - 1.5, 1), round(sectors["fast"] + extra + 1.5, 1)]),
            wide_picture=dict(build="token.c with RESOLUTION_640x240 in place of 320x240, 16 bit: twice the picture bytes", change_ms=4.4, range_ms=[lo, hi],
                              why="The probe's 32-bit picture, also twice the bytes, costs the RSP as much again as the first picture did, and that one cost 4.43 ms on the console. The range is the model's own, CPU work 0% to 100% memory reads.")),
        wrong_if=["sectors: the range's upper end holds the 17 us a record that the probe's token shows beyond queue and copy; I read those as the probe's own compare. More than that means a cost this model lacks", "sectors_fast: a freshly landed sector read at fast timing has not been tried; if it returns wrong bytes the time does not count",
                  "wide picture: a change outside the range means that picture bytes are not what costs"],
        inputs=dict(T.fingerprint(), **{n: sha(n) for n in ("system.py", "ahead.py", "measured.py", "model.py", "data/routes.json", "data/forecasts-token.json")}, **{f"{n}.csv": hashlib.sha256(open(f"{model.SC64}/{n}.csv", "rb").read()).hexdigest() for n in ("pi", "sd", "bus")})), open(path, "w"), indent=1)
    print(open(path).read())

if __name__ == "__main__":
    if "--freeze" in sys.argv: freeze(); sys.exit()
    if "--record" in sys.argv: text(sys.argv[sys.argv.index("--record") + 1]); sys.exit()
    base = T.as_built().now; z = token(); print(f"token without new tasks {z.now:.2f} ms (tensor64-speed's clock {base:.2f})"); say = lambda n, m: print(f"{n:66s}{m.now - z.now:+7.2f} ms  {faults(m)[:2] or ''}")
    if "--check" not in sys.argv:
        for f in (0, 1): say(f"picture off, CPU work {100 * f}% memory", token(display="off", cpu_mem=f)); say(f"32-bit picture, CPU work {100 * f}% memory", token(display="32", cpu_mem=f))
        say("8 Engram rows, queued at the start, used after stem 0", token(reads(8, "start", "rows", 72)))
        for n in (63, 128, 256, 512):
            for use in (2, 6, 12):
                for prof in ("boot", "fast"): say(f"{n} sectors queued at the start, used at visit {use}, {prof} copy", token(reads(n, "start", use, 512, prof, pump=[v for v in range(use)])))
        for n in (38400, 153600): say(f"one fill of {n} bytes a visit, 150 us of CPU each", token(drawing(2250, range(15), 15 * n)))
    else: import system_check; system_check.main(z)
