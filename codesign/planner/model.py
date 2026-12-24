"""The machine in one place: every unit, bus and memory with rate, latency, sharing and alignment, and where each number comes from.
Status of a constant: console = measured on the real machine; vendor = manual; assumed = nobody measured it. The planner's own costs (kernel times,
CPU work, card rate inside the decoder) come from timing.calibration(), i.e. the console trace; those here cover what that trace cannot show: other
sizes, SD, sharing. `predict()` covers tensor64-sc64's held-out cells from the fit cells alone; predictions.json was frozen before those were read."""
import csv, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SC64 = os.environ.get("T64_MEASURE", "/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/planner-measure-20261224")
MEM = "repo/docs/research_notes/2026-10-20_rdram_physical_answers_v1.md"; SD = "codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/sdmem-20261223/RESULT.md"; PM = "sc64/planner-measure-20261224 (fit rows)"
U = lambda value, unit, status, source: dict(value=value, unit=unit, status=status, source=source)
UNITS = {
  "CPU (VR4300)": dict(counter=U(46.875, "MHz", "vendor", "COUNT is half the pipeline clock, VR4300 manual"), icache=U([16384, 32], "bytes, line", "vendor", "VR4300 manual"), dcache=U([8192, 16], "bytes, line", "vendor", "VR4300 manual"),
    line_fill=U([427, 441], "ns per 16 B line", "console", MEM), read_uncached=U([350, 371], "ns per word", "console", MEM), write_uncached=U([112, 123], "ns per word", "console", MEM),
    work=U("per operation, emulator trace x 0.918", "", "console", "timing.calibration(): console/emulator ratio of one serialised token"), interrupt=U(0, "ms taken from CPU work by card interrupts", "assumed", "inside the measured gap; replay.py does not charge the CPU")),
  "RSP": dict(dmem=U(4096, "bytes", "vendor", "SGI RSP guide"), imem=U(4096, "bytes; kernel swaps are inside the measured kernel times", "vendor", "SGI RSP guide; paging model in codesign/tick_e2e/imem_paging.py"), launches="one at a time",
    dma=U("8-byte alignment, one active and one waiting", "", "vendor", "SGI RSP guide"), dma_1k=U([158, 173], "COUNT ticks per 1 KiB", "console", MEM), dma_4k=U([546, 568], "COUNT ticks per 4 KiB", "console", MEM), kernels=U("each launch's own time", "", "console", "timing.calibration()")),
  "Card bus (PI)": dict(rate=U(49.33, "MB/s inside the decoder", "console", "costs.py fit over the console trace"), start=U(11.76, "us per transfer", "console", "same fit"), gap=U(11.48, "us between transfers, interrupt handler", "console", "same trace"),
    align=U("8 bytes in RDRAM, 2 on the card; no transfer across a 128 KiB card page", "", "vendor", "decoder rule, ld_put and shape.transfers"), users="one at a time; SD jobs of the queue do not hold it until their data is collected"),
  "SD card": dict(sector_firmware=U(842, "us mean, one random sector (second run: 793)", "console", SD), sector_queued=U([374, 377], "us, one random sector (second run: 362)", "console", SD), next_sector=U(22, "us per further neighbouring sector", "console", SD), queue=U(263, "us of CPU and bus to queue 8 jobs", "console", SD), collect=U(1060, "us to collect 63 rows", "console", SD), write="not planned"),
  "RDRAM": dict(size=U(8388608, "bytes", "vendor", "with Expansion Pak"), other_row=U(433, "ns, same bank, other 2 KiB row (same row 354)", "console", MEM), pool=U("68 slots of 41,312 bytes at positions 48 to 63", "", "console", "n1_rsp.h slots_at and the console trace"), sharing="see shares()"),
  "RDP and display": dict(display=U([1.9, 8.3], "% of memory speed that the picture costs", "console", MEM), live=U([1.5, 3.2], "ms per token of live drawing", "console", SD), rdp="does no model work in the current build; its fill is a memory user in shares()", off=U([-4.2, -4.43], "ms a token with the 320x240 16-bit picture off, position 55 and mean of 6 to 63; already inside timing.calibration()", "console", "sc64/start-state-20261224"), tasks="system.py")}

def rows(name, keep): return [r for r in csv.DictReader(open(f"{SC64}/{name}.csv")) if keep(r)]
def line(points, x):
    p = sorted(points); i = max(1, min(len(p) - 1, next((k for k, (a, _) in enumerate(p) if a >= x), len(p) - 1))); (a, b), (c, d) = p[i - 1], p[i]; return b + (d - b) * (x - a) / (c - a)
def pi_us(profile, n): return line([(int(r["bytes"]), float(r["median_us"])) for r in rows("pi", lambda r: r["set"] == "fit" and r["profile"] == profile)], n)
def sd_us(kind, path, k): return line([(int(r["sectors_or_depth"]), float(r["p50_us"])) for r in rows("sd", lambda r: r["set"] == "fit" and r["kind"] == kind and r["path"] == path)], k)

def sd_seen_us(k, chunk):
    """When the CPU can see a queued read of k sectors beside a stream of card transfers of chunk bytes: at the end of the transfer that runs when the read completes.
    (earliest, latest, if both start together). The rule is tensor64-sc64's (planner-measure-20261224/RESULT.md); predict() keeps the old wrong assumption, because it is frozen."""
    t, p = sd_us("one_job", "queued", k), pi_us("fast", chunk); return t, t + p, -(-t // p) * p

NAMES = ("cpu", "rsp", "rdp", "pi")
def shares(vi, cpu=0, cpu_gap=0, rsp=0, rsp_delay=0, rsp_wr=0, rdp=0, pi=0):
    """MB/s of each memory user when they run together. Alone rates and pairs are measured; in a larger mix each user's time per byte grows by the sum
    of what the others add to it in pairs, each weighted with the traffic that user still gets (a fixed point)."""
    fit = [dict({k: float(v) for k, v in r.items() if k != "set"}) for r in rows("bus", lambda r: r["set"] == "fit" and int(r["vi"]) == vi)]
    def cell(**k): w = dict(cpu=0, cpu_gap=0, rsp_bytes=0, rsp_delay=0, rsp_write=0, rdp=0, pi_bytes=0); w.update(k); return next(r for r in fit if all(r[a] == b for a, b in w.items()))
    alone = {}
    if cpu: base = 1000 / cell(cpu=cpu)["cpu_MBps"]; slow = 1000 / cell(cpu=1, cpu_gap=64)["cpu_MBps"] - 1000 / cell(cpu=1)["cpu_MBps"]; alone["cpu"] = 1000 / (base + slow * cpu_gap / 64)
    if rsp:
        us = line([(b, b / cell(rsp_bytes=b)["rsp_MBps"]) for b in (16, 128, 1024, 2048, 4096)], rsp); wait = 2048 / cell(rsp_bytes=2048, rsp_delay=512)["rsp_MBps"] - 2048 / cell(rsp_bytes=2048)["rsp_MBps"]
        alone["rsp"] = rsp / (us * (cell(rsp_bytes=2048)["rsp_MBps"] / cell(rsp_bytes=2048, rsp_write=1)["rsp_MBps"] if rsp_wr else 1) + wait * rsp_delay / 512)
    if rdp: alone["rdp"] = cell(rdp=rdp)["rdp_MBps"]
    if pi: alone["pi"] = line([(b, cell(pi_bytes=b)["pi_MBps"]) for b in (4096, 65536)], pi)
    full = dict(cpu=dict(cpu=1), rsp=dict(rsp_bytes=2048), rdp=dict(rdp=1), pi=dict(pi_bytes=65536)); got = dict(alone)
    for _ in range(200):
        new = {}
        for u in alone:
            t = 1 / alone[u]
            for w in alone:
                if w != u: p = cell(**full[u], **full[w]); add = 1 / p[u + "_MBps"] - 1 / cell(**full[u])[u + "_MBps"]; t += max(0, add) * got[w] / p[w + "_MBps"]
            new[u] = 1 / t
        got = {u: (got[u] + new[u]) / 2 for u in new}
    return got

HELD = [dict(cpu=1, rsp=2048, rdp=1), dict(cpu=1, rsp=2048, pi=65536), dict(cpu=1, rdp=1, pi=65536), dict(rsp=2048, rdp=1, pi=65536), dict(cpu=1, rsp=2048, rdp=1, pi=65536), dict(rsp=64), dict(rsp=512), dict(pi=16384), dict(cpu=1, cpu_gap=16),
        dict(cpu=1, rsp=128, pi=65536), dict(cpu=1, cpu_gap=64, rsp=2048, rdp=1, pi=65536), dict(cpu=1, rsp=2048, rsp_delay=512, rdp=1, pi=65536), dict(cpu=1, rsp=128, rsp_delay=64, pi=16384), dict(cpu=2, rsp=2048, pi=65536),
        dict(cpu=1, rsp=2048, rsp_wr=1, pi=65536), dict(cpu=1, rsp=1024, rdp=2, pi=65536), dict(cpu=1, rsp=4096, pi=4096)]      # measure.c, bus_part()
def predict():
    out = {f"pi/{p}/{n}": pi_us(p, n) for p in ("fast", "slow", "boot") for n in (24, 72, 576, 1000, 1536, 3000, 6000, 10000, 41280, 50000, 100000)}
    for path in ("firmware", "queued"):
        for k in (2, 8): out[f"sd/one_job/{path}/{k}/none"] = sd_us("one_job", path, k)
    for k in (1, 2, 4, 8, 16): out[f"sd/one_job/queued/{k}/pi"] = sd_us("one_job", "queued", k)      # assumed: a card stream does not slow the SD job. Wrong beside long transfers, see sd_seen_us()
    out["sd/batch/queued/32/none"] = sd_us("batch", "queued", 32)
    for vi in (0, 1):
        for h in HELD:
            for u, v in shares(vi, **h).items(): out["bus/%d/%s/%s" % (vi, ",".join(f"{a}={b}" for a, b in h.items()), u)] = v
    return out

def score(frozen):
    """[(key, predicted, measured)] against the held-out rows"""
    out = []
    for r in rows("pi", lambda r: r["set"] == "held"): out.append((f"pi/{r['profile']}/{r['bytes']}", float(r["median_us"])))
    for r in rows("sd", lambda r: r["set"] == "held"): out.append((f"sd/{r['kind']}/{r['path']}/{r['sectors_or_depth']}/{r['load']}", float(r["p50_us"])))
    for r in rows("bus", lambda r: r["set"] == "held"):
        h = [("cpu", r["cpu"]), ("cpu_gap", r["cpu_gap"]), ("rsp", r["rsp_bytes"]), ("rsp_delay", r["rsp_delay"]), ("rsp_wr", r["rsp_write"]), ("rdp", r["rdp"]), ("pi", r["pi_bytes"])]
        for u in NAMES:
            if float(r[u + "_MBps"]): out.append(("bus/%s/%s/%s" % (r["vi"], ",".join(f"{a}={b}" for a, b in h if int(b)), u), float(r[u + "_MBps"])))
    return [(k, frozen.get(k), v) for k, v in out]

if __name__ == "__main__":
    f = f"{HERE}/data/predictions.json"
    if sys.argv[1:] == ["freeze"]:
        assert not os.path.exists(f), "already frozen"; b = json.dumps(predict(), indent=1).encode(); open(f, "wb").write(b); print(len(json.loads(b)), "predictions, sha256", hashlib.sha256(b).hexdigest())
    else:
        import statistics as st
        b = open(f, "rb").read(); print("frozen predictions sha256", hashlib.sha256(b).hexdigest()); s = score(json.loads(b)); lost = [k for k, p, _ in s if p is None]
        for kind in ("pi/fast", "pi/slow", "pi/boot", "sd/one_job/firmware", "sd/one_job/queued", "sd/batch", "bus/0", "bus/1"):
            e = sorted([(100 * (p / m - 1), k) for k, p, m in s if p is not None and k.startswith(kind)], key=lambda x: -abs(x[0]))
            if e: print("%-20s %3d cells, median error %4.1f%%, worst %+.1f%% (%s)" % (kind, len(e), st.median(abs(x) for x, _ in e), *e[0]))
        if lost: print("not predicted:", lost)
