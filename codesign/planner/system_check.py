"""system.py against console figures that none of its constants come from. I had read all but AHEAD 8 before writing system.py, so the others are "not fitted",
not blind. Run through `python3 -B system.py --check`. Every row is printed, near or far."""
import statistics as st, model, system as Y, timing as T
PROBE = {1: (40874, {8: 41018, 16: 41560, 32: 42226, 63: 43244}), 4: (153273, {8: 153389, 16: 153666, 32: 154743, 63: 155865}), 10: (370225, {8: 369931, 16: 370614, 32: 371333, 63: 372375})}     # sdmem-20261223/console/probe, us a token
COUNTERS = {16: (75, 272), 32: (138, 540)}                               # queue_us, wait_us there; 8 and 63 are the fit
BOARD_AT = (*range(1, 15), "coda")                                        # n1_viz.h: the expert board is drawn at sites 1 to 15, the lanes at every site, the discs before the first visit
DRAWS = [("board, first build (RDP skipped every drawing)", 1837, BOARD_AT, 1.46), ("board, viz3-demotest", 3734, BOARD_AT, 3.20), ("board, viz4-demotest", 2275, BOARD_AT, 3.16), ("lanes", 3029, (-2, -1, *range(15), "coda"), 1.93), ("discs", 938, (-1,), -1.03)]
AHEAD8 = "/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/ahead8-20261224"     # tensor64-sc64, 4:39 AM PST 12-24, after data/prediction-ahead-8.json was committed
BOARD = 512 * 30 * 2                                                      # bytes of the whole display area, the most one drawing can blend; the RDP's real time in the decoder is not measured

def stream(mib, n):
    """The probe's token on the machine: transfers of 41,280 bytes with the probe's own spacing (from its row without records), n records queued first and collected last"""
    k = -(-mib * 1048576 // 41280); t = model.pi_us("fast", 41280); none = PROBE[mib][0]; m = Y.System({i: [] for i in range(5)}, {i: [] for i in range(5)}, 41280 / t, 0, 1, none / k - t); m.q = [[i, 41280, 0, 0] for i in range(k)]; m.hold = False
    if n: m.sd_queue(n)
    m.kick(); m.wait_item(k, "load"); m.now += m.gap / 1000
    if n: m.sd_collect(n, 72)
    assert not Y.faults(m); return m.now * 1000

def ahead8():
    """The one blind row: AHEAD 8 against 16, every position. Returns {position: (model 16, model 8, console 16, console 8)}"""
    con = {a: {int(l.split()[2]): float(l.split()[5]) for l in open(f"{AHEAD8}/a{a}/guest_usb.log", errors="replace") if l.startswith("T 0 ")} for a in (16, 8)}
    mod = {a: Y.positions(ahead=a) for a in (16, 8)}; return {p: (mod[16][p], mod[8][p], con[16][p], con[8][p]) for p in range(6, 64)}

def main(z):
    x = ahead8(); d = [(b - a, f - e) for a, b, e, f in x.values()]; r = sorted(m - c for m, c in d); n = len(d)
    print(f"\nAHEAD 8 for 16 (ms a token), blind: model, console\n  mean of positions 6-63: {sum(m for m, _ in d) / n:+.2f}, {sum(c for _, c in d) / n:+.2f}    position 55: {x[55][1] - x[55][0]:+.2f}, {x[55][3] - x[55][2]:+.2f}")
    print(f"  one position, model minus console: middle {r[n // 2]:+.1f}, from {r[0]:+.1f} to {r[-1]:+.1f}, {sum(abs(v) <= 3 for v in r)} of {n} within 3 ms; correlation {st.correlation(*zip(*d)):.2f}")
    for a, i in ((16, 0), (8, 1)): e = sorted(v[i] - v[i + 2] for v in x.values()); print(f"  whole token, AHEAD {a}: model minus console, middle {e[n // 2]:+.1f}, from {e[0]:+.1f} to {e[-1]:+.1f}")
    print("\nSD card (us): model, console"); s = Y.sd()
    for n, (q, w) in COUNTERS.items(): print(f"  probe, {n} records: queue {s['queue'] + n * s['queue_job']:.0f}, {q}; collect {n * (model.pi_us('boot', 72) + s['take']):.0f}, {w}")
    for r in model.rows("sd", lambda r: r["set"] == "held" and r["path"] == "queued"):
        k = int(r["sectors_or_depth"]); one = model.sd_us("one_job", "queued", 1); v = s["start"] + k * s["each"] if r["kind"] == "batch" else one + (k - 1) * s["next"]
        print(f"  {r['kind']} of {k}, load {r['load']}: {v:.0f}, {r['p50_us']}   ({100 * (v / float(r['p50_us']) - 1):+.1f}%)")
    print("  probe token, change against no records:")
    for mib, (none, rows) in PROBE.items(): print(f"    {mib:2d} MiB: " + "  ".join(f"{n}: {stream(mib, n) - stream(mib, 0):+.0f}, {v - none:+d}" for n, v in rows.items()))
    print("\nPicture off (ms a token): model with CPU work 0% to 100% memory, console"); b = Y.mean(); f = lambda d: [Y.mean(display=d, cpu_mem=c) - b for c in (0, 1)]
    print("  mean of positions 6-63: %.2f to %.2f," % tuple(f("off")), "-4.43    position 55: %.2f to %.2f," % tuple(Y.token(display="off", cpu_mem=c).now - z.now for c in (0, 1)), "-4.2")
    print("\nLive drawing (ms a token, mean): model without and with the RDP blending the whole area, console. The CPU time of the drawing is the console's own")
    for name, us, at, got in DRAWS: print(f"  {name}: {Y.mean(Y.drawing(us, at)) - b:+.2f} to {Y.mean(Y.drawing(us, at, BOARD * len(at), 'blend')) - b:+.2f}, {got:+.2f}   (drawing {us / 1000:.2f} ms of CPU)")
