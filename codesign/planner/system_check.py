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

LOGS = {32: f"{AHEAD8}/../ahead-ab-20261224/ahead32/run-a32-2/guest_usb.log", 16: f"{AHEAD8}/a16/guest_usb.log", 8: f"{AHEAD8}/a8/guest_usb.log"}
READ = {32: (20.49, 20.28, 20.45, 20.78), 16: (20.70, 20.53, 20.70, 20.70), 8: (21.32, 21.36, 21.61, 21.65)}     # the same logs, P lines at positions 7, 23, 39, 55, MB
def lines(f): return [l.split() for l in open(f, errors="replace") if l.startswith("T 0 ")]
def ahead():
    """Every position of three builds, model against console. AHEAD 8 for 16 was predicted blind on the wrong text (data/prediction-ahead-8.json); the figures here are on the right one, after the console's."""
    con = {a: {int(l[2]): float(l[5]) for l in lines(f)} for a, f in LOGS.items()}; at = range(6, 64)
    for name, k in MODELS.items(): one(name, con, {a: Y.positions(ahead=a, **k) for a in LOGS}, at)
    for a, got in READ.items():
        for name, k in MODELS.items(): print(f"  AHEAD {a}, MB read at 7, 23, 39, 55, {name}: " + " ".join(f"{v / 1e6:.2f}" for v in Y.positions(ahead=a, at=(7, 23, 39, 55), what="moved", **k).values()) + ",  " + " ".join(f"{v:.2f}" for v in got))
    print("  blind, AHEAD 16 to 8, as frozen: mean +11.1, position 55 +12.5")
OLD = dict(grow=False, shared=False, card=False); MODELS = dict(old=OLD, attention=dict(OLD, grow=True), card=dict(OLD, card=True), attention_card=dict(OLD, grow=True, card=True), attention_card_CPU=dict(grow=True, card=True, shared=True))
def one(name, con, mod, at):
    print(f"\nRead-ahead, positions 6-63 (ms), {name}: model, console")
    for a in LOGS: e = [mod[a][p] - con[a][p] for p in at]; print(f"  AHEAD {a}: mean {st.mean(mod[a].values()):.2f}, {st.mean(con[a][p] for p in at):.2f}; position 55 {mod[a][55]:.1f}, {con[a][55]:.1f}; one position: error {min(e):+.1f} to {max(e):+.1f}, mean size {st.mean(map(abs, e)):.2f}; mean error over 6-20, 21-42, 43-63: {st.mean(e[:15]):+.1f} {st.mean(e[15:37]):+.1f} {st.mean(e[37:]):+.1f}; correlation over 17-63 {st.correlation([mod[a][p] for p in at[11:]], [con[a][p] for p in at[11:]]):.2f}")
    for a, b in ((32, 16), (16, 8)): m, c = ({p: x[b][p] - x[a][p] for p in at} for x in (mod, con)); print(f"  {a} to {b}: mean {st.mean(m.values()):+.2f}, {st.mean(c.values()):+.2f}; position 55 {m[55]:+.1f}, {c[55]:+.1f}")

def main(z):
    ahead()
    print("\nSD card (us): model, console"); s = Y.sd()
    for n, (q, w) in COUNTERS.items(): print(f"  probe, {n} records: queue {s['queue'] + n * s['queue_job']:.0f}, {q}; collect {n * (model.pi_us('boot', 72) + s['take']):.0f}, {w}")
    for r in model.rows("sd", lambda r: r["set"] == "held" and r["path"] == "queued"):
        k = int(r["sectors_or_depth"]); one = model.sd_us("one_job", "queued", 1); v = s["start"] + k * s["each"] if r["kind"] == "batch" else one + (k - 1) * s["next"]
        print(f"  {r['kind']} of {k}, load {r['load']}: {v:.0f}, {r['p50_us']}   ({100 * (v / float(r['p50_us']) - 1):+.1f}%)")
    print("  probe token, change against no records:")
    for mib, (none, rows) in PROBE.items(): print(f"    {mib:2d} MiB: " + "  ".join(f"{n}: {stream(mib, n) - stream(mib, 0):+.0f}, {v - none:+d}" for n, v in rows.items()))
    print("\nPicture off (ms a token): model with CPU work 0% to 100% memory, console"); b = {n: Y.mean(**k) for n, k in MODELS.items()}
    for n, k in MODELS.items():
        z = Y.token(shared=k["shared"], card=k["card"]).now; f = lambda c: Y.token(display="off", cpu_mem=c, shared=k["shared"], card=k["card"]).now - z
        print(f"  {n}: mean of positions 6-63: " + " to ".join(f"{Y.mean(display='off', cpu_mem=c, **k) - b[n]:.2f}" for c in (0, 1)) + f", -4.43    position 55: {f(0):.2f} to {f(1):.2f}, -4.2")
    print("\nLive drawing (ms a token, mean): model without and with the RDP blending the whole area, console. The CPU time of the drawing is the console's own")
    for name, us, at, got in DRAWS: print(f"  {name}: " + "; ".join(f"{n} {Y.mean(Y.drawing(us, at), **k) - b[n]:+.2f} to {Y.mean(Y.drawing(us, at, BOARD * len(at), 'blend'), **k) - b[n]:+.2f}" for n, k in MODELS.items()) + f"; console {got:+.2f}   (drawing {us / 1000:.2f} ms of CPU)")
    print("\nCPU counters by position (ms): console plain build less serial build, less the same in the emulator"); m = Y.misses()
    for sec, v in m["net"].items(): print(f"  {sec}: " + " ".join(f"{x:+.2f}" for x in v) + f"   part that is misses {m[sec]:.3f} (RSP slowed too: {Y.misses(None, True)[sec]:.3f}; {Y.misses(min)[sec]:.3f} to {Y.misses(max)[sec]:.3f})")
