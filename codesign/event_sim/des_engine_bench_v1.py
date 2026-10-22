"""Token-shaped DES micro-benchmark: SimPy 4.1.2 vs plain heapq (engine-choice check, 2026-10-22; note
docs/research_notes/2026-10-22_event_sim_engine_verify_v1.md). The two makespans differ by one ISR_T (600 ticks,
constant in token count): a tie-order difference between the hand-written loop and SimPy, not chased; it is why the
real model needs explicit same-tick ordering rules and exact-tick unit tests.
Run: <venv with simpy==4.1.2>/bin/python -I des_engine_bench_v1.py [tokens]

Per token: 10 physical layers x 2 PI loads into a 3-slot ring (PI capacity 1, next load issued by the completion ISR),
8 SD reads that own the cart bus (PI/SD exclusive), RSP runs 40 GEMV commands per layer after its slot is loaded,
CPU does a stage between commands batches and frees the slot. Integer CP0-like ticks. Durations are synthetic.
"""
import heapq
import sys
import time

import simpy

LAYERS, LOADS, SLOTS, CMDS, SDS = 10, 2, 3, 40, 8
PI_T, RSP_T, CPU_T, ISR_T, SD_T = 410_000, 9_000, 30_000, 600, 41_000


def simpy_tokens(n_tok):
    env = simpy.Environment()
    bus = simpy.Resource(env, 1)      # cart bus: PI DMA and SD reads exclusive
    rsp = simpy.Resource(env, 1)
    slots = simpy.Container(env, SLOTS, init=SLOTS)
    loaded = [env.event() for _ in range(n_tok * LAYERS)]
    n_ev = [0]

    def pi_chain():
        for k in range(n_tok * LAYERS):
            yield slots.get(1)
            for _ in range(LOADS):
                with bus.request() as r:
                    yield r
                    yield env.timeout(PI_T // LOADS)
                yield env.timeout(ISR_T)  # completion ISR on CPU
                n_ev[0] += 3
            loaded[k].succeed()

    def sd_reader():
        for t in range(n_tok):
            for _ in range(SDS):
                with bus.request() as r:
                    yield r
                    yield env.timeout(SD_T)
                n_ev[0] += 2
            yield env.timeout(PI_T * LAYERS // 2)

    def compute():
        for k in range(n_tok * LAYERS):
            yield loaded[k]
            for c in range(CMDS):
                with rsp.request() as r:
                    yield r
                    yield env.timeout(RSP_T)
                n_ev[0] += 2
            yield env.timeout(CPU_T)
            yield slots.put(1)
            n_ev[0] += 2

    env.process(pi_chain()); env.process(sd_reader()); done = env.process(compute())
    env.run(until=done)
    return env.now, n_ev[0]


def heap_tokens(n_tok):
    """Same model as an explicit event loop (FIFO tie-break by sequence id)."""
    q, seq = [], [0]
    now = 0
    n_ev = 0

    def at(t, fn, *a):
        seq[0] += 1
        heapq.heappush(q, (t, seq[0], fn, a))

    st = {"free_slots": SLOTS, "bus_busy": False, "bus_wait": [], "pi_k": 0, "pi_part": 0, "pi_waiting_slot": False,
          "loaded": set(), "cmp_k": 0, "cmp_waiting": True, "sd_t": 0, "sd_i": 0, "done": None}
    total = n_tok * LAYERS

    def bus_acquire(cb):
        if st["bus_busy"]:
            st["bus_wait"].append(cb)
        else:
            st["bus_busy"] = True
            cb()

    def bus_release():
        if st["bus_wait"]:
            cb = st["bus_wait"].pop(0)
            cb()
        else:
            st["bus_busy"] = False

    # PI chain
    def pi_next():
        if st["pi_k"] >= total:
            return
        if st["free_slots"] == 0:
            st["pi_waiting_slot"] = True
            return
        st["free_slots"] -= 1
        st["pi_part"] = 0
        pi_part()

    def pi_part():
        bus_acquire(lambda: at(now + PI_T // LOADS, pi_done))

    def pi_done():
        nonlocal n_ev
        bus_release()
        at(now + ISR_T, pi_isr)

    def pi_isr():
        nonlocal n_ev
        n_ev += 3
        st["pi_part"] += 1
        if st["pi_part"] < LOADS:
            pi_part()
            return
        k = st["pi_k"]
        st["loaded"].add(k)
        st["pi_k"] += 1
        if st["cmp_waiting"] and st["cmp_k"] == k:
            st["cmp_waiting"] = False
            at(now, cmp_start)
        pi_next()

    # SD reader
    def sd_next():
        if st["sd_t"] >= n_tok:
            return
        bus_acquire(lambda: at(now + SD_T, sd_done))

    def sd_done():
        nonlocal n_ev
        n_ev += 2
        bus_release()
        st["sd_i"] += 1
        if st["sd_i"] == SDS:
            st["sd_i"] = 0
            st["sd_t"] += 1
            at(now + PI_T * LAYERS // 2, sd_next)
        else:
            sd_next()

    # compute
    def cmp_start():
        st["c"] = 0
        rsp_cmd()

    def rsp_cmd():
        at(now + RSP_T, rsp_done)

    def rsp_done():
        nonlocal n_ev
        n_ev += 2
        st["c"] += 1
        if st["c"] < CMDS:
            rsp_cmd()
        else:
            at(now + CPU_T, cpu_done)

    def cpu_done():
        nonlocal n_ev
        n_ev += 2
        st["free_slots"] += 1
        st["cmp_k"] += 1
        if st["pi_waiting_slot"]:
            st["pi_waiting_slot"] = False
            pi_next()
        if st["cmp_k"] == total:
            st["done"] = now
            return
        if st["cmp_k"] in st["loaded"]:
            cmp_start()
        else:
            st["cmp_waiting"] = True

    at(0, pi_next)
    at(0, sd_next)
    while q and st["done"] is None:
        now, _, fn, a = heapq.heappop(q)
        fn(*a)
    return st["done"], n_ev


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    for name, f in (("simpy", simpy_tokens), ("heapq", heap_tokens)):
        t0 = time.perf_counter()
        mk, ev = f(n)
        dt = time.perf_counter() - t0
        print(f"{name:6s} tokens {n} makespan_ticks {mk} model_events {ev} wall {dt*1e3:.1f} ms "
              f"-> {dt/n*1e3:.3f} ms/token, {ev/dt/1e6:.2f} M model-events/s")
