"""Run with the built SystemC memory_run executable as the sole argument."""
import sys

from event_memory import cache_choices, load_table, simulate, walk


def cpu(events, in_cache_ps=0):
    return {"id": "cpu", "agent": "cpu", "in_cache_ps": in_cache_ps, "events": list(events)}


def cache(opcode, address):
    return {"op": "cache", "opcode": opcode, "address": address}


def dma(name, agent, address, bytes=256, release_ps=0):
    return {"id": name, "agent": agent, "release_ps": release_ps, "burst_bytes": bytes,
            "transfers": [{"address": address, "bytes": bytes, "direction": "write"}]}


def run(binary):
    def simulate_test(*jobs, prepare=()):
        return simulate(jobs, prepare=prepare, binary=binary)

    events = list(walk(("fetch", 0x1000, 4, 0), ("read", 0x1800, 4, 0),
                       ("write", 0x1810, 4, 0), count=8, step_ps=16_000))
    job = cpu(events, 128_000)
    sp, pi = dma("sp", "rsp", 0x2800), dma("cart", "cartridge", 0x100000, 128)
    cold = simulate_test(sp, pi, job)["cpu"]
    assert (cold["i_refills"], cold["d_refills"]) == (1, 2)
    assert cold["bus_wait_ps"] > 0 and cold["end_ps"] > 128_000
    warm = simulate_test(sp, pi, job, prepare=events)["cpu"]
    assert warm["end_ps"] == 128_000 and warm["bus_wait_ps"] == 0

    # A refill arriving during the first RSP command wins FIFO before the
    # next 128 B command, or waits for both commands in a 256 B turn.
    reader = cpu([{"op": "read", "address": 0x100000, "before_ps": 16_000}], 16_000)
    shorter = dict(sp, burst_bytes=128)
    short_rows, long_rows = simulate_test(shorter, reader), simulate_test(sp, reader)
    assert short_rows["cpu"]["end_ps"] < long_rows["cpu"]["end_ps"]
    assert short_rows["sp"]["end_ps"] > long_rows["sp"]["end_ps"]
    assert simulate_test(shorter, reader, prepare=reader["events"])["cpu"]["end_ps"] == 16_000

    victim = {"op": "write", "address": 0x1200, "bytes": 8}
    # Same set, new physical tag. Hardware allocates without an input read
    # and posts the old line even when there is no subsequent data store.
    created = cpu([cache(0x0D, 0x3200)])
    dependent = dict(sp, after_drain=["cpu"])
    rows = simulate_test(created, dependent, prepare=[victim])
    wrote = rows["cpu"]
    assert wrote["d_refills"] == 0 and wrote["writebacks"] == 1
    assert wrote["end_ps"] < wrote["drain_ps"] == rows["sp"]["start_ps"]
    for opcode, expected_writes, expected_fills in ((0x19, 1, 0), (0x15, 1, 1), (0x11, 0, 1), (0x01, 1, 1)):
        observed = simulate_test(cpu([cache(opcode, 0x1200), dict(victim, op="read")]),
                                 prepare=[victim])["cpu"]
        assert observed["writebacks"] == expected_writes and observed["d_refills"] == expected_fills
    code = {"op": "fetch", "address": 0x4000}
    observed = simulate_test(cpu([cache(0x10, 0x4000), code]), prepare=[code])["cpu"]
    assert observed["i_refills"] == 1

    def launch(buffers, bus=()):
        loads = [dict(address=k * 1024, bytes=1024, direction="read", work_ps=5_000_000) for k in range(8)]
        return simulate_test(dict(id="sp", agent="rsp", burst_bytes=128, buffers=buffers, transfers=loads), *bus)["sp"]["end_ps"]
    cart = dict(id="cart", agent="pi", burst_bytes=128, staging_bursts=2, source_ps_per_byte=16_000,
                transfers=[dict(address=0x10000, bytes=8192, direction="write")])
    one, two = launch(1), launch(2)
    assert 40_000_000 < two < 43_000_000 < 58_000_000 < one      # only the first load is waited for
    assert launch(1, [cart]) - one > 5 * (launch(2, [cart]) - two) > 0

    first, late = dict(id="a", agent="wait", ps=100, lanes=["x"]), dict(id="b", agent="wait", ps=10, lanes=["y"], after_start=["a"])
    rows = simulate_test(first, late, dict(id="c", agent="wait", ps=5, lanes=["x", "y"]))
    assert (rows["b"]["start_ps"], rows["c"]["start_ps"], rows["c"]["end_ps"]) == (0, 100, 105)
    counted = dict(id="cpu", agent="cpu", in_cache_ps=1_000_000, lines=dict(refills=10, writebacks=4, address=0, span=4096))
    rows = simulate_test(counted)["cpu"]
    assert (rows["d_refills"], rows["writebacks"]) == (10, 4) and rows["end_ps"] > 1_000_000

    refresh = {"id": "ref", "agent": "refresh", "cycles": 16, "close_banks": [0]}
    observed = simulate_test(refresh, job)
    assert observed["ref"]["bus_service_ps"] == 16 * 16_000
    assert observed["cpu"]["bus_wait_ps"] >= observed["ref"]["bus_service_ps"] - events[0]["before_ps"]

    stores = list(walk(("write", 0x2000, 4, 4), count=10))
    choices = cache_choices(cpu(stores), writable=[(0x2000, 48)], live=[(0x201C, 4)], binary=binary)
    assert choices["inserted_lines"] == (0x2000,)
    assert choices["create_dirty_timing"]["d_refills"] == 2
    assert choices["original_timing"]["d_refills"] == 3
    early_read = dict(stores[0], op="read")
    assert not cache_choices(cpu([early_read, *stores[:4]]), writable=[(0x2000, 16)],
                             binary=binary)["inserted_lines"]
    assert not cache_choices(cpu(stores[:4]), writable=[(0x2000, 16)],
                             beside=[dma("dma", "rsp", 0x200c, 4)], binary=binary)["inserted_lines"]
    table = load_table(job, rsp={"off": [], "on": [sp]}, cartridge={"off": [], "on": [pi]}, binary=binary)
    assert len(table) == 4 and all(row["duration_ps"] >= 128_000 for row in table)
    print("event memory integration passed")


if __name__ == "__main__":
    run(sys.argv[1])
