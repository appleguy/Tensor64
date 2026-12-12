from codesign.event_sim.recurrent_schedule import MODES, build, show


def test_body_dma_and_carry():
    ops, payload = build("resident", loops=8)
    by = {op.name: op for op in ops}
    assert sum(payload[k] for k in payload if by[k].engine == "sp_dma" and ".w" in k) == 2_162_688
    assert sum(op.engine == "pi" for op in ops) == 0
    assert by["s01.cpu.params"].deps == ("s00.cpu.wb",)
    assert by["s00.r000.cpu.invalidate"].deps[0] == "s00.r000.publish"
    assert by["s00.r000.publish"].deps == ("s00.r000.out",)
    assert set(by["s00.r000.ready01"].deps) == {"s00.r000.w01", "s00.r000.mac00"}
    assert by["s00.r000.mac00"].deps == ("s00.r000.i01",)


def test_controls_and_intervals():
    views = {m: show(m, loops=3) for m in MODES}
    resident, stream, serial, sp = (views[m][0] for m in MODES)
    assert resident["ticks"] <= stream["ticks"] < serial["ticks"]
    assert resident["ticks"] < sp["ticks"]
    assert stream["engine_dma_bytes"]["pi"] == 65536
    assert stream["uncontended_service"]["rsp"] == resident["uncontended_service"]["rsp"]
    assert stream["four_engine_overlap_ticks"] > 0
    assert not resident["four_engine_overlap_ticks"]
    for summary, ops, _, spans in views.values():
        assert summary["ticks"] >= summary["no_contention_graph_ticks"]
        for op in ops:
            for dep in op.deps:
                assert spans[dep].end <= spans[op.name].start
    _, _, _, ss = views["sp_serial"]
    assert ss["s00.r000.w01"].end <= ss["s00.r000.mac00"].start
