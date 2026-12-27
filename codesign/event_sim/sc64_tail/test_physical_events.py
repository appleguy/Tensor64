from codesign.event_sim.sc64_tail.physical_events import physical


def test_preserves_guest_bounds_and_unknowns():
    case = {"case": "a", "origin_count": 100, "total_count": 10, "buffers": {"addresses": [16, 32]},
            "launch_ids": [0], "poll_spans": [], "publications": [],
            "consumer_spans": [{"start": 5, "end": 10, "ram": 16, "source": "c"}],
            "transfers": [{"index": 0, "part": 0, "start": 2, "end": 6,
                           "launch_lo": 1, "launch_hi": 3, "join_lo": 4,
                           "offset": 64, "bytes": 8}]}
    result = physical(case)
    band = result["bands"][0]
    assert band["pi"][0]["launch"] == [1, 3]
    assert band["pi"][0]["join"] == [4, 6]
    assert band["head_read"] is None and band["raw"] is None
    assert band["carry"] and band["slot"] == 0 and band["source"] == "c"
    assert band["ram"] == 16
