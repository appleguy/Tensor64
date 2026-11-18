import pytest

from .falcon_w8_source_tick import Entry, card_commands, entries, lower


def test_blocking_command_alignment_boundary():
    assert card_commands(0, 17 * 512 + 5) == [
        (10000000, 16, True, 8192), (10000016, 1, True, 512),
        (10000017, 1, False, 5),
    ]
    assert card_commands(16, 8192) == [
        (10000000, 16, False, 8176), (10000016, 1, False, 16),
    ]
    assert card_commands(1, 8192 * 2) == [
        (10000000, 16, False, 8191), (10000016, 16, False, 8192),
        (10000032, 1, False, 1),
    ]


def test_topology_full_head_cannot_be_substituted_or_timed():
    head = Entry(32768, 512, 1024, 32, 2**20, 589824, 524288, 32768)
    matrix = Entry(32, 32, 32, 1, 2**26, 1152, 1024, 17)
    r = lower([head] + [matrix] * 216, 1024)
    events = r["events"]
    assert [e["after"] for e in events] == [None, *range(len(events) - 1)]
    assert events[0]["tensor"] == 0 and events[0]["slab"] == 1
    assert [e["slab"] for e in events if e["phase"] == "head" and e["op"] == "read_slab"] == list(range(32))
    assert r["total"]["macs"] == 216 * 1024 + 32768 * 512
    assert r["prediction_ms"] is None and all(e["time_ticks"] is None for e in events)
    assert any(e["op"] == "greedy_and_logits_crc" for e in events)
    with pytest.raises(ValueError, match="embedding token"):
        lower([head], -1)
    with pytest.raises(ValueError, match="pinned"):
        entries(b"untrusted bank")
