import pytest

from .falcon_w8_source_tick import Entry, card_commands, entries, lower, milestone_deltas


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


def test_milestone_deltas_partition_work_and_reject_nonterminal_capture():
    head = Entry(32768, 512, 1024, 32, 2**20 + 16, 589824, 524288, 32768)
    matrix = Entry(32, 32, 32, 1, 2**26 + 16, 1152, 1024, 17)
    r = lower([head] + [matrix] * 216, 1024)
    events = r["events"]
    deltas = milestone_deltas(events)
    assert tuple(deltas) == (
        "embedding_read", "embedding_row", "first_body_read", "first_body_gemv",
        "body_done", "first_head_crc", "full_head_crc",
    )
    for field in ("payload_bytes", "sector_bytes", "commands", "bounce_copy_bytes", "macs"):
        assert sum(d[field] for d in deltas.values()) == r["total"][field]
    assert deltas["embedding_read"]["commands"] == 73
    assert deltas["embedding_row"]["commands"] == 0
    assert deltas["first_body_read"]["macs"] == 0
    assert deltas["first_body_gemv"]["macs"] == 1024
    assert deltas["first_head_crc"]["macs"] == 1024 * 512
    assert deltas["full_head_crc"]["macs"] == 31 * 1024 * 512
    assert deltas["full_head_crc"]["last_event"] == len(events) - 1
    with pytest.raises(ValueError, match="incomplete"):
        milestone_deltas(events[:-1])
    with pytest.raises(ValueError, match="sequential"):
        milestone_deltas(events[:1] + events[2:])
