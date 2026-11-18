import pytest

from scripts.audit_falcon_w8_prompt_cache import project


def test_secondary_lru_preserves_scalar_reads_and_evicts_oldest():
    a, b, c = 4096, 4608, 5120
    trace = [(a, 512), (b, 512), (a, 512), (36, 4),
             (c, 512), (a, 512), (b, 512)]
    assert project(trace, 0x10000000, a, c + 512, 2) == {
        "pi_packets": 5, "pi_bytes": 2052, "page_fetches": 4, "byte_id_reads": 1,
    }
    assert project(trace, 0x10000000, a, c + 512, 0)["page_fetches"] == 6


def test_packet_splitting_and_unknown_request_rejection():
    assert project([(0x1000, 512)], 0x1000eff0, 0x1000, 0x1200, 2)["pi_packets"] == 2
    for trace in ([(0x1001, 512)], [(0x1000, 4)], [(7000, 4)]):
        with pytest.raises(ValueError):
            project(trace, 0x10000000, 0x1000, 0x1200, 2)
