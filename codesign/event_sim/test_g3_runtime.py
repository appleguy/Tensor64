import hashlib
import pytest
from codesign.event_sim.g3_runtime import (GROUPS, GROUP_BYTES, LAYER_BYTES,
    RING_BYTES, load_receipt)


def test_geometry():
    assert sum(GROUP_BYTES.values()) * GROUPS == 13_786_880
    assert LAYER_BYTES == 1_378_688
    assert RING_BYTES == 4_136_064


def test_receipt(tmp_path):
    data = (b'T64BENCH,G3_BUSY_CHAIN,bins_ticks=1:2:3:4,ticks_per_sec=1000\n'
            b'T64BENCH,G3_PROFILE_IO,tokens=2,pi_bytes=200,pi_wait_ticks=0,pi_window_ticks=10,ticks_per_sec=1000\n'
            b'T64BENCH,G3_T75_SUMMARY,count=2,total_ticks=4,ticks_per_sec=1000\n')
    path = tmp_path / 'telemetry.txt'
    path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    r = load_receipt(path, sha)
    assert r.bins_ms_per_token == (0.5, 1, 1.5, 2)
    assert r.elapsed_ms_per_token == 5
    assert r.pi_floor_ms(1000) == 100
    with pytest.raises(ValueError, match='SHA-256'):
        load_receipt(path, 'wrong')
    with pytest.raises(ValueError, match='positive'):
        r.pi_floor_ms(0)
    path.write_bytes(data + data)
    with pytest.raises(ValueError, match='exactly one'):
        load_receipt(path, hashlib.sha256(data + data).hexdigest())
