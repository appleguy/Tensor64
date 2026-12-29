"""Synthetic big-endian instruction streams, independent of any ROM build."""
import struct

import pytest

from .rsp import bind_stream, decode, simulate_rsp


def image(*words):
    return struct.pack(">" + "I"*len(words), *words)


def test_loop_including_delay_and_dependency_tracking():
    # LPV, VMUDH broadcast, BGTZ -3, VADD (the Q4S delay word).
    data = image(0xc9243000, 0x4b000307 | (4 << 11), 0x1d60fffd, 0x4a1abdd0)
    trace = bind_stream(data, [0x180,0x184,0x188,0x18c]*2, base_pc=0x180,
                        next_pc=0x190, addresses={0:8, 4:16})
    ref = decode("lpv $v04,0,0,t1\nvmudh $v12,$v04,$v00.e0\nbgtz t3,target\nvadd $v23,$v23,$v26")
    assert trace[0].memory_bytes == 8 and trace[4].address == 16
    assert trace[2].taken and trace[4].target_entry and not trace[6].taken
    for entry, expected in zip(trace[:4], ref, strict=True):
        a, b = entry.instruction, expected.instruction
        assert (a.op, a.reads, a.writes) == (b.op, b.reads, b.writes)
    assert simulate_rsp(trace).stalls["taken_branch"] == 1
    assert simulate_rsp(trace, busy_windows=[(0,3,"DMEM")]).stalls["dmem_dma_port"] == 3


def test_jal_return_and_flags():
    data = image(0x0c000004, 0, 0x484a0800, 13, 0x03e00008, 0)
    trace = bind_stream(data, [0,4,16,20,8,12])
    assert trace[0].instruction.writes == {"S:ra"}
    assert trace[2].instruction.reads == {"S:ra"}
    assert trace[4].instruction.reads == {"VCC"} and trace[4].target_entry
    assert simulate_rsp(trace).stalls["taken_branch"] == 2


def test_ambiguous_direction():
    data = image(0x15000001, 0, 13)
    with pytest.raises(ValueError, match="ambiguous"):
        bind_stream(data, [0,4,8])
    assert bind_stream(data, [0,4,8], taken={0:True})[0].taken


@pytest.mark.parametrize("data,pcs,kwargs", [
    (image(0x10000003,0,0), [0,4,8], {}), (image(0,0,0), [0,8], {}),
    (image(0x10000003,0), [0,4], {}), (image(0x10000003), [0], {}),
    (image(0x0c000004,0,0), [0,4,8], {}), (image(13,0), [0,4], {}),
    (image(0x4a000030), [0], {}), (image(0), [0], {"addresses":{0:0}}),
    (image(0), [0], {"taken":{2:True}}), (image(0), [0], {"base_pc":2}),
])
def test_reject_incomplete_or_unsupported_paths(data, pcs, kwargs):
    with pytest.raises(ValueError):
        bind_stream(data, pcs, **kwargs)
