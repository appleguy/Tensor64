"""Bounded linked control flow and the actual line evicted by a store."""
import struct
import pytest
from .linked_cpu import bind_words
from .cpu import CPUInstruction, simulate_cpu


def test_bound_delay_slot_and_zero_shift_sign_extension():
    # srl r2,r1,0, beq r2,r3,+2, nop. The fall-through instruction is invalid.
    code = struct.pack(">4I", 0x00011002, 0x10430002, 0, 0xffffffff)
    registers = {1: 0x80000000, 3: 0xffffffff80000000}
    trace = bind_words(code, 0, registers, None, exit_pc=16)
    assert [x.pc for x in trace] == [0, 4, 8]
    with pytest.raises(ValueError, match="limit"):
        bind_words(code, 0, registers, None, exit_pc=16, limit=2)
    with pytest.raises(ValueError, match="operand"):
        bind_words(code, 0, {}, None, exit_pc=16)


def test_cache_conflict_records_dirty_victim():
    result = simulate_cpu((CPUInstruction(0, "store", address=0x80010004),
                           CPUInstruction(4, "load", address=0x80012004)), trace_memory=True)
    write, read = result.memory_service[-1]["transfers"]
    assert (write["direction"], write["physical"]) == ("write", 0x10000)
    assert (read["direction"], read["physical"]) == ("read", 0x12000)
    assert len(result.cache_lines) == 4

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
