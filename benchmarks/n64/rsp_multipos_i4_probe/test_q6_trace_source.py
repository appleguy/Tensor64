#!/usr/bin/env python3
"""Guard the trace-only RSPQ command ABI and saved-DMEM snapshot boundary."""
from pathlib import Path
import re


SOURCE = Path(__file__).with_name("rsp_multipos_q6.S").read_text(encoding="utf-8")


def test_trace_command_uses_32_byte_offsets_without_changing_normal_abi() -> None:
    assert re.search(
        r"#ifdef T64MP_Q6_TRACE\s+#define MP_CMD_SIZE 32\s+RSPQ_DefineCommand Multipos_Group_Trace, MP_CMD_SIZE\s+#else\s+#define MP_CMD_SIZE 28\s+RSPQ_DefineCommand Multipos_Group, MP_CMD_SIZE\s+#endif",
        SOURCE,
    )
    assert "CMD_ADDR(28,MP_CMD_SIZE)" in SOURCE
    assert len(re.findall(r"CMD_ADDR\((?:16|20|24),MP_CMD_SIZE\)", SOURCE)) == 3
    assert not re.search(r"CMD_ADDR\((?:16|20|24),28\)", SOURCE)


def test_trace_command_dumps_full_saved_state_synchronously() -> None:
    trace = SOURCE.split(".Lcommand_return:", 1)[1].split(".Ltrace_return:", 1)[0]
    assert "#ifdef T64MP_Q6_TRACE" in trace
    assert "li s4, MP_STATE" in trace
    assert "li t0, 0xDA0-1" in trace
    assert "jal DMAOut" in trace


if __name__ == "__main__":
    test_trace_command_uses_32_byte_offsets_without_changing_normal_abi()
    test_trace_command_dumps_full_saved_state_synchronously()
    print("PASS Q6 trace command ABI and saved-DMEM snapshot guard")
