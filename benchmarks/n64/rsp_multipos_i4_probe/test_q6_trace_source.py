#!/usr/bin/env python3
"""Guard the trace-only RSPQ command ABI and saved-DMEM snapshot boundary."""
from pathlib import Path
import re


SOURCE = Path(__file__).with_name("rsp_multipos_q6.S").read_text(encoding="utf-8")
HOST = Path(__file__).with_name("main_q6_trace.c").read_text(encoding="utf-8")
INPUTS = Path(__file__).with_name("q6_dmem_input_manifest.json").read_bytes()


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


def test_trace_guest_exports_raw_snapshots_bound_to_declared_inputs() -> None:
    import hashlib
    digest = hashlib.sha256(INPUTS).hexdigest()
    assert digest in HOST
    assert "input_manifest_sha256=%s" in HOST
    assert "T64MPQTRACE,DMEM,fixture=0,m=%u,schedule=%c,repeat=%u,g=%u," in HOST
    assert "offset=%u,hex=%s" in HOST
    assert "emit_dmem_snapshot(trace_states[group], m, schedule, repeat, group)" in HOST


if __name__ == "__main__":
    test_trace_command_uses_32_byte_offsets_without_changing_normal_abi()
    test_trace_command_dumps_full_saved_state_synchronously()
    test_trace_guest_exports_raw_snapshots_bound_to_declared_inputs()
    print("PASS Q6 trace command ABI, saved-DMEM snapshot and input-manifest binding guards")
