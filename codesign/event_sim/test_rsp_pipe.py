"""Unit and opt-in integration contracts; no emulator/console runs."""
from __future__ import annotations
import copy
import pytest
from .rsp_pipe import parse_listing, simulate, RULES, EVIDENCE
from .rsp_pipe_rank import rank
from .resource_dag_cli import evaluate_spec


def run(src, **kwargs):
    return simulate(parse_listing(src), **kwargs)


def test_pair_issue_and_units():
    # Scalar after vector pairs only when independent.
    r = run("vxor $v01,$v02,$v03\naddiu t1,t1,1")
    assert (r.cycles, r.single, r.dual, r.instruction_count) == (1, 0, 1, 2)
    assert run("addiu t1,t1,1\naddiu t2,t2,1").dual == 0
    assert run("vxor $v01,$v02,$v03\nvxor $v04,$v02,$v03").dual == 0


def test_vu_load_is_su_and_raw_stalls():
    seq = parse_listing("lqv $v01,0,0,t8\nvxor $v02,$v01,$v01")
    assert seq[0].unit == "SU" and seq[1].unit == "VU"
    r = simulate(seq)
    assert r.cycles == 5 and r.stalls == {"vu_raw": 3} and r.dual == 0


def test_vu_computation_latency():
    r = run("vxor $v01,$v02,$v03\nvand $v04,$v01,$v05")
    assert r.stalls == {"vu_raw": 3}
    assert r.cycles == 5


def test_su_load_delay_and_bypass():
    assert run("lw t0,0(t1)\naddiu t2,t0,1").stalls == {"su_load_raw": 2}
    assert run("addiu t0,t1,1\naddiu t2,t0,1").stalls == {}


def test_cop_moves_flags_and_source_registers():
    c = parse_listing("ctc2 zero,COP2_CTRL_VCO")[0]
    assert "VCO" in c.writes and c.load and c.store
    m = parse_listing("mtc2 t7,$v02.e0")[0]
    assert m.reads == frozenset({"S:t7"}) and m.writes == frozenset({"$V02"})
    assert "VCC" in parse_listing("cfc2 t0,COP2_CTRL_VCC")[0].reads


def test_two_operand_increment_reads_old_dest():
    op = parse_listing("addiu t4, 2")[0]
    assert "S:t4" in op.reads and "S:t4" in op.writes


def test_store_after_load_spacing():
    r = run("lw t0,0(t1)\naddiu t2,t2,1\nsw t3,0(t4)")
    assert r.stalls == {"load_store_2": 1}


def test_accumulator_dependency_and_flags():
    vmad = parse_listing("vmadh $v28,$v01,$v02")[0]
    assert "ACC" in vmad.reads and "ACC" in vmad.writes
    inc = parse_listing("vaddc $v01,$v02,$v03")[0]
    consume = parse_listing("vadd $v04,$v05,$v06")[0]
    assert "VCO" in inc.writes and "VCO" in consume.reads
    assert RULES["flags_dependency"][0] == "UNVERIFIED"


def test_branch_delay_slot_and_backedge():
    asm = "vxor $v01,$v02,$v03\nbnez t6,.L0\naddiu t6,t6,-1"
    r = run(asm, repeat=2)
    assert r.stalls.get("taken_branch") == 1
    assert all(not ("bnez" in pair.ops and "addiu" in pair.ops)
               for pair in r.issues)
    assert run(asm, repeat=1).stalls.get("taken_branch", 0) == 0
    with pytest.raises(ValueError, match="delay slot"):
        run("bnez t6,.L0\nbeqz t7,.L1")


def test_target_alignment_and_pairing():
    r1 = run("vxor $v01,$v02,$v03\naddiu t1,t1,1")
    r2 = run("vxor $v01,$v02,$v03\naddiu t1,t1,1",
             branch_target_aligned=False)
    assert r1.cycles == 1 and r2.cycles == 2


def test_preprocessor_and_internal_branches_fail_closed():
    with pytest.raises(ValueError, match="preprocessing"):
        parse_listing("#if OPTION\\nnop\\n#else\\naddiu t0,t0,1\\n#endif")
    with pytest.raises(ValueError, match="internal control flow"):
        run("bnez t6,.L0\\nnop\\naddiu t0,t0,1")
    with pytest.raises(ValueError, match="issue-trace safety limit"):
        run("nop", repeat=1_000_001)


def test_objdump_and_unknown_fail_closed():
    assert parse_listing("  10: 24840001  addiu a0,a0,1")[0].op == "addiu"
    with pytest.raises(ValueError, match="unsupported RSP"):
        parse_listing("vrcp $v01,$v02")
    with pytest.raises(ValueError, match="unsupported"):
        parse_listing("surprise t0,t1")
    with pytest.raises(ValueError, match="repeat"):
        run("nop", repeat=0)


def spec():
    return {
        "schema": "tick.resource-dag.v1", "name": "rsp opt-in",
        "evidence": "SIM-UNVALIDATED", "ticks_per_second": 46_875_000,
        "capacities": {"rsp": 1, "cpu": 1},
        "tasks": [
            {"name": "compute", "resources": ["rsp"],
             "rsp_pipe": {"listing": "vxor $v01,$v02,$v03\naddiu t1,t1,1"}},
            {"name": "cpu", "ticks": 2, "resources": ["cpu"]},
        ],
    }


def test_tick_pipe_optin_duration_and_trace_label():
    result, trace = evaluate_spec(spec())
    assert result["rsp_pipe_estimates"]["compute"]["cycles"] == 1
    assert result["rsp_pipe_estimates"]["compute"]["tick_duration"] == 1
    assert result["evidence"] == EVIDENCE
    assert result["makespan_ticks"] == 2
    assert all(e["cat"] == EVIDENCE for e in trace["traceEvents"] if e.get("ph") == "X")
    assert trace["metadata"]["provenance"] == EVIDENCE


def test_default_bytes_and_no_evidence_promotion():
    plain = spec()
    plain["tasks"][0] = {"name": "compute", "resources": ["rsp"], "ticks": 1}
    r1, t1 = evaluate_spec(plain)
    r2, t2 = evaluate_spec(copy.deepcopy(plain))
    assert r1 == r2 and t1 == t2
    assert r1["evidence"] == "SIM-UNVALIDATED"
    assert "rsp_pipe_estimates" not in r1
    with pytest.raises(ValueError, match="duration requires"):
        v = spec()
        v["tasks"][0]["resources"] = ["rsp", "cpu"]
        evaluate_spec(v)
    with pytest.raises(ValueError, match="cannot also declare ticks"):
        v = spec()
        v["tasks"][0]["ticks"] = 3
        evaluate_spec(v)
    with pytest.raises(ValueError, match="MEASURED-PHYS"):
        v = spec()
        v["evidence"] = "MEASURED-PHYS"
        evaluate_spec(v)


def test_rank_reproducible_and_equal_scope():
    ranked = rank()
    assert len(ranked) == 4
    assert ranked == rank()
    assert all(x["evidence"] == EVIDENCE and x["tile_definition"].endswith("body only")
               for x in ranked)
    assert ranked[0]["cycles_per_tile"] > 0
    assert ranked[0]["cycles_per_tile"] < ranked[1]["cycles_per_tile"]


def test_ares_elf_profiler_reader_without_private_fixtures(tmp_path):
    """Minimal self-contained ELF32BE loop with 3 Ares PC rows."""
    import struct
    from .rsp_pipe_ares_compare import text_words, backwards, profile
    b = bytearray(0x200)
    b[:6] = bytes.fromhex("7f454c460102")
    struct.pack_into(">I", b, 0x20, 0x100)
    struct.pack_into(">HHH", b, 0x2e, 40, 3, 2)
    words = (0x25080001, 0x15c0fffe, 0x00000000)
    struct.pack_into(">3I", b, 0x80, *words)
    names = b"\0.text\0.shstrtab\0"
    b[0x90:0x90 + len(names)] = names
    struct.pack_into(">10I", b, 0x100 + 40, 1, 1, 6, 0xa4001000,
                     0x80, 12, 0, 0, 4, 0)
    struct.pack_into(">10I", b, 0x100 + 80, 7, 3, 0, 0,
                     0x90, len(names), 0, 0, 1, 0)
    elf = tmp_path / "probe.elf"
    elf.write_bytes(b)
    pc, decoded = text_words(elf)
    assert pc == 0 and decoded == words
    assert backwards(pc, decoded) == [(4, 0, 0x15c0fffe)]
    tsv = tmp_path / "prof.pc.tsv"
    tsv.write_text("pc\tinstruction\tcount\tclocks\tstalls\tdual\n"
                   "000\t25080001\t10\t30\t0\t0\n"
                   "004\t15c0fffe\t10\t30\t0\t0\n"
                   "008\t00000000\t10\t30\t0\t0\n")
    r = profile(elf, tsv, 4)
    assert r["label"] == "EMULATOR-Ares-per-PC"
    assert r["cycles_per_inner"] == 3
    assert r["elf_instruction_words"] == r["matched_profile_rows"] == 3
    assert r["branch_executions"] == 10
    with pytest.raises(ValueError, match="no branch"):
        profile(elf, tsv, 0)
