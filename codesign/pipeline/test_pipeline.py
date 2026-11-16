"""HOST deterministic discriminating tests; not physical timing validation."""
from dataclasses import replace
from pathlib import Path
import pytest

from .cpu import CPUInstruction as C, simulate_cpu
from .parameters import CPUParameters, RSPParameters, Prior
from .probe_trace import probe_trace
from .rsp import RSPInstruction, decode, hazard_check, simulate_rsp


def exact(value):
    return Prior(value, value, value, "HOST synthetic test")


def test_cpu_pipeline_fill_drain_and_forwarding():
    r = simulate_cpu([C(0, writes=("a",)), C(4, reads=("a",), writes=("b",)), C(8, reads=("b",))], warm_i=[0])
    assert r.cycles == 7 and r.retired == 3
    assert r.occupancy[2] == (2, 1, 0, None, None)
    assert not r.counters["load_use"]


def test_cpu_load_use_and_scheduled_independent_instruction():
    load = C(0, "load", writes=("a",), address=0)
    dependent = C(4, reads=("a",))
    r = simulate_cpu([load, dependent], warm_i=[0], warm_d=[0])
    assert r.cycles == 7 and r.counters["load_use"] == 1
    scheduled = simulate_cpu([load, C(4), replace(dependent, pc=8)], warm_i=[0], warm_d=[0])
    assert scheduled.cycles == 7 and not scheduled.counters["load_use"]


@pytest.mark.parametrize("kind,extra", [("mult", 4), ("dmult", 7), ("div", 36), ("ddiv", 68), ("eret", 2)])
def test_cpu_multicycle_is_global(kind, extra):
    r = simulate_cpu([C(0), C(4, kind), C(8)], warm_i=[0])
    assert r.cycles == 7+extra and r.counters["multicycle"] == extra
    assert any(a == b for a, b in zip(r.occupancy, r.occupancy[1:]))


def test_cpu_dirty_conflict_fill_and_uncached_bypass():
    p = replace(CPUParameters(), d_fill=exact(7), writeback=exact(11), uncached=exact(13))
    r = simulate_cpu([C(0, "store", address=0), C(4, "load", address=8192), C(8, "load", address=0xA0000000)], p, warm_i=[0])
    assert r.counters["d_fills"] == 2
    assert r.counters["dirty_evictions"] == 1
    assert [s["end"]-s["start"] for s in r.memory_service] == [7, 18, 13]


def test_cpu_i_d_refills_share_explicit_port():
    p = replace(CPUParameters(), i_fill=exact(9), d_fill=exact(15))
    r = simulate_cpu([C(0, "load", address=0), C(32), C(64)], p)
    assert r.counters["i_fills"] == 3 and r.counters["d_fills"] == 1
    assert all(a["end"] <= b["start"] for a, b in zip(r.memory_service, r.memory_service[1:]))
    assert any(s["start"] > s["request"] for s in r.memory_service)


def test_cpu_explicit_cache_maintenance():
    r = simulate_cpu([C(0, "store", address=0), C(4, "cache_wb", address=0), C(8, "cache_inv", address=0), C(12, "load", address=0)], warm_i=[0])
    assert r.counters["cache_writebacks"] == r.counters["cache_invalidations"] == 1
    assert r.counters["d_fills"] == 2 and r.counters["dirty_evictions"] == 0


def test_cpu_branch_delay_and_likely_annul_trace_contract():
    simulate_cpu([C(0, "branch", branch_taken=True, target=16), C(4), C(16)], warm_i=[0])
    simulate_cpu([C(0, "branch", likely=True), C(8)], warm_i=[0])
    with pytest.raises(ValueError, match="delay slot"):
        simulate_cpu([C(0, "branch", branch_taken=True, target=16), C(16)])
    with pytest.raises(ValueError, match="outcome/annul"):
        simulate_cpu([C(0, "branch", likely=True), C(4)])


def test_cpu_unsupported_fpu_and_memory_fail_closed():
    with pytest.raises(ValueError, match="COP1"):
        simulate_cpu([C(0, "fpu")])
    assert simulate_cpu([C(0, "fpu", ex_cycles=4)], warm_i=[0]).cycles == 8
    with pytest.raises(ValueError, match="aligned"):
        simulate_cpu([C(0, "load", address=1)])


def test_rsp_dual_issue_memory_on_scalar_and_raw_stalls():
    r = simulate_rsp(decode("addiu t0, t0, 1\nvand $v00, $v01, $v02"))
    assert r.cycles == 1 and r.dual_issues == 1
    r = simulate_rsp(decode("lqv $v00, 0, 0, t0\nvand $v01, $v00, $v02"))
    assert r.cycles == 5 and r.stalls["register_interlock"] == 3
    assert not r.hazards


def test_rsp_scalar_load_two_bubbles_and_zero_write():
    r = simulate_rsp(decode("lw t0, 0(t1)\naddu t2, t0, t3"))
    assert r.cycles == 4 and r.stalls["register_interlock"] == 2
    r = simulate_rsp(decode("lw zero, 0(t1)\naddu t2, zero, t3"))
    assert r.cycles == 2


def test_rsp_load_store_two_cycle_spacing():
    r = simulate_rsp(decode("lw t0, 0(t1)\nnop\nsw t2, 0(t3)"))
    assert r.cycles == 4 and r.stalls["load_store_2"] == 1


def test_rsp_delay_single_taken_bubble_and_target_alignment():
    seq = list(decode("vand $v00, $v01, $v02\nbnez t0, loop\nnop\naddiu t1, 1\nvand $v03, $v04, $v05"))
    seq[1] = replace(seq[1], taken=True)
    seq[3] = replace(seq[3], target_entry=True)  # pc12 is not 64-bit aligned
    r = simulate_rsp(seq)
    assert r.dual_issues == 1 and r.cycles == 5 and r.stalls["taken_branch"] == 1
    with pytest.raises(ValueError, match="delay slot"):
        simulate_rsp(decode("b loop"))


def test_rsp_flag_and_acc_paths_are_findings_not_invented_interlocks():
    seq = decode("vaddc $v00, $v01, $v02\nvadd $v03, $v04, $v05\nvsar $v06, COP2_ACC_MD")
    findings = hazard_check(seq)
    assert not findings["point"]
    assert {h.resource for h in findings["slow_prior"]} == {"VCO", "ACC"}
    p = replace(RSPParameters(), flags_ready=exact(4), acc_ready=exact(4))
    assert simulate_rsp(seq, p).cycles == 3


def test_rsp_dmem_imem_windows_and_optional_bank_hypothesis():
    seq = list(decode("lqv $v00, 0, 0, t0\nlqv $v01, 0, 0, t1"))
    seq = [replace(op, address=0, memory_bytes=16) for op in seq]
    r = simulate_rsp(seq, busy_windows=[(0, 2, "IMEM"), (2, 5, "DMEM")])
    assert r.issue_cycles == (5, 6)
    p = replace(RSPParameters(), dmem_bank_penalty=exact(2))
    assert simulate_rsp(seq, p).issue_cycles == (0, 3)
    with pytest.raises(ValueError, match="DMEM"):
        simulate_rsp([replace(seq[0], address=4096)])


def test_source_trace_changes_with_reuse_and_resolves_nested_branches():
    text = (Path(__file__).resolve().parents[2] / "benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos.S").read_text()
    control = probe_trace(text, positions=2, repeats=1, reuse=0)
    shared = probe_trace(text, positions=2, repeats=1, reuse=1)
    assert len(control) > len(shared)
    assert sum(op.instruction.op == "vmadh" for op in shared) == 16*2*15+4*2
    assert sum(op.instruction.op == "break" for op in shared) == 1
    assert all(0 <= op.address < 4096 for op in shared if op.address is not None)


def test_unknown_mnemonic_and_opaque_reciprocal_fail_closed():
    with pytest.raises(ValueError, match="unsupported"):
        decode("vrcp $v00, $v01")


def test_stopwatch_alignment_and_control_trace():
    from .probe_trace import expand_probe, stopwatch_trace
    program, labels = expand_probe(".text\n_start:\nnop\n.align 3\nloop:\nbreak\n.data")
    assert labels["loop"] == 2 and program[1].op == "nop"
    text = (Path(__file__).resolve().parents[2] / "benchmarks/n64/rsp_stopwatch_probe/rsp_stopwatch_empty.S").read_text()
    trace = stopwatch_trace(text, tiles=2)
    assert sum(op.instruction.op == "sqv" for op in trace) == 16
    assert sum(op.taken for op in trace) == 7  # 3 inner backedges per tile, 1 outer


def test_ares_profile_directional_war_and_group_wide_wait():
    seq = decode("vand $v00, $v01, $v02\nmtc2 t0, $v01.e0")
    assert simulate_rsp(seq).cycles == 2
    assert simulate_rsp(seq, pairing="ares_registers_v1").cycles == 1
    seq = decode("lqv $v00, 0, 0, t0\naddiu t1, 1\nvand $v01, $v00, $v02")
    assert simulate_rsp(seq).issue_cycles == (0, 1, 4)
    grouped = simulate_rsp(seq, pairing="ares_registers_v1")
    assert grouped.issue_cycles == (0, 4, 4)
    assert grouped.stalls["pair_register_or_port_interlock"] == 3


def test_cpu_mult_mflo_total_duration_includes_base_issue():
    # SCO-145 C03 / nemu64-test: MULT;MFLO effective work is 5+1,
    # plus this model's four pipeline fill/drain cycles.
    r = simulate_cpu([C(0, "mult", writes=("LO",)), C(4, reads=("LO",))], warm_i=[0])
    assert r.cycles == 10


def test_memory_sensitivity_charges_whole_pair_in_either_order():
    p = replace(RSPParameters(), dmem_unaligned_penalty=exact(2))
    seq = list(decode("vand $v00, $v01, $v02\nlqv $v03, 0, 1, t0"))
    seq[1] = replace(seq[1], address=1, memory_bytes=16)
    assert simulate_rsp(seq, p).issue_cycles == (2, 2)
    assert simulate_rsp(seq[::-1], p).issue_cycles == (2, 2)


def test_documented_compare_vcc_vmrg_forwarding_is_not_an_unknown_hazard():
    seq = decode("vlt $v00, $v01, $v02\nvmrg $v03, $v04, $v05")
    assert not hazard_check(seq)["slow_prior"]


def test_ares_v2_ctc2_war_and_cfc2_pairing():
    vmrg_ctc2 = decode("vmrg $v04, $v01, $v02\nctc2 t4, COP2_CTRL_VCC")
    assert simulate_rsp(vmrg_ctc2, pairing="ares_registers_v1").cycles == 1
    assert simulate_rsp(vmrg_ctc2, pairing="ares_registers_v2").cycles == 2
    assert simulate_rsp(vmrg_ctc2, pairing="conservative_v1").cycles == 2

    cfc2_vadd = decode("cfc2 t4, COP2_CTRL_VCO\nvadd $v04, $v01, $v02")
    assert simulate_rsp(cfc2_vadd, pairing="ares_registers_v1").cycles == 1
    assert simulate_rsp(cfc2_vadd, pairing="ares_registers_v2").cycles == 1
    assert simulate_rsp(cfc2_vadd, pairing="conservative_v1").cycles == 2


def test_ares_v2_physical_control_moves():
    import json
    import statistics as st
    import sys

    repo = Path(__file__).resolve().parents[2]
    probe_dir = repo / "benchmarks/n64/rsp_pairing_ident_probe"
    captures = [
        Path(f"/Volumes/NVM/Tensor64-Private/working/rsp_pairing_ident_probe/run_20261116_{r}/verify.json")
        for r in (1, 2)
    ]
    if not all(p.exists() for p in captures):
        pytest.skip("private SC64 physical captures not present")

    sys.path.insert(0, str(probe_dir))
    from freeze_predictions import timing_trace
    from gen_cases import build_manifest

    frozen = json.loads((probe_dir / "predictions.frozen.json").read_text())
    cases_manifest, _, _, traces = build_manifest()
    case_by_name = {c["name"]: c for c in cases_manifest["cases"]}
    ctrl_names = [
        p["name"] for p in frozen["projections"]
        if p["name"].startswith(("control_ctc2", "control_cfc2", "pair_ctc2", "pair_cfc2"))
    ]
    assert len(ctrl_names) == 16

    v2_deltas = {}
    for p in frozen["projections"]:
        nm = p["name"]
        if not nm.startswith(("control_ctc2", "control_cfc2", "pair_ctc2", "pair_cfc2")):
            v2_deltas[nm] = (
                p["profiles"]["ares_registers_v1"]["nominal_count_delta"]["numerator"]
                / p["profiles"]["ares_registers_v1"]["nominal_count_delta"]["denominator"]
                if "nominal_count_delta" in p["profiles"]["ares_registers_v1"]
                else None
            )
            continue
        c = case_by_name[nm]
        for prof in ("conservative_v1", "ares_registers_v1"):
            for role in ("case", "null"):
                tr = timing_trace(traces[c["roles"][role]["symbol"]])
                assert simulate_rsp(tr, pairing=prof).cycles == p["profiles"][prof][role]["cycles"]
        c_cyc = simulate_rsp(timing_trace(traces[c["roles"]["case"]["symbol"]]), pairing="ares_registers_v2").cycles
        n_cyc = simulate_rsp(timing_trace(traces[c["roles"]["null"]["symbol"]]), pairing="ares_registers_v2").cycles
        v2_deltas[nm] = 3 * (c_cyc - n_cyc) / 4

    assert v2_deltas["control_ctc2_1_0"] == 94.5
    assert v2_deltas["control_ctc2_1_1"] == 94.5
    assert v2_deltas["control_cfc2_0_0"] == -1.5

    expected_contradictions = {1: 16, 2: 13}
    for run_id, cap_path in enumerate(captures, start=1):
        ver = json.loads(cap_path.read_text())
        for nm in ctrl_names:
            proj = v2_deltas[nm]
            tol = max(16.0, 0.1 * abs(proj))
            case_med = st.median(int(r["ticks"]) for r in ver["raw_rows"] if r["name"] == nm and r["role"] == "case")
            # Upper null polling mode is 393 ticks (vs 371..372 lower mode, ~22-tick polling quantum).
            assert abs((case_med - 393.0) - proj) <= tol, (run_id, nm, case_med - 393.0, proj)

        contradicted = 0
        for p in frozen["projections"]:
            nm = p["name"]
            if nm not in ver["paired_count_deltas"] or v2_deltas[nm] is None:
                continue
            pd = v2_deltas[nm]
            res = [d - pd for d in ver["paired_count_deltas"][nm]]
            same = all(r > 0 for r in res) or all(r < 0 for r in res)
            if same and abs(st.median(res)) > max(16.0, 0.1 * abs(pd)):
                contradicted += 1
        assert contradicted == expected_contradictions[run_id]
