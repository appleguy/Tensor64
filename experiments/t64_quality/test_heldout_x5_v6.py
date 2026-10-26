"""Offline host tests for the held-out X5 v6 ROMs: C schedule/Engram tests, trace invariants, capture contract, Engram oracle."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.t64_quality import verify_heldout_x5_v6 as v

OWN = ROOT / "benchmarks/n64/heldout_x5_v6"
STEP = 127
TPS = 46_875_000


def cc(tmp: Path, name: str, sources: list[Path], extra: list[str] | None = None) -> Path:
    out = tmp / name
    subprocess.run(["cc", "-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off", "-I" + str(OWN),
                    "-I" + str(ROOT / "benchmarks/n64"), "-I" + str(ROOT / "benchmarks/n64/kernels"), *map(str, sources),
                    *(extra or []), "-lm", "-o", str(out)], check=True)
    return out


GR = [(3, 2), (4, 2), (3, 3), (5, 2)]     # (groups G, loops per group R) of the four v6 builds


@pytest.mark.parametrize("g,r", GR)
def test_chain_with_sd_hold_random_interleavings(tmp_path: Path, g: int, r: int) -> None:
    """Ring/chain random ISR interleavings incl. sd8_hold, load 2Gt+2 hold test, every load issued exactly once and no
    slot overwritten before its occupant's last pass, for each (G, R)."""
    exe = cc(tmp_path, f"sched_{g}_{r}", [OWN / "test_x5v6_sched.c"], [f"-DX5V6_G={g}", f"-DX5V6_R={r}"])
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert f"x5v6 schedule tests: PASS (G={g} R={r})" in out.stdout


def test_stage_sd_gate_fails_closed(tmp_path: Path) -> None:
    exe = cc(tmp_path, "stage_gate", [OWN / "test_x5v6_sd_stage_gate.c"])
    assert "x5v6 stage gate: PASS" in subprocess.run(
        [str(exe)], check=True, capture_output=True, text=True).stdout


def test_stage_sd_optin_is_default_off_and_isolated() -> None:
    import scripts.build_heldout_x5_v6 as b
    off = b.staged_main_bytes(vi_off=False, stage_check=False)
    on = b.staged_main_bytes(vi_off=False, stage_check=True)
    assert b"sd_stage_failed" not in off
    assert b"x5v6_stage_can_service" not in off
    assert b"x5v6_stage_can_service" in on
    assert b"stage_sd_failed_decode" in on
    assert b"stage_sd_failed_prepare" in on
    assert b"stage_sd_failed_token_end" in on
    assert b"stage_sd_failed_prefill" in on
    assert b"static void stage_hook(unsigned stage, unsigned begin) { x5t(" in off


def test_engram_hash_matches_repository_driver(tmp_path: Path) -> None:
    exe = cc(tmp_path, "engram", [OWN / "test_x5v6_engram.c", ROOT / "benchmarks/n64/sc64_sd_engram.c"])
    assert "x5v6 engram tests: PASS" in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout


def test_python_hash_and_oracle_match_c_kernels(tmp_path: Path) -> None:
    from scripts.build_heldout_x5_v6 import engram_proj_blob
    proj = engram_proj_blob(20261019)
    rng = np.random.default_rng(5)
    sectors = []
    for _ in range(8):
        sec = bytearray(rng.integers(0, 256, 512, dtype=np.uint8).tobytes())
        sectors.append(bytes(sec))
    entries = [0, 1, 2, 3, 0, 1, 2, 3]
    for j, ent in enumerate(entries):
        b = bytearray(sectors[j]); b[ent * 128 + 32] = 0x2c + (j & 3); b[ent * 128 + 33] = (j * 37) & 255; sectors[j] = bytes(b)
    (tmp_path / "proj.bin").write_bytes(proj); (tmp_path / "sectors.bin").write_bytes(b"".join(sectors))
    exe = cc(tmp_path, "oracle", [OWN / "host_engram_oracle.c", ROOT / "benchmarks/n64/kernels/gemv_i4.c",
                                  ROOT / "benchmarks/n64/kernels/norm_quant.c", ROOT / "benchmarks/n64/kernels/utils.c"])
    crc_c = subprocess.run([str(exe), str(tmp_path / "proj.bin"), str(tmp_path / "sectors.bin"), ",".join(map(str, entries))],
                           check=True, capture_output=True, text=True).stdout.strip()
    assert f"{v.engram_oracle(sectors, entries, proj)['crc32']:08x}" == crc_c
    assert v.calc_lba(0x1234, 0x0abc) == v.calc_lba(0x1234, 0x0abc) and 8192 <= v.calc_lba(7, 9)[0] <= 524288


def test_python_lookup_matches_c_header(tmp_path: Path) -> None:
    src = tmp_path / "lk.c"
    src.write_text('#include <stdio.h>\n#include "x5v6_engram.h"\nint main(void){uint8_t ids[10]={0,5,1,2,3,4,0x1f,0xff,0,9};'
                   'for(unsigned i=0;i<5;i++)for(unsigned j=0;j<8;j++){uint32_t e;uint32_t l=x5e_lookup(ids,i,j,&e);printf("%u %u\\n",l,e);}return 0;}\n')
    out = subprocess.run([str(cc(tmp_path, "lk", [src]))], check=True, capture_output=True, text=True).stdout.split("\n")
    ids = [5, 258, 772, 8191, 9]
    want = [f"{a} {b}" for i in range(5) for a, b in [v.lookup(ids, i, j) for j in range(8)]]
    assert out[:-1] == want


# ---------------------------------------------------------------- synthetic capture
def pack(t, typ, src, arg): return struct.pack(">IBBH", t, typ, src, arg)


def synth_token_events(sd: bool, step: int, token_idx: int, start_clock: int, groups: int = 3,
                       loops: int = 2) -> tuple[list[bytes], list[bytes], int]:
    E = v.ENAME
    m: list[bytes] = []; isr: list[bytes] = []
    clock = start_clock
    m.append(pack(clock, E["TOKEN_BEG"], 0, token_idx))
    clock += 1
    if sd:
        m.append(pack(clock, E["SD_JOB_BEG"], 0, 3))
        for j in range(8):
            m.append(pack(clock + 1 + 2 * j, E["SD_READ_BEG"], 0, j))
            m.append(pack(clock + 2 + 2 * j, E["SD_READ_END"], 0, j))
        clock += 18
        m.append(pack(clock, E["SD_JOB_END"], 0, 3))
        clock += 2

    base = step * 2 * groups
    pass_idx = 0
    for g in range(groups):
        for loop in range(loops):
            for layer in range(2):
                load = base + g * 2 + layer
                if loop == 0:
                    m.append(pack(clock, E["FENCE_BEG"], 0, load & 0xffff))
                    m.append(pack(clock + 10, E["PI_ISSUE"], 0, load))
                    isr.append(pack(clock + 20, E["PI_COMPLETE"], 1, load))
                    m.append(pack(clock + 30, E["FENCE_END"], 0, load & 0xffff))
                    m.append(pack(clock + 31, E["SLOT"], 0, (2 << 12) | ((load % 3) << 10) | (load & 1023)))
                    m.append(pack(clock + 32, E["SLOT"], 0, (3 << 12) | ((load % 3) << 10) | (load & 1023)))   # ROM masks k to 10 bits
                    clock += 40
                m.append(pack(clock, E["PASS_BEG"], 0, pass_idx))
                m.append(pack(clock + 1, E["RSP_SUBMIT"], 0, 0))
                m.append(pack(clock + 2, E["RSP_WAIT_BEG"], 0, 0)); m.append(pack(clock + 8, E["RSP_WAIT_END"], 0, 0))
                clock += 50
                m.append(pack(clock, E["PASS_END"], 0, pass_idx))
                if pass_idx == 0 and sd:
                    m.append(pack(clock + 1, E["ENGRAM_BEG"], 0, 0)); m.append(pack(clock + 20, E["ENGRAM_END"], 0, 0))
                    clock += 25
                pass_idx += 1
                clock += 3
    m.append(pack(clock + 5, E["TOKEN_END"], 0, token_idx))
    return m, isr, clock + 6


def events_of(m, isr, t0=0):
    return v.merge(v.decode_events(b"".join(m), t0), v.decode_events(b"".join(isr), t0))


def test_good_trace_passes_invariants_single_token() -> None:
    m, isr, _ = synth_token_events(sd=True, step=STEP, token_idx=0, start_clock=0)
    ev = events_of(m, isr)
    t_end = ev[-1]["t"]
    a = v.analyze_trace(ev, t_end, STEP, True, TPS, steady=False)
    assert a["errors"] == [], a["errors"]
    assert a["max_pi_in_flight"] <= 1 and a["engines"]["PI"]["busy_ms"] > 0 and a["engines"]["SD"]["busy_ms"] > 0
    chrome = v.to_chrome(ev, "p5", TPS, STEP, steady=False)
    assert {e["tid"] for e in chrome["traceEvents"] if e["ph"] == "X"} <= set(v.TID.values())
    assert any(e["ph"] == "X" and e["name"].startswith("SD read") for e in chrome["traceEvents"])
    assert v.to_csv(ev).startswith("t_ticks,engine_src,type,arg,detail")


def test_good_trace_passes_invariants_steady_state() -> None:
    m_all: list[bytes] = []
    isr_all: list[bytes] = []
    clock = 0
    for j in range(4):
        m, isr, clock = synth_token_events(sd=True, step=124 + j, token_idx=j, start_clock=clock)
        m_all.extend(m)
        isr_all.extend(isr)
    ev = events_of(m_all, isr_all)
    t_end = ev[-1]["t"]
    a = v.analyze_trace(ev, t_end, STEP, True, TPS, steady=True)
    assert a["errors"] == [], a["errors"]
    assert a["max_pi_in_flight"] <= 1
    chrome = v.to_chrome(ev, "p5_steady", TPS, STEP, steady=True)
    assert any(e.get("name", "").startswith("Token 0") for e in chrome["traceEvents"])
    assert any(e.get("name", "").startswith("Token 3") for e in chrome["traceEvents"])


@pytest.mark.parametrize("g,r", GR)
def test_good_trace_passes_invariants_every_group_loop_shape(g: int, r: int) -> None:
    """The 4-token steady trace of a G x R schedule passes, and pass_load follows load = step*2G + group*2 + layer."""
    passes = 2 * g * r
    assert [v.pass_load(p, 5, g, r) for p in range(passes)][:2 * r + 2] == [
        (5 * 2 * g + (p // (2 * r)) * 2 + p % 2, (p % (2 * r)) // 2 == r - 1) for p in range(2 * r + 2)]
    assert sum(last for _, last in (v.pass_load(p, 0, g, r) for p in range(passes))) == 2 * g      # one last pass per load
    m_all: list[bytes] = []; isr_all: list[bytes] = []; clock = 0
    for j in range(4):
        m, isr, clock = synth_token_events(sd=True, step=124 + j, token_idx=j, start_clock=clock, groups=g, loops=r)
        m_all.extend(m); isr_all.extend(isr)
    ev = events_of(m_all, isr_all)
    a = v.analyze_trace(ev, ev[-1]["t"], STEP, True, TPS, steady=True, groups=g, loops=r)
    assert a["errors"] == [], a["errors"]
    assert a["counts"]["PASS_BEG"] == 4 * passes and a["counts"]["PI_ISSUE"] == 4 * 2 * g
    chrome = v.to_chrome(ev, "p5_steady", TPS, STEP, steady=True, groups=g, loops=r)
    names = [e["name"] for e in chrome["traceEvents"] if e.get("name", "").startswith("layer-pass")]
    assert len(names) == 4 * passes
    # the wrong (default 3x2) shape must not silently pass a different shape's trace
    if (g, r) != (3, 2):
        assert v.analyze_trace(ev, ev[-1]["t"], STEP, True, TPS, steady=True)["errors"]


def test_invariants_catch_each_violation() -> None:
    m, isr, _ = synth_token_events(sd=True, step=STEP, token_idx=0, start_clock=0)
    base = events_of(m, isr)
    def run(extra=None, drop=None, edit=None, sd=True):
        ev = [dict(e) for e in base]
        if drop: ev = [e for e in ev if not drop(e)]
        if edit: edit(ev)
        if extra: ev = sorted(ev + extra, key=lambda e: (e["t"], e["seq"]))
        return v.analyze_trace(ev, base[-1]["t"], STEP, sd, TPS, steady=False)["errors"]
    mk = lambda t, typ, arg, src=0: {"t": t, "type": typ, "src": src, "arg": arg, "seq": 5_000_000 + t}
    # two DMAs in flight
    assert any("two PI DMAs" in e for e in run(extra=[mk(500, "PI_ISSUE", 770), mk(501, "PI_ISSUE", 771)]))
    # SD read starts while a DMA is in flight
    assert any("overlaps a PI DMA" in e for e in run(extra=[mk(2, "PI_ISSUE", 770)]))
    # load issued into a slot before its owner's last pass ended (late issue)
    bad = [mk(25, "PI_ISSUE", 765), mk(26, "PI_COMPLETE", 765, 1)]
    assert any("before load 762 finished its last pass" in e for e in run(extra=bad, drop=lambda e: e["type"] in ("PI_ISSUE", "PI_COMPLETE") and e["arg"] == 765))
    # owner PASS_END missing at an issue
    assert any("before load 762 finished its last pass" in e for e in run(drop=lambda e: e["type"] == "PASS_END" and e["arg"] == 2))
    # pass begins before its slot is READY
    assert any("began before load" in e for e in run(drop=lambda e: e["type"] == "SLOT" and (e["arg"] >> 12) == 3 and (e["arg"] & 1023) == (763 & 1023)))
    # Engram stand-in missing / too late
    assert any("expected 1 Engram" in e for e in run(drop=lambda e: e["type"] == "ENGRAM_END"))
    assert any("expected 1 SD job" in e for e in run(drop=lambda e: e["type"] == "SD_JOB_END" or e["type"] == "SD_JOB_BEG"))


def test_trace_usb_roundtrip_and_crc() -> None:
    m, isr, _ = synth_token_events(sd=False, step=STEP, token_idx=0, start_clock=0)
    raw = b"".join(m)
    lines = [f"X5TR,case=p5,buf=m,i={i},n={min(16, len(m) - i)},hex={b''.join(m[i:i + 16]).hex()}" for i in range(0, len(m), 16)]
    parsed = v.parse_trace_usb("\n".join(lines) + "\n")
    assert parsed["p5"]["m"] == raw and zlib.crc32(parsed["p5"]["m"]) == zlib.crc32(raw)


def manifest_f(cases=("p5", "p5_sd8_deferred", "p5_sd8_hold", "p5_steady", "p5_sd8_deferred_steady", "p5_sd8_hold_steady")) -> dict:
    cases_l = list(cases)
    exp = {}
    for c in cases_l:
        if c.endswith("steady"):
            exp[c] = [{"token_id": 8, "logits_crc32": "cafebabe"} for _ in range(4)]
        else:
            exp[c] = [{"token_id": 8, "logits_crc32": "cafebabe"}]
    return {
        "schema": "tensor64-x5v6-build-v1", "ffn": 1024, "case_ids": cases_l,
        "sd_cases": [c for c in cases_l if "sd8" in c], "steady_cases": [c for c in cases_l if "steady" in c],
        "stub_cases": [], "notrace_case": None, "rdram_limit_bytes": 7_597_480,
        "expected": exp, "plan": {c: {"transfers": 768, "pi_bytes": 1200, "max_dma_in_flight": 1} for c in cases_l}
    }


def good_log(manifest: dict) -> str:
    out = ["STATUS,heldout_x5_v6,passed", "T64BENCH,X5V6_DONE,1"]
    ticks = 22_000_000
    for c in manifest["case_ids"]:
        if c in manifest["steady_cases"]:
            for j in range(4):
                out.append(f"T64BENCH,E2E_TOK,case={c},rep=0,i={j},id=8,crc=cafebabe,start={j*ticks},end={(j+1)*ticks},ticks={ticks},compute_ticks={ticks - 100},ctx={125+j}")
            out.append(f"T64BENCH,STEADY,case={c},rep=0,tok0_ms=470.000,tok1_ms=471.000,tok2_ms=471.000,tok3_ms=470.000,steady_ms=471.000,period0_ms=470.050,period1_ms=471.050,period2_ms=471.050,gap_max_ms=0.050")
        else:
            out.append(f"T64BENCH,E2E_TOK,case={c},rep=0,i=0,id=8,crc=cafebabe,start=0,end={ticks},ticks={ticks},compute_ticks={ticks - 100},ctx=128")
        out.append(f"T64BENCH,X5_CASE_IO,case={c},rep=0,transfers=768,pi_bytes=1200,ticks_per_sec={TPS},pi_wait_ticks=100,pi_window_ticks=200,map_ticks=1,kernel_cache_ticks=10,pre_dma_cache_ticks=0,post_fence_cache_ticks=20,isr_issued=2,poll_issued=766,isr_completed=2,poll_completed=766,isr_stale=0,max_dma_in_flight=1,rdram_highwater_bytes=7000000,window_prints=0")
        out.append(f"T64BENCH,X5_TRACE,case={c},rep=0,main_events=0,isr_events=0,dropped=0,crc_main=00000000,crc_isr=00000000,t0=0,t1={ticks},event_bytes=8,ticks_per_sec={TPS}")
        if c in manifest["sd_cases"]:
            out.append(f"T64BENCH,X5_SD,case={c},rep=0,policy=x,token_index=127,reads=8,sector_bytes=512,lba=1:2:3:4:5:6:7:8,entry=0:0:0:0:0:0:0:0,read_ticks=41000:41000:41000:41000:41000:41000:41000:41000,job_ticks=330000,jobs=1,sd_pi_wait_ticks=100,deadline_hits=0,forced_jobs=0,job_start_after_token_start_ticks=1,engram_ticks=5,sector_crc=0:0:0:0:0:0:0:0,scratch_crc=11111111,cpu_ref_crc=11111111,cpu_ref_match=1,reread_match=1,window_prints=0,ticks_per_sec={TPS}")
            if c in manifest["steady_cases"]:
                for j in range(4):
                    out.append(f"T64BENCH,X5_SD_TOK,case={c},rep=0,j={j},job_ticks=330000,sd_pi_wait_ticks=0,deadline_hits=0,forced_jobs=0,job_reason=3,job_start_after_token_start_ticks=1")
    return "\n".join(out) + "\n"


def test_capture_contract_without_usb_trace_detail() -> None:
    manifest = manifest_f()
    ok, errors, extras = v.validate_capture(manifest, good_log(manifest), usb=None)
    assert any("USB trace log not supplied" in e for e in errors) and not ok
    # steady gap_max_ms present
    assert extras["cases"]["p5_steady"]["steady"]["gap_max_ms"] == 0.050
    # failing fixture: missing steady gap_max_ms
    nogap = good_log(manifest).replace(",gap_max_ms=0.050", "")
    assert any("missing gap_max_ms" in e for e in v.validate_capture(manifest, nogap, usb=None)[1])
    # failing fixture: wrong logits CRC
    bad = good_log(manifest).replace("crc=cafebabe", "crc=00000000", 1)
    assert any("wrong logits CRC" in e for e in v.validate_capture(manifest, bad, usb=None)[1])
    # failing fixture: capture contains error
    err = good_log(manifest) + "ERROR,X5_STEP,step=sd_read,j=0\n"
    assert any("capture contains error" in e for e in v.validate_capture(manifest, err, usb=None)[1])
    # failing fixture: truncated telemetry
    trunc = good_log(manifest) + "T64HW,TRUNCATED\n"
    assert any("telemetry is truncated" in e for e in v.validate_capture(manifest, trunc, usb=None)[1])
    # failing fixture: missing DONE
    nodone = good_log(manifest).replace("T64BENCH,X5V6_DONE,1\n", "")
    assert any("missing status/done marker" in e for e in v.validate_capture(manifest, nodone, usb=None)[1])
    # failing fixture: scratch CRC mismatch
    bad_scratch = good_log(manifest).replace("scratch_crc=11111111", "scratch_crc=22222222")
    assert any("scratch CRC != CPU reference CRC" in e for e in v.validate_capture(manifest, bad_scratch, usb=None)[1])
    # failing fixture: ticks_per_sec missing
    notps = good_log(manifest).replace(f"ticks_per_sec={TPS}", "other_field=1")
    assert any("missing ticks_per_sec" in e for e in v.validate_capture(manifest, notps, usb=None)[1])
    # failing fixture: output occurred in a timed window
    printed = good_log(manifest).replace("window_prints=0", "window_prints=1", 1)
    assert any("timed window" in e for e in v.validate_capture(manifest, printed, usb=None)[1])
    # failing fixture: RDRAM high-water limit exceeded
    over = good_log(manifest).replace("rdram_highwater_bytes=7000000", "rdram_highwater_bytes=7700000", 1)
    assert any("RDRAM high-water" in e for e in v.validate_capture(manifest, over, usb=None)[1])
    # failing fixture: E2E_TOK from a case the manifest does not list
    extra = good_log(manifest) + "T64BENCH,E2E_TOK,case=ring_cr,rep=0,i=0,id=8,crc=cafebabe,start=0,end=1,ticks=1,compute_ticks=1,ctx=128\n"
    assert any("unexpected cases: ring_cr" in e for e in v.validate_capture(manifest, extra, usb=None)[1])
    # failing fixture: a single-token case with two token records
    dup = good_log(manifest) + "T64BENCH,E2E_TOK,case=p5,rep=0,i=1,id=8,crc=cafebabe,start=0,end=1,ticks=1,compute_ticks=1,ctx=128\n"
    assert any("p5: expected 1 E2E_TOK record, saw 2" in e for e in v.validate_capture(manifest, dup, usb=None)[1])
    # failing fixture: steady case whose manifest lists only one expected token
    short = json.loads(json.dumps(manifest)); short["expected"]["p5_steady"] = short["expected"]["p5_steady"][:1]
    assert any("steady needs 4" in e for e in v.validate_capture(short, good_log(short), usb=None)[1])


def test_v6_two_case_manifest_capture_contract() -> None:
    """The real v6 case set (p5_steady, p5_sd8_hold_steady) at G x R with the 8,357,228 B limit and strict-tier report."""
    manifest = manifest_f(("p5_steady", "p5_sd8_hold_steady"))
    manifest.update(ffn=1344, groups=5, loops_per_group=2, rdram_limit_bytes=8_357_228, rdram_strict_bytes=7_597_480)
    manifest["plan"] = {c: {"transfers": 1280, "pi_bytes": 1200, "max_dma_in_flight": 1} for c in manifest["case_ids"]}
    log = good_log(manifest).replace("transfers=768", "transfers=1280").replace("rdram_highwater_bytes=7000000", "rdram_highwater_bytes=7900000")
    ok, errors, extras = v.validate_capture(manifest, log, usb=None)
    assert [e for e in errors if "sector dump CRC" not in e] == [
        "p5_steady: USB trace log not supplied", "p5_sd8_hold_steady: USB trace log not supplied"], errors   # synthetic SD fixture
    assert extras["cases"]["p5_steady"]["rdram_over_strict_bytes"] == 7_900_000 - 7_597_480
    over = log.replace("rdram_highwater_bytes=7900000", "rdram_highwater_bytes=8400000", 1)
    assert any("RDRAM high-water" in e for e in v.validate_capture(manifest, over, usb=None)[1])


def test_sd_wait_counter_vs_trace_tolerance() -> None:
    assert v.sd_wait_agrees(0, 0, 0)
    assert v.sd_wait_agrees(100_000, 100_012, 1)                  # stamps just outside the counter reads
    assert v.sd_wait_agrees(100_000, 100_000 + 2 * v.SD_WAIT_SLACK_TICKS, 2)
    assert not v.sd_wait_agrees(100_000, 99_999, 1)               # trace shorter than the counter: never
    assert not v.sd_wait_agrees(100_000, 100_000 + v.SD_WAIT_SLACK_TICKS + 1, 1)
    assert not v.sd_wait_agrees(5, 0, 0)                          # counter without any traced wait


def test_builder_patches_and_geometry() -> None:
    import scripts.build_heldout_x5_v6 as b
    h = "x\nextern const char *const e_stage_names[S_NSTAGE];\ny"
    tick = ("#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; __VA_ARGS__; "
            "if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)")
    h2, c2 = b.add_stage_hook(h, "pre\n" + tick + "\npost")
    assert "e_stage_hook" in h2 and "e_stage_hook(stage, 1)" in c2 and c2.count("#define TICK") == 1
    with pytest.raises(ValueError):
        b.add_stage_hook(h, "no tick macro here")
    assert len(b.engram_proj_blob(1)) == b.ENGRAM_PROJ_BYTES == 132_096
    assert b.RDRAM_LIMIT == 8_357_228 and b.RDRAM_STRICT == 7_597_480 and b.FFN == 1344
    assert b.CASES == ["p5_steady", "p5_sd8_hold_steady", "p5_sd8_sched_steady"] and b.SD_CASES == ["p5_sd8_hold_steady", "p5_sd8_sched_steady"]
    assert b.BUILDS == {"g3l2": (3, 2), "g4l2": (4, 2), "g3l3": (3, 3), "g5l2": (5, 2), "g4l3": (4, 3)}
    exp = {"p5": [{"token_id": 3, "logits_crc32": "0000beef"}]}
    out = Path(__import__("tempfile").mkdtemp(dir="/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign")) / "e.h"
    b.write_expected_header(out, exp, ["p5"])
    assert "x5v6_expected" in out.read_text() and "0x0000beefu" in out.read_text()


def test_gr_patch_and_section_extension() -> None:
    import scripts.build_heldout_x5_v6 as b
    import scripts.build_heldout_x5_pingpong_v3 as base
    saved = dict(base.MAT_SHAPE)
    try:
        b.set_ffn_width(1344)
        v5 = base.generate_inputs(20261019, Path("/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_v1/prompts_v1.json"))
        x5 = v5["sections"]["x5"]
        # g3l2 is v5 itself
        i32 = b.generate_inputs(20261019, Path("/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L30_v1/prompts_v1.json"), 3, 2)
        assert i32["x5_full"] == v5["x5_full"] and i32["x5_resident"] == v5["x5_resident"]
        assert i32["x5_cores"] == [v5["x5_core_a"], v5["x5_core_b"], v5["x5_core_c"]]
        for g, r in ((4, 2), (3, 3), (5, 2)):
            ext = b.extend_sections(x5, 20261019, g, r)
            for layer in range(6):                       # layers 0-5 equal v5's
                for name in base.MAT_SHAPE:
                    for part in ("codes", "scales"):
                        assert ext[f"L{layer}.{name}.{part}"] == x5[f"L{layer}.{name}.{part}"]
            assert ext["attn_norm"][:6 * 2048] == x5["attn_norm"] and ext["ffn_norm"][:6 * 2048] == x5["ffn_norm"]
            assert ext["step_embed"][:12 * 2048] == x5["step_embed"] and len(ext["step_embed"]) == 2 * g * r * 2048
            assert len(ext["attn_norm"]) == 2 * g * 2048
            assert (f"L{2 * g - 1}.wd.codes" in ext) and (f"L{2 * g}.wd.codes" not in ext)
        # R = 2 group blob equals the v5 base implementation byte for byte; R = 3 differs (3 step rows per layer)
        assert b.make_group_blob(x5, 1, 2) == base.make_group_blob(x5, 1)
    finally:
        base.MAT_SHAPE.update(saved)
    # e2e_core patch is exact-once and a no-op-equivalent for g3l2
    h = ("#ifndef E_LOOPS_CFG\n#define E_LOOPS_CFG 4\n#endif\nenum { E_LAYERS = 6, E_LOOPS = E_LOOPS_CFG, E_STEPS = 3 * E_LOOPS_CFG };\n"
         "typedef struct { unsigned n_layers, n_groups, loops_per_group[3]; } e_model;")
    c = ("enum { MAX_N_ENTRIES = 6 * E_NMAT * 2 + 8 };\n(n_ent != 3 * E_NMAT * 2 + 8 && n_ent != 6 * E_NMAT * 2 + 8)\n"
         "unsigned layers = n_ent == 3 * E_NMAT * 2 + 8 ? 3 : 6;\n"
         "    m->n_layers = layers; m->n_groups = layers == 6 ? 3 : 1;\n"
         "    m->loops_per_group[0] = layers == 6 ? 2 : 4; m->loops_per_group[1] = 2; m->loops_per_group[2] = 2; m->is_streamed = false;\n")
    h2, c2 = b.patch_gr(h, c)
    assert "E_LAYERS = 2 * X5V6_G" in h2 and "loops_per_group[X5V6_G]" in h2 and "X5V6_STEPS" in h2
    assert "6 * E_NMAT" not in c2 and "layers == 6" not in c2 and "loops_per_group[1] = 2" not in c2
    with pytest.raises(ValueError):
        b.patch_gr(h, "nothing pinned here")


def test_session_estimates_and_rdram_growth() -> None:
    import scripts.build_heldout_x5_v6 as b
    for name, (g, r) in b.BUILDS.items():
        assert b.session_seconds(g, r, 2) < 900, name
    assert b.extra_state_bytes(3, 2) == 0 and b.extra_state_bytes(5, 2) > b.extra_state_bytes(4, 2) > 0
    assert b.extra_state_bytes(3, 3) == 6 * 512 * 4


def test_v5_f1344_reference_tokens_match_v5_expected_json() -> None:
    import scripts.build_heldout_x5_v6 as b
    p = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v5/build_r3/f1344/expected.json")
    if not p.exists():
        pytest.skip("v5 build_r3 expected.json not present")
    want = [(t["token_id"], t["logits_crc32"]) for t in json.loads(p.read_text())["cases"]["p5_steady"]]
    assert want == b.V5_F1344_TOKENS


@pytest.mark.parametrize("f", [1024, 1152, 1344])
def test_ffn_width_parameter_changes_layer_bytes(f: int) -> None:
    import scripts.build_heldout_x5_v6 as b
    import scripts.build_heldout_x5_pingpong_v3 as base
    saved = dict(base.MAT_SHAPE)
    try:
        b.set_ffn_width(f)
        assert base.MAT_SHAPE["wg"] == (f, 512) and base.MAT_SHAPE["wd"] == (512, f)
        rng = np.random.default_rng(1)
        c, s = base.rand_mat(rng, f, 512, 0.02)
        assert len(c) == f * 512 // 2 and len(s) == f * 512 // 256
    finally:
        base.MAT_SHAPE.update(saved)


def test_ffn_data_pad_sits_between_gate_up_and_down_arrays() -> None:
    import scripts.build_heldout_x5_v6 as b
    import scripts.build_heldout_x5_pingpong_v3 as base

    saved = dict(base.MAT_SHAPE)
    try:
        b.set_ffn_width(1024)
        sections = {}
        for layer in range(2):
            for i, (name, (rows, cols)) in enumerate(base.MAT_SHAPE.items()):
                codes_n = rows * cols // 2
                scales_n = (rows // 8) * ((cols + 63) // 64) * 2
                sections[f"L{layer}.{name}.codes"] = bytes([0x10 + layer * 16 + i]) * codes_n
                sections[f"L{layer}.{name}.scales"] = bytes([0x80 + layer * 16 + i]) * scales_n
        sections["attn_norm"] = bytes([0x31]) * (2 * 2048)
        sections["ffn_norm"] = bytes([0x32]) * (2 * 2048)
        sections["step_embed"] = bytes([0x33]) * (4 * 2048)

        pad = 64
        plain = b.make_group_blob(sections, 0, 2)
        assert plain == base.make_group_blob(sections, 0)
        padded = b.make_group_blob(sections, 0, 2, pad)
        plain_offsets = []
        padded_offsets = []

        def check_layer(blob: bytes, layer: int, data_pad: int) -> dict[str, int]:
            start, size = struct.unpack_from(">II", blob, 16 + layer * 8)
            record = blob[start:start + size]
            assert len(record) == size
            offset = 0
            found = {}
            found_scales = {}
            for name, (rows, cols) in base.MAT_SHAPE.items():
                if name in ("wu", "wd"):
                    assert record[offset:offset + data_pad] == bytes(data_pad)
                    offset += data_pad
                offset = base.align(offset)
                codes = sections[f"L{layer}.{name}.codes"]
                found[name] = offset
                assert record[offset:offset + len(codes)] == codes
                offset = base.align(offset + len(codes))
                scales = sections[f"L{layer}.{name}.scales"]
                found_scales[name] = offset
                assert record[offset:offset + len(scales)] == scales
                offset = base.align(offset + len(scales))
            assert offset == b.ffn_data_layout(data_pad)["cpu_data_offset"]
            assert record[offset:offset + 2048] == sections["attn_norm"][layer * 2048:(layer + 1) * 2048]
            offset = base.align(offset + 2048)
            assert record[offset:offset + 2048] == sections["ffn_norm"][layer * 2048:(layer + 1) * 2048]
            offset = base.align(offset + 2048)
            for r in range(2):
                idx = layer + r * 2
                assert record[offset:offset + 2048] == sections["step_embed"][idx * 2048:(idx + 1) * 2048]
                offset = base.align(offset + 2048)
            assert offset == size
            expected = b.ffn_data_layout(data_pad)["arrays"]
            assert found == {name: entry["codes_offset"] for name, entry in expected.items()}
            assert found_scales == {name: entry["scales_offset"] for name, entry in expected.items()}
            return found

        for layer in range(2):
            plain_offsets.append(check_layer(plain, layer, 0))
            padded_offsets.append(check_layer(padded, layer, pad))
            plain_size = struct.unpack_from(">II", plain, 16 + layer * 8)[1]
            padded_size = struct.unpack_from(">II", padded, 16 + layer * 8)[1]
            assert padded_size == plain_size + 2 * pad
        for before, after in zip(plain_offsets, padded_offsets):
            assert after["wg"] == before["wg"]
            assert after["wu"] == before["wu"] + pad
            assert after["wd"] == before["wd"] + 2 * pad
        assert len(padded) == len(plain) + 4 * pad
        assert b.ffn_data_layout(pad)["pad_bytes_before"] == {"wu": pad, "wd": pad}
    finally:
        base.MAT_SHAPE.update(saved)


def test_ffn_data_pad_requires_zero_or_64_byte_alignment() -> None:
    import scripts.build_heldout_x5_v6 as b

    for pad in (-64, 1, 65_600):
        with pytest.raises(ValueError, match="multiple of 64"):
            b.validate_ffn_data_pad(pad)


def test_ffn_state_gap_after_gate_compiles_to_exact_member_offsets(tmp_path: Path) -> None:
    import scripts.build_heldout_x5_v6 as b

    original = (ROOT / "benchmarks/n64/e2e_decoder_v1/e2e_core.h").read_text()
    assert b.patch_ffn_state_gap_after_gate(original, 0) == original
    for gap in (-64, 1, 65_600):
        with pytest.raises(ValueError, match="multiple of 64"):
            b.validate_ffn_state_gap_after_gate_bytes(gap)

    source = tmp_path / "state_layout.c"
    header_path = tmp_path / "e2e_core.h"
    source.write_text(
        '#include <stddef.h>\n#include <stdio.h>\n#include "e2e_core.h"\n'
        'int main(void) { printf("%zu,%zu,%zu,%zu,%zu,%zu\\n", '
        'offsetof(e_state, gate), offsetof(e_state, up), offsetof(e_state, ff), '
        'offsetof(e_state, down), offsetof(e_state, q6), offsetof(e_state, quant)); return 0; }\n'
    )
    offsets = {}
    for gap in (0, 4096, 8192):
        header_path.write_text(b.patch_ffn_state_gap_after_gate(original, gap))
        exe = cc(tmp_path, f"state_layout_{gap}", [source], ["-I" + str(tmp_path), "-DE_F_CFG=960"])
        values = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip()
        offsets[gap] = tuple(int(value) for value in values.split(","))

    base, gap4, gap8 = offsets[0], offsets[4096], offsets[8192]
    assert gap4[0] == base[0] and gap8[0] == base[0]
    assert tuple(gap4[i] - base[i] for i in range(1, 6)) == (4096,) * 5
    assert tuple(gap8[i] - base[i] for i in range(1, 6)) == (8192,) * 5


def test_host_oracle_steady_matches_single_token_last_position(tmp_path: Path) -> None:
    """Verifies that host_oracle emits 4 lines and line 3 equals the frozen v4 position 127 token + CRC."""
    v4_expected = {1024: (1441, "5cd33d22"), 1344: (3734, "474aa5a4")}
    cdir = Path("/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/build_r1/f1024/source/benchmarks/n64/e2e_decoder_v1")
    for f in (1024, 1344):
        exe = tmp_path / f"host_oracle_f{f}"
        subprocess.run(["cc", "-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off", f"-DE_F_CFG={f}", "-DE_LOOPS_CFG=4",
                        "-I" + str(cdir), str(OWN / "host_oracle.c"), str(cdir / "e2e_core.c"), "-lm", "-o", str(exe)],
                       check=True, cwd=ROOT)
        weights_path = Path(f"/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/build_r1/f{f}/oracle/x5g3_f{f}.bin")
        prompts_path = Path(f"/Volumes/NVM/Tensor64-Private/working/heldout_x5_v4/build_r1/f{f}/oracle/prompts.bin")
        cp = subprocess.run([str(exe), str(weights_path), str(prompts_path)], check=True, capture_output=True, text=True)
        lines = [line.strip().split() for line in cp.stdout.strip().splitlines() if line.strip()]
        assert len(lines) == 4, f"expected 4 lines, got {len(lines)}"
        last_tok, last_crc = int(lines[3][0]), lines[3][1].lower()
        exp_tok, exp_crc = v4_expected[f]
        assert (last_tok, last_crc) == (exp_tok, exp_crc), f"F{f} pos 127 mismatch: {last_tok} {last_crc} vs {exp_tok} {exp_crc}"

# ---- MoE two-phase DMA and compact INT4 tail regression ----

def test_moe_two_phase_chain_state_machine(tmp_path: Path) -> None:
    exe = cc(tmp_path, "moe_chain", [OWN / "test_moe_chain.c"])
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "x5v6 MoE two-phase PI chain: PASS" in out.stdout


def test_moe_compact_672_gemv_matches_zero_padded_704(tmp_path: Path) -> None:
    exe = cc(tmp_path, "moe_tail",
             [OWN / "test_moe_tail.c", ROOT / "benchmarks/n64/kernels/gemv_i4.c",
              ROOT / "benchmarks/n64/kernels/norm_quant.c"])
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "x5v6 compact 672-column INT4 tail: PASS" in out.stdout


def test_bram_schedule_cdb3_and_reject_too_few_gaps(tmp_path: Path) -> None:
    exe = cc(tmp_path, "bram_schedule", [OWN / "test_x5v6_sd_bram_sched.c"])
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "PASS (8/8 sectors, one PI DMA" in out.stdout



def test_bram_trace_allows_overlap_but_never_two_pi_dmas() -> None:
    m,isr,_ = synth_token_events(sd=False,step=STEP,token_idx=0,start_clock=0)
    # First load is issued at t=11 and completes at t=21.
    # Async SD is issued at t=10, survives the weight DMA, then BRAM copy at t=22..24.
    m.extend([pack(10,v.ENAME["SD_READ_BEG"],0,0),
              pack(22,v.ENAME["BRAM_COPY_BEG"],0,0),
              pack(24,v.ENAME["BRAM_COPY_END"],0,0),
              pack(25,v.ENAME["SD_READ_END"],0,0)])
    ev=events_of(m,isr)
    a=v.analyze_trace(ev, ev[-1]["t"], STEP, False, TPS, sd_bram=True)
    assert not a["errors"], a["errors"]
    bad=v.analyze_trace(ev, ev[-1]["t"], STEP, False, TPS, sd_bram=False)
    assert any("SD read 0 overlaps" in err for err in bad["errors"])
    m_bad=[pack(15,v.ENAME["BRAM_COPY_BEG"],0,0) if x==pack(22,v.ENAME["BRAM_COPY_BEG"],0,0) else
           pack(17,v.ENAME["BRAM_COPY_END"],0,0) if x==pack(24,v.ENAME["BRAM_COPY_END"],0,0) else x
           for x in m]
    ev_bad=events_of(m_bad,isr)
    bad_copy=v.analyze_trace(ev_bad,ev_bad[-1]["t"],STEP,False,TPS,sd_bram=True)
    assert any("BRAM copy 0 collides" in err for err in bad_copy["errors"])


def test_bram_telemetry_fails_missing_reread_and_gap_contract() -> None:
    case="p5_sd8_bram_steady"
    m={"context_tokens":128,
       "sd_bram_schedule":{"consumer":"next token pass1"}}
    rows=[{"j":str(j),"issued":"8","deadline_busy":"0",
           "copy_ticks":"5000","exposed_wait_ticks":"200","integrity":"1"} for j in range(4)]
    totals=[{"issued":"1016","copied":"1016","reread_ok":"1016","reread_fail":"0"}]
    assert v.check_bram_telemetry(case,rows,totals,m)==[]
    assert "BRAM re-read failures" in str(v.check_bram_telemetry(case,rows,[dict(totals[0],reread_fail="1")],m))
    assert "missing BRAM issues" in str(v.check_bram_telemetry(case,[dict(rows[0],issued="7")]+rows[1:],totals,m))
    assert "missing BRAM schedule receipt" in str(v.check_bram_telemetry(case,rows,totals,{}))


def test_ffn_option_rejects_bad_widths_before_any_build(tmp_path: Path) -> None:
    """--ffn is dense only and a multiple of 64; the check runs before the dirty-tree check and any build."""
    for extra in (["--ffn", "1000"], ["--ffn", "32"], ["--ffn", "1152", "--moe-e", "10", "--moe-router-gemv"]):
        cp = subprocess.run([sys.executable, "scripts/build_heldout_x5_v6.py", "--builds", "g5l2", "--output-root", str(tmp_path / "o")] + extra,
                            cwd=ROOT, capture_output=True, text=True)
        assert cp.returncode != 0 and "--ffn is dense only" in cp.stderr, (extra, cp.stderr[-300:])
    assert not (tmp_path / "o").exists()
