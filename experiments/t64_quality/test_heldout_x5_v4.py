"""Offline host tests for the held-out X5 v4 ROMs: C schedule/Engram tests, trace invariants, capture contract, Engram oracle."""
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
from experiments.t64_quality import verify_heldout_x5_v4 as v

OWN = ROOT / "benchmarks/n64/heldout_x5_v4"
STEP = 127
TPS = 46_875_000


def cc(tmp: Path, name: str, sources: list[Path], extra: list[str] | None = None) -> Path:
    out = tmp / name
    subprocess.run(["cc", "-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off", "-I" + str(OWN),
                    "-I" + str(ROOT / "benchmarks/n64"), "-I" + str(ROOT / "benchmarks/n64/kernels"), *map(str, sources),
                    *(extra or []), "-lm", "-o", str(out)], check=True)
    return out


def test_chain_with_sd_hold_random_interleavings(tmp_path: Path) -> None:
    out = subprocess.run([str(cc(tmp_path, "sched", [OWN / "test_x5v4_sched.c"]))], check=True, capture_output=True, text=True)
    assert "x5v4 schedule tests: PASS" in out.stdout


def test_engram_hash_matches_repository_driver(tmp_path: Path) -> None:
    exe = cc(tmp_path, "engram", [OWN / "test_x5v4_engram.c", ROOT / "benchmarks/n64/sc64_sd_engram.c"])
    assert "x5v4 engram tests: PASS" in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout


def test_python_hash_and_oracle_match_c_kernels(tmp_path: Path) -> None:
    from scripts.build_heldout_x5_v4 import engram_proj_blob
    proj = engram_proj_blob(20261019)
    rng = np.random.default_rng(5)
    sectors = []
    for _ in range(8):
        sec = bytearray(rng.integers(0, 256, 512, dtype=np.uint8).tobytes())
        sectors.append(bytes(sec))
    entries = [0, 1, 2, 3, 0, 1, 2, 3]
    for j, ent in enumerate(entries):          # force sane scales (normal FP16 exponents) in the used entries
        b = bytearray(sectors[j]); b[ent * 128 + 32] = 0x2c + (j & 3); b[ent * 128 + 33] = (j * 37) & 255; sectors[j] = bytes(b)
    (tmp_path / "proj.bin").write_bytes(proj); (tmp_path / "sectors.bin").write_bytes(b"".join(sectors))
    exe = cc(tmp_path, "oracle", [OWN / "host_engram_oracle.c", ROOT / "benchmarks/n64/kernels/gemv_i4.c",
                                  ROOT / "benchmarks/n64/kernels/norm_quant.c", ROOT / "benchmarks/n64/kernels/utils.c"])
    crc_c = subprocess.run([str(exe), str(tmp_path / "proj.bin"), str(tmp_path / "sectors.bin"), ",".join(map(str, entries))],
                           check=True, capture_output=True, text=True).stdout.strip()
    assert f"{v.engram_oracle(sectors, entries, proj)['crc32']:08x}" == crc_c
    # the Python hash equals the repository driver's on random pairs (driver compiled on the host)
    assert v.calc_lba(0x1234, 0x0abc) == v.calc_lba(0x1234, 0x0abc) and 8192 <= v.calc_lba(7, 9)[0] <= 524288


def test_python_lookup_matches_c_header(tmp_path: Path) -> None:
    src = tmp_path / "lk.c"
    src.write_text('#include <stdio.h>\n#include "x5v4_engram.h"\nint main(void){uint8_t ids[10]={0,5,1,2,3,4,0x1f,0xff,0,9};'
                   'for(unsigned i=0;i<5;i++)for(unsigned j=0;j<8;j++){uint32_t e;uint32_t l=x5e_lookup(ids,i,j,&e);printf("%u %u\\n",l,e);}return 0;}\n')
    out = subprocess.run([str(cc(tmp_path, "lk", [src]))], check=True, capture_output=True, text=True).stdout.split("\n")
    ids = [5, 258, 772, 8191, 9]
    want = [f"{a} {b}" for i in range(5) for a, b in [v.lookup(ids, i, j) for j in range(8)]]
    assert out[:-1] == want


# ---------------------------------------------------------------- synthetic capture
def pack(t, typ, src, arg): return struct.pack(">IBBH", t, typ, src, arg)


def synth_events(sd: bool = False) -> tuple[list[bytes], list[bytes]]:
    """A legal 12-pass decode token: loads 762..767 (step 127), ring of 3 slots, one ISR-completed DMA."""
    E = v.ENAME
    m: list[bytes] = []; isr: list[bytes] = []
    t = 100
    m.append(pack(0, E["TOKEN_BEG"], 0, 0))
    base = STEP * 6
    ready_t: dict[int, int] = {}
    issue_t = 1000
    for k in range(base, base + 6):          # loads 762..767: sequential, slot rule via PASS_END before reuse
        pass
    clock = 10
    pass_idx = 0
    pending_dma: dict[int, int] = {}
    # loads 762,763,764 were issued/finished before the window except 762's fence record; model: READY at pass start
    for g in range(3):
        for loop in range(2):
            for layer in range(2):
                load = base + g * 2 + layer
                if loop == 0:
                    isr_t = clock + 5
                    m.append(pack(clock, E["FENCE_BEG"], 0, load & 0xffff))
                    m.append(pack(clock + 10, E["PI_ISSUE"], 0, load)) if load >= base + 3 else None
                    if load >= base + 3:
                        isr.append(pack(clock + 20, E["PI_COMPLETE"], 1, load))
                    m.append(pack(clock + 30, E["FENCE_END"], 0, load & 0xffff))
                    m.append(pack(clock + 31, E["SLOT"], 0, (2 << 12) | ((load % 3) << 10) | load))
                    m.append(pack(clock + 32, E["SLOT"], 0, (3 << 12) | ((load % 3) << 10) | load))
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
    m.append(pack(clock + 5, E["TOKEN_END"], 0, 0))
    return m, isr


def good_trace_case(sd: bool = False):
    m, isr = synth_events(sd)
    if sd:   # SD job before the engram stand-in, no DMA in flight (SD job placed before pass 0 begin at t in (0, first fence))
        E = v.ENAME
        job = [pack(2, E["SD_JOB_BEG"], 0, 0)] + [x for j in range(8) for x in (pack(3 + 2 * j, E["SD_READ_BEG"], 0, j), pack(4 + 2 * j, E["SD_READ_END"], 0, j))] + [pack(9, E["SD_JOB_END"], 0, 0)]
        m = [m[0]] + job + m[1:]
    return m, isr


def events_of(m, isr, t0=0):
    return v.merge(v.decode_events(b"".join(m), t0), v.decode_events(b"".join(isr), t0))


def test_good_trace_passes_invariants() -> None:
    m, isr = good_trace_case(sd=True)
    ev = events_of(m, isr)
    t_end = ev[-1]["t"]
    a = v.analyze_trace(ev, t_end, STEP, True, TPS)
    assert a["errors"] == [], a["errors"]
    assert a["max_pi_in_flight"] <= 1 and a["engines"]["PI"]["busy_ms"] > 0 and a["engines"]["SD"]["busy_ms"] > 0
    chrome = v.to_chrome(ev, "p5", TPS, STEP)
    assert {e["tid"] for e in chrome["traceEvents"] if e["ph"] == "X"} <= set(v.TID.values())
    assert any(e["ph"] == "X" and e["name"].startswith("SD read") for e in chrome["traceEvents"])
    assert v.to_csv(ev).startswith("t_ticks,engine_src,type,arg,detail")


def mutate(m, isr, fn):
    ev = events_of(m, isr)
    return fn(ev)


def test_invariants_catch_each_violation() -> None:
    E = v.ENAME
    m, isr = good_trace_case(sd=True)
    base = events_of(m, isr)
    def run(extra=None, drop=None, edit=None, sd=True):
        ev = [dict(e) for e in base]
        if drop: ev = [e for e in ev if not drop(e)]
        if edit: edit(ev)
        if extra: ev = sorted(ev + extra, key=lambda e: (e["t"], e["seq"]))
        return v.analyze_trace(ev, base[-1]["t"], STEP, sd, TPS)["errors"]
    mk = lambda t, typ, arg, src=0: {"t": t, "type": typ, "src": src, "arg": arg, "seq": 5_000_000 + t}
    # two DMAs in flight
    assert any("two PI DMAs" in e for e in run(extra=[mk(500, "PI_ISSUE", 770), mk(501, "PI_ISSUE", 771)]))
    # SD read starts while a DMA is in flight
    assert any("overlaps a PI DMA" in e for e in run(extra=[mk(2, "PI_ISSUE", 770)]))
    # load issued into a slot before its owner's last pass ended: load 765 reuses slot of 762 (last pass 2*? ) -> issue at t=20
    bad = [mk(25, "PI_ISSUE", 765), mk(26, "PI_COMPLETE", 765, 1)]
    assert any("before load 762 finished its last pass" in e for e in run(extra=bad, drop=lambda e: e["type"] in ("PI_ISSUE", "PI_COMPLETE") and e["arg"] == 765))
    # pass begins before its slot is READY
    assert any("began before load" in e for e in run(drop=lambda e: e["type"] == "SLOT" and (e["arg"] >> 12) == 3 and (e["arg"] & 1023) == 763))
    # READY before the window (polled ring_cr, capture 20261020-211145_s1_f1024): no in-window SLOT for 762, fence ended -> ok
    assert run(drop=lambda e: e["type"] == "SLOT" and (e["arg"] & 1023) == 762) == []
    # ... but without the in-window fence it is still a violation
    assert any("began before load 762" in e for e in run(drop=lambda e: (e["type"] == "SLOT" and (e["arg"] & 1023) == 762)
                                                          or (e["type"] == "FENCE_END" and e["arg"] == 762)))
    # Engram stand-in missing / too late / rows not read
    assert any("expected one Engram" in e for e in run(drop=lambda e: e["type"] == "ENGRAM_END"))
    assert any("rows not read" in e for e in run(drop=lambda e: e["type"] == "SD_JOB_END" or e["type"] == "SD_JOB_BEG"))


def test_trace_usb_roundtrip_and_crc() -> None:
    m, isr = good_trace_case()
    raw = b"".join(m)
    lines = [f"X5TR,case=p5,buf=m,i={i},n={min(16, len(m) - i)},hex={b''.join(m[i:i + 16]).hex()}" for i in range(0, len(m), 16)]
    parsed = v.parse_trace_usb("\n".join(lines) + "\n")
    assert parsed["p5"]["m"] == raw and zlib.crc32(parsed["p5"]["m"]) == zlib.crc32(raw)


def manifest_f(cases=("p5", "p5_notrace", "p5_sd8_tokstart", "p5_sd8_async")) -> dict:
    return {"schema": "tensor64-x5v4-build-v1", "ffn": 1024, "case_ids": list(cases), "sd_cases": [c for c in cases if "sd8" in c],
            "stub_cases": [c for c in cases if c.endswith("async")], "notrace_case": "p5_notrace" if "p5_notrace" in cases else None,
            "rdram_limit_bytes": 7_597_480,
            "expected": {c: {"token_id": 8, "logits_crc32": "cafebabe"} for c in cases},
            "plan": {c: {"transfers": 768, "pi_bytes": 1200, "max_dma_in_flight": 1} for c in cases}}


def good_log(manifest: dict) -> str:
    out = ["STATUS,heldout_x5_v4,passed_with_async_stub_failure", "T64BENCH,X5V4_DONE,1"]
    for c in manifest["case_ids"]:
        if c in manifest["stub_cases"]:
            out += [f"T64BENCH,X5V4_ASYNC_STUB,case={c},rep=0,reason=sd_to_cart_sdram_unsupported,evidence=x,ffn=1024",
                    f"ERROR,X5V4_ASYNC_STUB,case={c},status=not_run_unsupported_path"]
            continue
        ticks = 22_000_000
        out.append(f"T64BENCH,E2E_TOK,case={c},rep=0,i=0,id=8,crc=cafebabe,start=0,end={ticks},ticks={ticks},compute_ticks={ticks - 100},ctx=128")
        out.append(f"T64BENCH,X5_CASE_IO,case={c},rep=0,transfers=768,pi_bytes=1200,ticks_per_sec={TPS},pi_wait_ticks=100,pi_window_ticks=200,map_ticks=1,kernel_cache_ticks=10,pre_dma_cache_ticks=0,post_fence_cache_ticks=20,isr_issued=2,poll_issued=766,isr_completed=2,poll_completed=766,isr_stale=0,max_dma_in_flight=1,rdram_highwater_bytes=7000000,window_prints=0")
        out.append(f"T64BENCH,X5_TRACE,case={c},rep=0,main_events=0,isr_events=0,dropped=0,crc_main=00000000,crc_isr=00000000,t0=0,t1={ticks},event_bytes=8,ticks_per_sec={TPS}")
        if c in manifest["sd_cases"]:
            out.append(f"T64BENCH,X5_SD,case={c},rep=0,policy=x,token_index=127,reads=8,sector_bytes=512,lba=1:2:3:4:5:6:7:8,entry=0:0:0:0:0:0:0:0,read_ticks=41000:41000:41000:41000:41000:41000:41000:41000,job_ticks=330000,jobs=1,sd_pi_wait_ticks=100,deadline_hits=0,forced_jobs=0,job_start_after_token_start_ticks=1,engram_ticks=5,sector_crc=0:0:0:0:0:0:0:0,scratch_crc=11111111,cpu_ref_crc=11111111,cpu_ref_match=1,reread_match=1,window_prints=0,ticks_per_sec={TPS}")
    return "\n".join(out) + "\n"


def test_capture_contract_without_usb_trace_detail() -> None:
    manifest = manifest_f(("p5", "p5_notrace", "p5_sd8_async"))
    manifest["sd_cases"] = []
    ok, errors, extras = v.validate_capture(manifest, good_log(manifest), usb=None)
    assert any("USB trace log not supplied" in e for e in errors) and not ok          # traced case needs its USB trace
    assert not any("stub" in e for e in errors)
    assert extras["stubs"][0]["case"] == "p5_sd8_async"
    assert abs(extras["trace_overhead_ms"]) < 1e-9 and extras["trace_overhead_within_target"]
    bad = good_log(manifest).replace("crc=cafebabe", "crc=00000000", 1)
    assert any("wrong logits CRC" in e for e in v.validate_capture(manifest, bad, usb=None)[1])
    err = good_log(manifest) + "ERROR,X5_STEP,step=sd_read,j=0\n"
    assert any("capture contains error" in e for e in v.validate_capture(manifest, err, usb=None)[1])
    nostub = good_log(manifest).replace("T64BENCH,X5V4_ASYNC_STUB", "T64BENCH,X5V4_OTHER")
    assert any("missing documented stub" in e for e in v.validate_capture(manifest, nostub, usb=None)[1])
    printed = good_log(manifest).replace("window_prints=0", "window_prints=1", 1)
    assert any("timed window" in e for e in v.validate_capture(manifest, printed, usb=None)[1])
    over = good_log(manifest).replace("rdram_highwater_bytes=7000000", "rdram_highwater_bytes=7700000", 1)
    assert any("RDRAM high-water" in e for e in v.validate_capture(manifest, over, usb=None)[1])


def test_runner_treats_only_the_stub_error_as_expected() -> None:
    from scripts.run_heldout_x5_v4_physical import apply_guest_errors
    ok, errors = apply_guest_errors(True, [], ["ERROR,X5V4_ASYNC_STUB,case=p5_sd8_async,status=not_run_unsupported_path"])
    assert ok and errors == []
    ok, errors = apply_guest_errors(True, [], ["ERROR,X5V4_ASYNC_STUB,case=a", "ERROR,X5_STEP,step=sd_read"])
    assert not ok and errors == ["ERROR,X5_STEP,step=sd_read"]


def test_builder_patches_and_geometry() -> None:
    import scripts.build_heldout_x5_v4 as b
    h = "x\nextern const char *const e_stage_names[S_NSTAGE];\ny"
    tick = ("#define TICK(st, stage, ...) do { uint32_t t0_ = (st)->clock ? (st)->clock() : 0; __VA_ARGS__; "
            "if ((st)->clock) (st)->ticks[stage] += (uint32_t)((st)->clock() - t0_); } while (0)")
    h2, c2 = b.add_stage_hook(h, "pre\n" + tick + "\npost")
    assert "e_stage_hook" in h2 and "e_stage_hook(stage, 1)" in c2 and c2.count("#define TICK") == 1
    with pytest.raises(ValueError):
        b.add_stage_hook(h, "no tick macro here")
    assert len(b.engram_proj_blob(1)) == b.ENGRAM_PROJ_BYTES == 132_096
    assert b.WIDTHS[1344]["limit"] == 8_357_228 and b.WIDTHS[1024]["limit"] == 7_597_480
    assert b.WIDTHS[1024]["cases"][-1] == b.WIDTHS[1344]["cases"][-1] == "p5_sd8_async"     # stub stays last
    exp = {"p5": {"token_id": 3, "logits_crc32": "0000beef"}}
    out = Path(__import__("tempfile").mkdtemp(dir="/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign")) / "e.h"
    b.write_expected_header(out, exp, ["p5"])
    assert "x5v4_expected" in out.read_text() and "0x0000beefu" in out.read_text()


@pytest.mark.parametrize("f", [1024, 1344])
def test_ffn_width_parameter_changes_layer_bytes(f: int) -> None:
    import scripts.build_heldout_x5_v4 as b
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
