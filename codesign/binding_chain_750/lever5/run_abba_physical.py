#!/usr/bin/env python3
"""Opt-in physical T75 ABBA. Without --execute this is strictly read-only.

This tool refuses staged ROMs lacking manifests and new explicit w1 flags.
NEVER run --execute except the SC64 hardware-owner seat with a confirmed lease.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom")
BANK = PRIVATE / "exp-e1/sol11_bank.bin"
VERIFY_ROM = PRIVATE / "sd_verify_build/sd_file_verify.z64"
EXPECTED = PRIVATE / "expected-t75.txt"
BANK_SHA = "ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc"
EXPECTED_SHA = "b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_build(p, selected):
    m = json.loads((p / "manifest.json").read_text())
    rom = p / "x5v6_g5l2.z64"
    assert sha(rom) == m["rom_sha256"], "ROM digest/manifest mismatch"
    r = m["g3_runtime"]
    assert r.get("runtime_guard") is True
    assert r.get("sampler") == "t75-q6-rep13-full-history-v1"
    assert r.get("rsp_gemv_paired") is False, "paired weight layout cannot test w1"
    assert r.get("rsp_gemv_schedule") is selected, "explicit w1 arm mismatch"
    assert r.get("gemv_layout") is None, "legacy INT4 control required"
    assert r.get("trained_export", {}).get("bank_path") == str(BANK)
    assert m.get("rom_sha256")
    assert rom.stat().st_size == 66_715_648, "unexpected ROM size"
    return m, rom


def preflight(output, arm_a, arm_b):
    if output.exists():
        raise FileExistsError("output exists; use an untouched ABBA destination")
    assert sha(BANK) == BANK_SHA, "pinned bank SHA changed"
    assert sha(EXPECTED) == EXPECTED_SHA, "pinned expected T75 SHA changed"
    assert VERIFY_ROM.is_file(), "missing pinned bank verifier ROM"
    a, rom_a = validate_build(arm_a, False)
    b, rom_b = validate_build(arm_b, True)
    for key in ("geometry", "ffn_data_layout"):
        assert a.get(key) == b.get(key), "ABBA structural drift: " + key
    assert a["g3_runtime"]["trained_export"] == b["g3_runtime"]["trained_export"], "trained weights differ"
    assert a["g3_runtime"].get("host_replay_sampler") == b["g3_runtime"].get("host_replay_sampler")
    assert sha(arm_a / "source_prompts.json") == sha(arm_b / "source_prompts.json"), "prompts differ"
    return [("A1", arm_a, rom_a), ("B1", arm_b, rom_b),
            ("B2", arm_b, rom_b), ("A2", arm_a, rom_a)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-a", type=Path, required=True)
    ap.add_argument("--build-b", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--execute", action="store_true", help="HARDWARE-OWNER ONLY: contacts SC64")
    args = ap.parse_args()
    runs = preflight(args.output_root.resolve(), args.build_a.resolve(), args.build_b.resolve())
    for name, build, rom in runs:
        print(f"{name}: {rom} SHA256={sha(rom)}")
    if not args.execute:
        print("PREFLIGHT ONLY: no console interaction; manifests and ROMs validated.")
        return
    # Import the SC64 interface *only* after explicit --execute and full preflight.
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts"),
                    str(ROOT / "benchmarks/n64/g3_champ16k_runtime_v1")]
    from sc64_lock import sc64_session
    import run_sustained_physical as runner

    output = args.output_root.resolve()
    rows = []
    output.mkdir(parents=True, exist_ok=False)
    with sc64_session("b-7bk-lever5-gemv-w1-ABBA", wait_timeout=3600,
                      hold_timeout=9600, preflight_ping=True,
                      teardown_reboot=True):
        for name, build, rom in runs:
            print("HARDWARE trial", name, flush=True)
            old_args = sys.argv
            try:
                sys.argv = [str(runner.__file__), "--build", str(build),
                    "--verify-rom", str(VERIFY_ROM), "--bank", str(BANK),
                    "--bank-sha256", BANK_SHA, "--expected", str(EXPECTED),
                    "--output", str(output / name), "--verify-timeout", "1200",
                    "--hold-timeout", "3600", "--wait-timeout", "60"]
                runner.main()
            finally:
                sys.argv = old_args
            record = json.loads((output / name / "result.json").read_text())
            toks = record.get("tokens") or []
            if (not record.get("passed") or len(toks) != 128 or
                    record.get("runtime_guard") !=
                    "T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok"):
                raise RuntimeError(f"ABBA {name} failed 128 exact / 255 guards: STOP")
            hz = int(toks[0].get("ticks_per_sec") or
                     (record.get("t75_sampler") or {}).get("ticks_per_sec") or 0)
            if not hz:
                raise ValueError("missing physical timebase: no ms estimate")
            ms = 1000 * sum(int(t["total_ticks"]) for t in toks) / (hz * 128)
            rows.append({"run": name, "rom_sha256": sha(rom),
                         "ms_per_token": round(ms, 6), "token_count": 128,
                         "crc_exact": True, "guards": 255})
            print(name, f"128/128 exact; {ms:.6f} ms/token", flush=True)
        (output / "ABBA_SUMMARY.json").write_text(
            json.dumps({"order": "ABBA", "runs": rows,
                        "one_outer_sc64_session": True}, indent=2) + "\n")
    print("ABBA complete, session parked; hardware evidence:", output)


if __name__ == "__main__":
    main()
