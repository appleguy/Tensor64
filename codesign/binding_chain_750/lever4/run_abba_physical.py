#!/usr/bin/env python3
"""Hardware seat only: depth-4 runahead vs default-off in one ABBA session.

Default is a pure local preflight/plan. --execute is required to contact SC64.
NEVER run --execute in the coding lane. The underlying sustained runner nests
reentrantly into the outer session, so the hardware lock is held once for all
four runs and teardown parks on either success or failure.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom")
BANK=PRIVATE/"exp-e1/sol11_bank.bin"
EXPECTED=PRIVATE/"expected-t75.txt"
VERIFY_ROM=PRIVATE/"sd_verify_build/sd_file_verify.z64"
BANK_SHA="ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc"
EXPECTED_SHA="b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd"
# A/B hashes are pinned after both candidate ROMs have been built. Refuse to
# contact hardware unless both SHA records, size and manifest flags match.
MODE_DEPTH=4
ARMS=(("A1","rom-off"), ("B1","rom-on"), ("B2","rom-on"), ("A2","rom-off"))


def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda:f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def preflight(out):
    if out.exists():
        raise ValueError(f"output root exists, choose a fresh path: {out}")
    for path,expected in ((BANK,BANK_SHA),(EXPECTED,EXPECTED_SHA)):
        if sha256(path)!=expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    if not VERIFY_ROM.is_file():
        raise FileNotFoundError(VERIFY_ROM)
    pins=json.loads((HERE/"ROM_LOCK.json").read_text())
    if pins.get("depth")!=MODE_DEPTH or set(pins.get("arms",{}))!={"rom-off","rom-on"}:
        raise ValueError("ROM_LOCK depth or arm set mismatch")
    builds=[]
    for run,arm in ARMS:
        sha=pins["arms"][arm]["sha256"]
        build=HERE/arm/"g5l2"
        rom=build/"x5v6_g5l2.z64"
        if rom.stat().st_size!=pins["arms"][arm]["bytes"] or sha256(rom)!=sha:
            raise ValueError(f"ROM SHA mismatch {run}: {rom}")
        meta=json.loads((build/"manifest.json").read_text())
        if meta["rom_sha256"]!=sha:
            raise ValueError(f"ROM manifest mismatch {run}")
        if meta["g3_runtime"].get("attention_runahead_depth",0)!=(MODE_DEPTH if arm=="rom-on" else 0):
            raise ValueError(f"flag mismatch {run}")
        builds.append((run,build))
    return builds


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",type=Path,required=True,
                        help="new private result root; must not already exist")
    parser.add_argument("--execute",action="store_true",
                        help="HARDWARE-OWNER ONLY: upload/reboot/execute/park console")
    args=parser.parse_args()
    out=args.output_root.resolve()
    builds=preflight(out)
    for run,build in builds:
        print(f"{run}: {build.relative_to(ROOT)} -> {out/run}")
    if not args.execute:
        print("PREFLIGHT PASS: console untouched; rerun with --execute only in hardware-owner seat")
        return

    # Import hardware interfaces only once explicitly authorized.
    sys.path.insert(0,str(ROOT/"scripts"))
    sys.path.insert(0,str(ROOT/"benchmarks/n64/g3_champ16k_runtime_v1"))
    from sc64_lock import sc64_session
    import run_sustained_physical as runner

    # The sustained runner calls sc64_session itself, which enters a reentrant
    # nested session in the same process; there is only one outer lock/park.
    results=[]
    out.mkdir(parents=True,exist_ok=False)
    with sc64_session("b-7bk-lever4-ABBA",wait_timeout=3600,hold_timeout=9600,
                      preflight_ping=True,teardown_reboot=True) as session:
        for run,build in builds:
            print(f"START {run}, one outer session, physical SC64",flush=True)
            runner_args=[
                str(runner.__file__),
                "--build",str(build),
                "--verify-rom",str(VERIFY_ROM),
                "--bank",str(BANK),
                "--bank-sha256",BANK_SHA,
                "--expected",str(EXPECTED),
                "--output",str(out/run),
                "--verify-timeout","1200",
                "--hold-timeout","3600",
                "--wait-timeout","60",
            ]
            old=sys.argv
            try:
                sys.argv=runner_args
                runner.main()
            finally:
                sys.argv=old
            row=json.loads((out/run/"result.json").read_text())
            if not row.get("passed") or len(row.get("tokens",[]))!=128:
                raise RuntimeError(f"ABBA stop: {run} not 128/128 exact")
            if row.get("runtime_guard")!="T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok":
                raise RuntimeError(f"ABBA stop: {run} guard mismatch")
            summary=row.get("t75_sampler") or {}
            hz=summary.get("ticks_per_sec")
            n=summary.get("count")
            # t75_sampler.total_ticks covers the sampler only; token time comes from per-token total_ticks.
            toks=row["tokens"]
            tok_hz=int(toks[0].get("ticks_per_sec") or hz or 0)
            token_ms=round(1000*sum(int(t["total_ticks"]) for t in toks)/tok_hz/len(toks),6) if tok_hz else None
            results.append(dict(run=run,rom_sha256=sha256(build/"x5v6_g5l2.z64"),
                                ms_per_token=token_ms,
                                token_count=128,crc_exact=True,guards=255))
            print(f"FINISH {run}: ms_per_token={token_ms} exact=128/128 guards=255/255",flush=True)
        (out/"ABBA_SUMMARY.json").write_text(json.dumps({"order":"ABBA","runs":results,
               "session":"one outer sc64_session", "physical":True},indent=2)+"\n")
    print(f"ABBA COMPLETE parked session; results in {out}",flush=True)


if __name__=="__main__":
    main()
