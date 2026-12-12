#!/usr/bin/env python3
"""Verify probe receipts and summarize nominal guest Count, not host time."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
from statistics import median

MODES = ("resident", "stream", "cpu_serial", "sp_serial")
COUNT_HZ = 46_875_000


def score(log, rom, *, require_audit=True, console_session=None):
    raw = log.read_text().splitlines()
    expected_rom = sha256(rom.read_bytes()).hexdigest()
    assert f"ROM_SHA256={expected_rom}" in raw
    ares = [s.split("=", 1)[1] for s in raw if s.startswith("ARES_SHA256=")]
    physical = console_session is not None
    if physical:
        assert not ares and require_audit and console_session
        assert raw[:2] == [f"T64RUNNER,SESSION,id={console_session}", f"ROM_SHA256={expected_rom}"]
        assert not any(x.startswith(("ERROR,", "T64BENCH,CRASH", "PANEL,")) for x in raw)
    else:
        assert len(ares) == 1 and len(ares[0]) == 64
    rows = {key: [] for key in ("START", "TOKEN", "SWEEP", "AUDIT", "WINDOW", "DONE")}
    for s in raw:
        if s.startswith("CEIL,"):
            _, key, *fields = s.split(",")
            rows[key].append(dict(f.split("=", 1) for f in fields))
    assert len(rows["START"]) == len(rows["DONE"]) == 1
    start, done = rows["START"][0], rows["DONE"][0]
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    phase = None
    if start["v"] == "2":
        phase = {"E3fix-ceea59df": "000f0305", "stock": "000f0405",
                 "control": "010f0505"}[start["gateware_required"]]
        expected = set(itertools.product((1, 2), range(3), range(4), [0]))
        expected.update((1, 0, i, 1) for i in range(len(rows["AUDIT"])))
        windows = rows["WINDOW"]
        assert len(windows) == len(expected)
        assert {tuple(int(r[k]) for k in ("mode", "trial", "id", "audit"))
                for r in windows} == expected
        assert all(r["phase"] == phase and r["boot"] == r["restore"] for r in windows)
    else:
        assert start["v"] == "1" and not rows["WINDOW"]
    assert done["ok"] == start["boot_ok"] == "1" and int(start["count_hz_nominal"]) == COUNT_HZ
    assert (start["d"], start["head"], start["loops"]) == ("512", "128", "8")
    assert len(rows["TOKEN"]) == 48 and len(rows["SWEEP"]) == 32
    ids = {(int(r["mode"]), int(r["trial"]), int(r["id"])) for r in rows["TOKEN"]}
    assert ids == set(itertools.product(range(4), range(3), range(4)))
    assert {(int(r["mode"]), int(r["k"])) for r in rows["SWEEP"]} == set(itertools.product(range(4), range(8)))
    assert all(r["ok"] == "1" for r in rows["TOKEN"]+rows["AUDIT"])
    assert all(int(r["pi_bytes"]) == (65536 if int(r["mode"]) in (1, 2) else 0) for r in rows["TOKEN"])
    for s in rows["SWEEP"]:
        ts = [int(s[k]) for k in ("launch", "first", "last", "halt")]
        assert ts == sorted(ts)
    for id in range(4):
        cross_modes = {(r["state"], r["logits"], r["top"]) for r in rows["TOKEN"] + rows["AUDIT"] if int(r["id"]) == id}
        assert len(cross_modes) == 1
    if physical:
        assert start["v"]=="2" and start["gateware_required"]=="E3fix-ceea59df"
        assert len({r["boot"] for r in rows["WINDOW"]})==1
        assert (start["tokens"],start["trials"],start["body_bytes"])==("4","3","524288")
        assert int(done["sp_status"],16)&13==1 and int(done["progress"])==2
        assert len({r["asset"] for r in rows["TOKEN"]})==1
        for r in rows["TOKEN"]:
            total=int(r["count"])
            assert 0 < total <= COUNT_HZ
            assert all(0<=int(r[k])<=total for k in ("active","stripe_window","cpu","tail","head","pi_start","pi_done_ub"))
            if int(r["pi_bytes"]):
                assert 0 <= int(r["pi_start"]) < int(r["pi_done_ub"])
    result = dict(evidence=("PHYS guest CP0 Count" if physical else
                            "EMU guest CP0 Count (nominal clock conversion)"),
                  input_log=log.name, log_sha256=sha256(log.read_bytes()).hexdigest(),
                  rom_sha256=expected_rom, ares_sha256=None if physical else ares[0], count_hz=COUNT_HZ,
                  pi_phase=phase, pi_windows=len(rows["WINDOW"]),
                  gateware_required=start.get("gateware_required"),
                  timed_count=48, audit_count=len(rows["AUDIT"]), modes={})
    if require_audit:
        assert len(rows["AUDIT"]) == 4
        assert {int(r["id"]) for r in rows["AUDIT"]} == set(range(4))
        assert all(r["bad"] == "00" and r["sweeps"] == "8" for r in rows["AUDIT"])
        result["byte_compared_int16_lanes"] = 4 * (8 * 512 + 128)
    for idx, mode in enumerate(MODES):
        mode_rows = [r for r in rows["TOKEN"] if int(r["mode"]) == idx]
        ticks = [int(r["count"]) for r in mode_rows]
        result["modes"][mode] = dict(
            repeats=len(ticks), count_min=min(ticks), count_median=median(ticks),
            count_max=max(ticks), ms_median=median(ticks)*1000/COUNT_HZ,
            count_components_median={k: median(int(r[k]) for r in mode_rows)
                for k in ("active", "stripe_window", "cpu", "tail", "head", "pi_start", "pi_done_ub")})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("rom", type=Path)
    a = p.parse_args()
    print(json.dumps(score(a.log, a.rom), indent=2))
