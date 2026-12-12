#!/usr/bin/env python3
"""Run a C2K ROM under CPU-only Ares and verify the 64-token receipt."""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
import pty
import selectors
import subprocess
import sys
import time
from pathlib import Path


def run_ares(rom: Path, ares: Path, log: Path, timeout: float, *,
             wait_for_slot: bool = False, rsp_profile: Path | None = None) -> None:
    # Process stdout is streamed to the log. Completion comes from the guest's
    # success/error line, never from creation of an output file.
    env = dict(os.environ, VK_ICD_FILENAMES="/dev/null", VK_DRIVER_FILES="/dev/null",
               VK_LOADER_DRIVERS_SELECT="none")
    if rsp_profile:
        env["T64_RSP_PROFILE"] = str(rsp_profile.resolve())
    argv = [str(ares), "--system", "Nintendo 64", "--no-file-prompt",
            "--setting", "Video/Blocking=false", "--setting", "Input/Defocus=Block",
            "--setting", "Nintendo64/ExpansionPak=true", rom.name]
    state = "Ares timed out without a terminal guest record"
    with open("/tmp/t64-ares.lock", "a") as lock, log.open("w") as evidence:
        fcntl.flock(lock, fcntl.LOCK_EX if wait_for_slot else fcntl.LOCK_EX | fcntl.LOCK_NB)
        evidence.write("EMU Ares, Vulkan ICDs disabled\n")
        evidence.write(f"COMMAND={argv!r}\n")
        evidence.write(f"ARES_SHA256={sha256(ares)}\n")
        evidence.write(f"ROM_SHA256={sha256(rom)}\n")
        if profile := env.get("T64_RSP_PROFILE"):
            evidence.write(f"T64_RSP_PROFILE={profile}\n")
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen(argv, cwd=rom.parent, env=env, stdin=subprocess.DEVNULL,
                                    stdout=slave, stderr=slave)
        finally:
            os.close(slave)
        try:
            deadline = time.monotonic() + timeout
            pending = b""
            with selectors.DefaultSelector() as selector:
                selector.register(master, selectors.EVENT_READ)
                while deadline > time.monotonic():
                    if not selector.select(min(1, max(0, deadline - time.monotonic()))):
                        if proc.poll() is not None:
                            state = f"Ares exited ({proc.returncode}) before guest success"
                            break
                        continue
                    try:
                        chunk = os.read(master, 65536)
                    except OSError as exc:
                        if exc.errno != errno.EIO:
                            raise
                        chunk = b""
                    if not chunk:
                        state = "Ares output closed before guest success"
                        break
                    pending += chunk
                    lines = pending.split(b"\n")
                    pending = lines.pop()
                    for data in lines:
                        ln = data.decode(errors="replace").rstrip("\r")
                        evidence.write(ln + "\n")
                        if "Vulkan Enabled" in ln or "paraLLEl-RDP" in ln:
                            state = "Ares selected the GPU path"
                        elif ln.startswith(("ERROR,", "T64BENCH,CRASH", "STATUS,heldout_x5_v6,failed")):
                            state = "Guest failure: " + ln
                        elif ln == "STATUS,heldout_x5_v6,passed":
                            state = "passed"
                        else:
                            continue
                        break
                    evidence.flush()
                    if state != "Ares timed out without a terminal guest record":
                        break
            if state == "passed" and env.get("T64_RSP_PROFILE") and proc.poll() is None:
                # The patched interpreter flushes the last sample after an
                # emulated idle interval; SIGTERM bypasses its normal unload.
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            os.close(master)
    if state != "passed":
        raise RuntimeError(f"{state}. See {log}")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse(ln):
    return dict(field.split("=", 1) for field in ln.split(",")[2:])


def pi_windows(lines: list[str], receipt: dict) -> list[dict]:
    """Validate window counters independently of token identity and speed."""
    config = receipt.get("speed_options", {})
    windows = [parse(line) for line in lines if line.startswith("T64BENCH,CDB3_PI_FAST,")]
    if not config.get("pi_fast"):
        if "pi_pwd" in config and windows:
            raise ValueError("PI telemetry contradicts a no-switch control")
        return []
    expected = receipt["prompt_len"] + receipt["decode_tokens"] - 1
    if len(windows) != len(receipt["prompts"]):
        raise ValueError("incomplete or duplicate PI windows")
    for i, row in enumerate(windows):
        counters = ("prompt", "tokens", "fast_sets", "slow_sets", "held", "readback_fail", "window_prints")
        if [int(row.get(k, -1)) for k in counters] != [i, expected, expected, expected+1, expected, 0, 0]:
            raise ValueError(f"PI timing dropped or USB output inside prompt {i}")
        if "pi_pwd" in config:
            pwd = config["pi_pwd"]
            gate = {3: "E3fix-ceea59df", 4: "stock"}.get(pwd)
            if (not gate or config.get("gateware_required") != gate or row.get("gateware_required") != gate
                    or int(row.get("pwd", -1)) != pwd):
                raise ValueError(f"PI profile mismatch at prompt {i}")
    return windows


def verify(log: Path, receipt: dict, float_ref: Path | None) -> dict:
    lines = log.read_text().splitlines()
    rows = [parse(ln) for ln in lines if ln.startswith("T64BENCH,CDB3_TOK,")]
    maps = [parse(ln) for ln in lines if ln.startswith("T64BENCH,CDB3_MAP,")]
    sd = [parse(ln) for ln in lines if ln.startswith("T64BENCH,CDB3_SD,")]
    prompts = receipt["prompts"]
    n_prompts, prompt_len = len(prompts), receipt["prompt_len"]
    ctx, dtok = receipt["ctx"], receipt["decode_tokens"]
    if (len(rows) != n_prompts * dtok or len(receipt["decode"]) != n_prompts
            or len(maps) != n_prompts or len(sd) != 1
            or sd[0]["provider"] != "rom_sector_replay"
            or "STATUS,heldout_x5_v6,passed" not in lines
            or f"ROM_SHA256={receipt['rom_sha256']}" not in lines
            or any(ln.startswith("ERROR,") for ln in lines)):
        raise ValueError("missing or ambiguous CDB3 Ares evidence")
    profiles = pi_windows(lines, receipt)
    totals = dict(wall=0, pi_wait=0, sd_replay=0, rsp_wait=0, cpu_other=0)
    bad_id, bad_crc, bad_mem, bad_float = [], [], [], []
    kv_bytes = 20 * ctx * 2 * (64 + 4) * 2
    for pidx in range(n_prompts):
        m = {k: int(v) for k, v in maps[pidx].items()}
        if m["prompt"] != pidx or not 0 < m["peak"] < 8 * 1024**2 or m["kv"] != kv_bytes:
            raise ValueError(f"invalid RDRAM map for prompt {pidx}: {m}")
        if m["tokens"] != prompt_len + dtok - 1 or m["transfers"] != 20 * m["tokens"]:
            raise ValueError(f"layer-pair streaming contract broken for prompt {pidx}: {m}")
        for j, (got, exp) in enumerate(zip(rows[pidx * dtok:(pidx + 1) * dtok],
                                           receipt["decode"][pidx], strict=True)):
            g = {k: int(v) for k, v in got.items() if k not in ("crc", "mem")}
            outpos = prompt_len - 1 + j
            if (g["prompt"], g["pos"], g["reads"]) != (pidx, outpos, 8):
                raise ValueError(f"position/read contract broken at prompt {pidx} token {j}: {got}")
            if (exp["pos"], exp["input"], exp["token_id"]) != (g["pos"], g["in"], g["id"]):
                bad_id.append((pidx, j))
            if got["crc"] != exp["logits_crc32"]:
                bad_crc.append((pidx, j))
            if got["mem"] != exp["engram_crc32"]:
                bad_mem.append((pidx, j))
            rest = g["wall"] - g["pi_wait"] - g["sd_io"] - g["rsp_wait"]
            if rest < 0:
                raise ValueError(f"timing bucket overlap at prompt {pidx} token {j}")
            for k, v in (("wall", g["wall"]), ("pi_wait", g["pi_wait"]), ("sd_replay", g["sd_io"]),
                         ("rsp_wait", g["rsp_wait"]), ("cpu_other", rest)):
                totals[k] += v
    if float_ref:
        fp = [tuple(map(int, ln.split())) for ln in float_ref.read_text().splitlines() if ln.strip()]
        flat = [(int(g["pos"]), int(g["in"]), int(g["id"])) for g in rows]
        if len(fp) != len(flat):
            raise ValueError(f"float reference returned {len(fp)} tokens")
        bad_float = [j for j, (ref, got) in enumerate(zip(fp, flat, strict=True)) if ref != got]
    return dict(evidence="EMU", pi_windows=profiles, rom_sha256=receipt["rom_sha256"], sd_provider=sd[0]["provider"],
                prompts=n_prompts, prompt_len=prompt_len, generated_tokens=len(rows),
                reads_per_token=8, map_bytes=maps,
                ms_per_token={k: v * 1000 / (len(rows) * int(maps[0]["hz"])) for k, v in totals.items()},
                token_mismatch_indices=bad_id, logit_crc_mismatch_indices=bad_crc,
                engram_crc_mismatch_indices=bad_mem,
                float_reference_mismatch_indices=bad_float if float_ref else None,
                passed=not (bad_id or bad_crc or bad_mem or bad_float))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--float-reference", type=Path)
    p.add_argument("--ares", type=Path, default=Path.home() / "T64-build/ares.app/Contents/MacOS/ares")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--verify-only", action="store_true", help="use an existing Ares execution log")
    p.add_argument("--wait-for-slot", action="store_true", help="queue for the shared Ares lock")
    p.add_argument("--rsp-profile", type=Path, help="write raw profile using patched Ares")
    a = p.parse_args()
    receipt = json.loads(a.receipt.read_text())
    if receipt["rom_mode"] != "emu":
        p.error("expected an EMU build")
    if not a.verify_only:
        rom = Path(receipt["rom"]).resolve()
        if sha256(rom) != receipt["rom_sha256"]:
            p.error("ROM digest disagrees with build receipt")
        run_ares(rom, a.ares.resolve(), a.log, a.timeout, wait_for_slot=a.wait_for_slot,
                 rsp_profile=a.rsp_profile)
    result = verify(a.log, receipt, a.float_reference)
    a.summary.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return not result["passed"]


if __name__ == "__main__":
    sys.exit(main())
