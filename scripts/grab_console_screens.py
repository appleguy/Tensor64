#!/usr/bin/env python3
"""Run park and workload ROMs on physical SC64, capturing real screenshots."""
import os, sys, time, shutil, subprocess, select
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live
from sc64_lock import sc64_session, patch_workload_rom

def run_rom_capture(port: str, rom_path: Path, label: str, duration: float, is_workload: bool = False) -> list[Path]:
    run_dir = Path(f"/Volumes/NVM/AI_Agent_Runtime/tmp/t64_capture_{label}")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    
    upload_target = rom_path
    temp_rom = None
    if is_workload:
        upload_target = patch_workload_rom(rom_path, rom_name="synthetic", sha8="998a1831")
        if upload_target != rom_path:
            temp_rom = upload_target
            
    print(f"[{label}] Uploading {upload_target}...")
    cmd = [str(live.DEPLOYER), "-p", port, "upload", "--reboot", "--no-shadow"]
    if is_workload:
        cmd += ["--save-type", "sram"]
    cmd.append(str(upload_target))
    
    cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30, check=True)
    print(f"[{label}] Upload complete. Starting debug listener in {run_dir}...")
    
    proc = live.debug_process(port, cwd=run_dir)
    deadline = time.monotonic() + duration
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout], [], [], 0.5)
            if ready:
                line = proc.stdout.readline()
                if line:
                    sys.stdout.write(f"[{label}] {line}")
                    sys.stdout.flush()
    finally:
        live.terminate_child(proc)
        if temp_rom and temp_rom.exists():
            try: temp_rom.unlink()
            except OSError: pass
            
    found = sorted(list(run_dir.glob("screenshot-*.png")))
    print(f"[{label}] Found {len(found)} screenshots: {[f.name for f in found]}")
    return found

def main():
    port = live.choose_port()
    print(f"Acquired SC64 port: {port}")
    out_dir = Path("/Volumes/NVM/Tensor64-Private/working/status_screens")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    park_rom = ROOT / "benchmarks/n64/sc64_park/t64_sc64_park.z64"
    workload_rom = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/stp_build/synthetic_token.z64")
    
    # 1. Park ROM capture
    from t64_park_header import patch_park_header
    import datetime as dt
    stamp = dt.datetime.now().astimezone().strftime("%y%m%d %H:%M:%S")
    stamped_park = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/t64_park_stamped.z64")
    stamped_park.write_bytes(patch_park_header(park_rom.read_bytes(), stamp, "synthetic", "73d58072", "OK"))
    
    with sc64_session("console-park-screen-grab", wait_timeout=120, hold_timeout=25) as session:
        shots = run_rom_capture(port, stamped_park, "park", duration=4.0, is_workload=False)
        if shots:
            target = out_dir / "console_park_idle_320x240.png"
            shutil.copy(shots[-1], target)
            print(f"Saved: {target}")
            
    # 2. Workload ROM capture
    with sc64_session("console-workload-screen-grab", wait_timeout=120, hold_timeout=60) as session:
        shots = run_rom_capture(port, workload_rom, "workload", duration=38.0, is_workload=True)
        if shots:
            # If 3 or more shots: 0=boot, 1=mid-run (12/24), 2=pass (24/24)
            mid_shot = shots[1] if len(shots) >= 3 else shots[0]
            pass_shot = shots[-1]
            target_run = out_dir / "console_workload_run_320x64.png"
            shutil.copy(mid_shot, target_run)
            print(f"Saved (mid-run): {target_run} from {mid_shot.name}")
            target_pass = out_dir / "console_workload_pass_320x64.png"
            shutil.copy(pass_shot, target_pass)
            print(f"Saved (pass): {target_pass} from {pass_shot.name}")

if __name__ == "__main__":
    main()
