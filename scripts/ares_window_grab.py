#!/usr/bin/env python3
"""Capture Ares GUI window frames via screencapture without stealing focus (Path B)."""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

CACHE_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/tmp/ares-frame-grab")
ROOT = Path(__file__).resolve().parents[1]

SWIFT_SRC = """
import CoreGraphics
import Foundation

let args = CommandLine.arguments
let targetPid = args.count > 1 ? Int32(args[1]) : nil
let windowList = CGWindowListCopyWindowInfo([.optionAll], kCGNullWindowID) as? [[String: Any]] ?? []

for win in windowList {
    let winPid = win[kCGWindowOwnerPID as String] as? Int32 ?? 0
    let ownerName = win[kCGWindowOwnerName as String] as? String ?? ""
    let winId = win[kCGWindowNumber as String] as? Int ?? 0
    let bounds = win[kCGWindowBounds as String] as? [String: Any] ?? [:]
    let width = bounds["Width"] as? Double ?? 0
    let height = bounds["Height"] as? Double ?? 0

    let pidMatches = (targetPid == nil) || (winPid == targetPid!)
    let nameMatches = (ownerName.lowercased() == "ares")

    if pidMatches && nameMatches && width > 100 && height > 100 {
        print(winId)
        exit(0)
    }
}
exit(1)
"""


def get_swift_helper():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / "find_window"
    src_path = CACHE_DIR / "find_window.swift"
    if bin_path.exists():
        return bin_path
    src_path.write_text(SWIFT_SRC.strip())
    subprocess.check_call(["swiftc", "-O", str(src_path), "-o", str(bin_path)])
    return bin_path


def find_window_id(pid=None, timeout=10.0):
    helper = get_swift_helper()
    deadline = time.time() + timeout
    while time.time() < deadline:
        cmd = [str(helper)]
        if pid:
            cmd.append(str(pid))
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            val = res.stdout.strip()
            if val.isdigit():
                return int(val)
        time.sleep(0.3)
    return None


def main():
    p = argparse.ArgumentParser(description="Capture Ares GUI window as PNG")
    p.add_argument("rom", type=Path, help="N64 ROM")
    p.add_argument("--out", type=Path, default=Path("./ares_window_capture.png"), help="Output PNG path or dir")
    p.add_argument("--delay", type=float, default=3.0, help="Seconds to let ROM run before capture")
    args = p.parse_args()

    rom_path = args.rom.resolve()
    out_path = args.out.resolve()
    if out_path.is_dir() or str(args.out).endswith("/"):
        out_path.mkdir(parents=True, exist_ok=True)
        out_path = out_path / "ares_window.png"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    app_bin = Path("/Applications/ares.app/Contents/MacOS/ares")
    if not app_bin.exists():
        print("Error: /Applications/ares.app not found", file=sys.stderr)
        sys.exit(1)

    proc = subprocess.Popen(
        [str(app_bin), "--system", "Nintendo 64", "--no-file-prompt", str(rom_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    pid = proc.pid
    print(f"Launched Ares GUI with pid {pid}...")

    try:
        win_id = find_window_id(pid, timeout=8.0)
        if not win_id:
            win_id = find_window_id(None, timeout=2.0)

        if not win_id:
            print("Error: Could not find Ares window ID", file=sys.stderr)
            sys.exit(2)

        print(f"Found Ares window id: {win_id}. Waiting {args.delay}s...")
        time.sleep(args.delay)

        sc_bin = shutil.which("screencapture") or "/usr/sbin/screencapture"
        res = subprocess.run([sc_bin, "-x", "-o", "-l", str(win_id), str(out_path)], capture_output=True)
        if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            inbox_note = (
                "Path B screencapture blocked by TCC: Screen Recording permission needed for /usr/sbin/screencapture "
                "or terminal runtime.\n"
            )
            inbox_path = Path("/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/tensor64-lead/INBOX.md")
            if inbox_path.exists():
                with open(inbox_path, "a") as f:
                    f.write(inbox_note)
            print("Screencapture failed or blocked by TCC. Note written to INBOX.md", file=sys.stderr)
            sys.exit(3)

        print(f"Successfully captured window to {out_path} ({out_path.stat().st_size} bytes)")

    finally:
        if proc.poll() is None:
            print(f"Terminating Ares pid {pid}...")
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
