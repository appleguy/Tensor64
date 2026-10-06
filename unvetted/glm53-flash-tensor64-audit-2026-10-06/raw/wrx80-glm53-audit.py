#!/usr/bin/env python3
"""Run a lean GLM-5.3 audit against the borrowed WRX80 Colibri server safely."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_RUNNER = HERE / "lean-readonly-audit.py"


def parse_meminfo(text: str) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        fields = rest.split()
        if not fields:
            continue
        try:
            value = int(fields[0])
        except ValueError:
            continue
        if len(fields) > 1 and fields[1].lower() == "kb":
            value *= 1024
        values[key] = value
    required = ("MemAvailable", "SwapTotal", "SwapFree")
    missing = [key for key in required if key not in values]
    if missing:
        raise RuntimeError(f"remote meminfo missing: {', '.join(missing)}")
    return values


def remote_meminfo(ssh_bin: str, host: str, distro: str, timeout: float) -> dict[str, int]:
    result = subprocess.run(
        [
            ssh_bin,
            "-T",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={max(1, int(timeout))}",
            host,
            "wsl.exe", "-d", distro, "--exec", "cat", "/proc/meminfo",
        ],
        text=True,
        capture_output=True,
        timeout=timeout + 3,
    )
    if result.returncode != 0:
        raise RuntimeError(f"remote memory probe failed: {result.stderr.strip()}")
    return parse_meminfo(result.stdout)


def fetch_json(url: str, api_key: str, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def fetch_model(base_url: str, api_key: str, timeout: float) -> str:
    payload = fetch_json(base_url.rstrip("/") + "/models", api_key, timeout)
    data = payload.get("data") or []
    if not data or not data[0].get("id"):
        raise RuntimeError("borrowed endpoint returned no model")
    return str(data[0]["id"])


def endpoint_root(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def fetch_health(base_url: str, api_key: str, timeout: float) -> dict:
    return fetch_json(endpoint_root(base_url) + "/health", api_key, timeout)


def fetch_profile(base_url: str, api_key: str, timeout: float) -> dict:
    return fetch_json(endpoint_root(base_url) + "/profile", api_key, timeout)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def terminate(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--runner", type=Path, default=DEFAULT_RUNNER)
    ap.add_argument("--base-url", default="http://127.0.0.1:18000/v1")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--model", default="glm-5.3-flash-colibri")
    ap.add_argument("--ssh-bin", default="ssh")
    ap.add_argument("--ssh-host", default="WRX80")
    ap.add_argument("--wsl-distro", default="z-agent-ubuntu")
    ap.add_argument("--min-available-gb", type=float, default=4.0)
    ap.add_argument("--max-swap-growth-mb", type=float, default=128.0)
    ap.add_argument("--pressure-seconds", type=float, default=10.0)
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--max-probe-failures", type=int, default=3)
    ap.add_argument("--yield-queue-seconds", type=float, default=10.0,
                    help="cancel only this audit if another request queues behind it this long")
    ap.add_argument("--require-idle-seconds", type=float, default=10.0)
    ap.add_argument("--max-idle-wait-seconds", type=float, default=3600.0)
    ap.add_argument("--max-turns", type=int, default=1)
    ap.add_argument("--max-tool-calls", type=int, default=0)
    ap.add_argument("--max-wall-seconds", type=float, default=43200)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="low")
    ap.add_argument("--seed-file", action="append", default=[])
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--web", action="store_true", help="expose bounded public web_search/web_fetch tools to the lean runner")
    args = ap.parse_args()

    if not args.runner.is_file():
        raise SystemExit(f"lean runner missing: {args.runner}")
    if args.poll_seconds <= 0 or args.pressure_seconds <= 0:
        raise SystemExit("poll/pressure intervals must be positive")
    if args.require_idle_seconds < 0 or args.max_idle_wait_seconds <= 0:
        raise SystemExit("idle intervals must be non-negative/positive")
    if args.yield_queue_seconds < 0:
        raise SystemExit("yield queue interval must be non-negative")

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "audit.jsonl"
    err_path = run_dir / "audit.stderr.log"
    watch_path = run_dir / "remote-memory-watch.jsonl"
    manifest_path = run_dir / "run-manifest.json"
    out_path.write_text("", encoding="utf-8")
    err_path.write_text("", encoding="utf-8")
    watch_path.write_text("", encoding="utf-8")

    start_mem = remote_meminfo(args.ssh_bin, args.ssh_host, args.wsl_distro, 5)
    gib = 1024 ** 3
    min_available = int(args.min_available_gb * gib)
    max_swap_growth = int(args.max_swap_growth_mb * 1024 ** 2)
    start_swap_used = start_mem["SwapTotal"] - start_mem["SwapFree"]
    if start_mem["MemAvailable"] < min_available:
        raise SystemExit(
            f"WRX80 has only {start_mem['MemAvailable']/gib:.1f} GiB available; "
            f"minimum is {args.min_available_gb:.1f} GiB"
        )

    idle_started = None
    idle_deadline = time.monotonic() + args.max_idle_wait_seconds
    model = None
    while True:
        now = time.monotonic()
        endpoint_error = None
        try:
            model = fetch_model(args.base_url, args.api_key, 5)
            if model != args.model:
                raise SystemExit(
                    f"borrowed endpoint model mismatch: expected {args.model}, got {model}"
                )
            health = fetch_health(args.base_url, args.api_key, 5)
            scheduler = health.get("scheduler") or {}
            active = int(scheduler.get("active", 0) or 0)
            queued = int(scheduler.get("queued", 0) or 0)
        except SystemExit:
            raise
        except Exception as exc:
            endpoint_error = str(exc)
            active = -1
            queued = -1

        if endpoint_error is None and active == 0 and queued == 0:
            idle_started = idle_started or now
            idle_for = now - idle_started
        else:
            idle_started = None
            idle_for = 0.0

        mem = remote_meminfo(args.ssh_bin, args.ssh_host, args.wsl_distro, 5)
        swap_used = mem["SwapTotal"] - mem["SwapFree"]
        with watch_path.open("a", encoding="utf-8") as watch:
            watch.write(json.dumps({
                "at": time.time(),
                "phase": "idle_wait",
                "scheduler_active": active,
                "scheduler_queued": queued,
                "idle_seconds": idle_for,
                "endpoint_error": endpoint_error,
                "mem_available_bytes": mem["MemAvailable"],
                "swap_used_bytes": swap_used,
            }) + "\n")

        if mem["MemAvailable"] < min_available:
            raise SystemExit("WRX80 memory fell below the launch floor while waiting for idle")
        if swap_used > start_swap_used + max_swap_growth:
            raise SystemExit("WRX80 swap grew beyond the launch allowance while waiting for idle")
        if endpoint_error is None and active == 0 and queued == 0 and idle_for >= args.require_idle_seconds:
            confirmed_model = fetch_model(args.base_url, args.api_key, 5)
            if confirmed_model != args.model:
                raise SystemExit(
                    f"borrowed endpoint model mismatch at launch: expected {args.model}, "
                    f"got {confirmed_model}"
                )
            model = confirmed_model
            break
        if now >= idle_deadline:
            raise SystemExit("borrowed Colibri server did not become stably idle before timeout")
        time.sleep(args.poll_seconds)

    assert model is not None
    baseline_health = fetch_health(args.base_url, args.api_key, 5)
    baseline_profile = fetch_profile(args.base_url, args.api_key, 5)
    write_json(manifest_path, {
        "started_at_utc": subprocess.check_output(["date", "-u", "+%FT%TZ"], text=True).strip(),
        "server_ownership": "borrowed",
        "base_url": args.base_url,
        "model": model,
        "ssh_host": args.ssh_host,
        "wsl_distro": args.wsl_distro,
        "start_mem_available_bytes": start_mem["MemAvailable"],
        "start_swap_used_bytes": start_swap_used,
        "min_available_gb": args.min_available_gb,
        "max_swap_growth_mb": args.max_swap_growth_mb,
        "required_idle_seconds": args.require_idle_seconds,
        "yield_queue_seconds": args.yield_queue_seconds,
        "seed_files": args.seed_file,
        "no_tools": args.no_tools,
        "web_enabled": args.web,
        "scheduler_before": baseline_health.get("scheduler"),
        "profile_seq_before": int(baseline_profile.get("seq", 0) or 0),
    })

    cmd = [
        sys.executable, str(args.runner),
        "--repo", str(args.repo),
        "--prompt-file", str(args.prompt_file),
        "--base-url", args.base_url,
        "--api-key", args.api_key,
        "--model", args.model,
        "--max-turns", str(args.max_turns),
        "--max-tool-calls", str(args.max_tool_calls),
        "--max-wall-seconds", str(args.max_wall_seconds),
        "--max-tokens", str(args.max_tokens),
        "--reasoning-effort", args.reasoning_effort,
    ]
    if args.no_tools:
        cmd.append("--no-tools")
    if args.web:
        cmd.append("--web")
    for seed in args.seed_file:
        cmd.extend(["--seed-file", seed])

    out = out_path.open("w", encoding="utf-8")
    err = err_path.open("w", encoding="utf-8")
    proc: subprocess.Popen[str] | None = None

    def handle_signal(_signum, _frame):
        terminate(proc)
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, text=True)
        low_seconds = 0.0
        swap_seconds = 0.0
        queued_seconds = 0.0
        probe_failures = 0
        while proc.poll() is None:
            time.sleep(args.poll_seconds)
            try:
                mem = remote_meminfo(args.ssh_bin, args.ssh_host, args.wsl_distro, 5)
                health = fetch_health(args.base_url, args.api_key, 5)
                scheduler = health.get("scheduler") or {}
                queued = int(scheduler.get("queued", 0) or 0)
                probe_failures = 0
            except Exception as exc:
                probe_failures += 1
                with watch_path.open("a", encoding="utf-8") as watch:
                    watch.write(json.dumps({
                        "at": time.time(), "probe_error": str(exc), "failures": probe_failures
                    }) + "\n")
                if probe_failures >= args.max_probe_failures:
                    terminate(proc)
                    return 98
                continue

            swap_used = mem["SwapTotal"] - mem["SwapFree"]
            low = mem["MemAvailable"] < min_available
            swap_growth = swap_used > start_swap_used + max_swap_growth
            low_seconds = low_seconds + args.poll_seconds if low else 0.0
            swap_seconds = swap_seconds + args.poll_seconds if swap_growth else 0.0
            queued_seconds = queued_seconds + args.poll_seconds if queued > 0 else 0.0
            with watch_path.open("a", encoding="utf-8") as watch:
                watch.write(json.dumps({
                    "at": time.time(),
                    "mem_available_bytes": mem["MemAvailable"],
                    "swap_used_bytes": swap_used,
                    "low_seconds": low_seconds,
                    "swap_growth_seconds": swap_seconds,
                    "scheduler_queued": queued,
                    "queued_seconds": queued_seconds,
                }) + "\n")
            if args.yield_queue_seconds and queued_seconds >= args.yield_queue_seconds:
                terminate(proc)
                with watch_path.open("a", encoding="utf-8") as watch:
                    watch.write(json.dumps({
                        "at": time.time(),
                        "yielded_to_external_queue": True,
                        "queued_seconds": queued_seconds,
                    }) + "\n")
                return 97
            if low_seconds >= args.pressure_seconds or swap_seconds >= args.pressure_seconds:
                terminate(proc)
                with watch_path.open("a", encoding="utf-8") as watch:
                    watch.write(json.dumps({"at": time.time(), "memory_pressure_trigger": True}) + "\n")
                return 99
        return int(proc.returncode or 0)
    finally:
        terminate(proc)
        out.close()
        err.close()
        final_payload: dict[str, object] = {"captured_at": time.time()}
        try:
            final_payload["health"] = fetch_health(args.base_url, args.api_key, 5)
            final_payload["profile"] = fetch_profile(args.base_url, args.api_key, 5)
        except Exception as exc:
            final_payload["telemetry_error"] = str(exc)
        write_json(run_dir / "endpoint-final.json", final_payload)


if __name__ == "__main__":
    raise SystemExit(main())
