#!/usr/bin/env python3
"""Minimal SummerCart64 AUX control for Tensor64 physical experiments.

Uses the documented SC64 serial protocol directly:
  CMDX + big-endian arg0(data) + big-endian arg1(0)

The N64-side handler echoes AUX messages back as a PKTX asynchronous packet.
No third-party Python packages are required.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import os
import select
import struct
import sys
import termios
import time
import tty

from sc64_lock import SC64LockError, acquire_sc64_lock, release_sc64_lock, verify_delegated_lock
import sc64_hold

BAUD = termios.B115200
ARM = 0x54364152  # "T6AR", Tensor64 RI-probe arm.
REBOOT = 0x54365242  # "T6RB", Tensor64 delayed warm reboot.
PING = 0xFF000000
HALT = 0xFF000001
SC64_REBOOT = 0xFF000002


def find_port(explicit: str | None) -> str:
    if explicit:
        return explicit
    ports = sorted(glob.glob("/dev/cu.usbserial-SC64*"))
    if len(ports) != 1:
        raise SystemExit(f"expected exactly one SC64 serial port, found: {ports}")
    return ports[0]


def configure(fd: int) -> None:
    tty.setraw(fd)
    attrs = termios.tcgetattr(fd)
    attrs[4] = BAUD
    attrs[5] = BAUD
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    termios.tcflush(fd, termios.TCIOFLUSH)


def modem_bits(fd: int) -> int:
    value = bytearray(struct.pack("I", 0))
    fcntl.ioctl(fd, termios.TIOCMGET, value, True)
    return struct.unpack("I", value)[0]


def wait_dsr(fd: int, expected: bool, timeout: float = 0.5) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = bool(modem_bits(fd) & termios.TIOCM_DSR)
        if state == expected:
            return
        time.sleep(0.005)
    raise TimeoutError(f"SC64 DSR did not become {int(expected)}")


def set_dtr(fd: int, enabled: bool) -> None:
    bit = struct.pack("I", termios.TIOCM_DTR)
    fcntl.ioctl(fd, termios.TIOCMBIS if enabled else termios.TIOCMBIC, bit)


def reset_link(fd: int) -> None:
    # SC64 framing reset: DTR high -> DSR high -> purge -> DTR low -> DSR low.
    set_dtr(fd, True)
    wait_dsr(fd, True)
    termios.tcflush(fd, termios.TCIOFLUSH)
    set_dtr(fd, False)
    wait_dsr(fd, False)


def send_command(fd: int, code: int, arg0: int = 0, arg1: int = 0) -> None:
    os.write(fd, b"CMD" + bytes((code,)) + struct.pack(">II", arg0, arg1))


def send_aux(fd: int, value: int) -> None:
    send_command(fd, ord("X"), value & 0xFFFFFFFF, 0)


def packets(fd: int, deadline: float):
    buf = bytearray()
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], min(0.05, deadline-time.monotonic()))
        if not ready:
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            continue
        buf += chunk
        while True:
            # Resynchronize on protocol identifiers.
            starts = [i for tag in (b"CMP", b"ERR", b"PKT")
                      if (i := buf.find(tag)) >= 0]
            if not starts:
                if len(buf) > 2:
                    del buf[:-2]
                break
            start = min(starts)
            if start:
                del buf[:start]
            if len(buf) < 8:
                break
            ident = bytes(buf[:3])
            code = buf[3]
            length = struct.unpack(">I", buf[4:8])[0]
            if length > 16 * 1024 * 1024:
                del buf[0]
                continue
            total = 8 + length
            if len(buf) < total:
                break
            data = bytes(buf[8:total])
            del buf[:total]
            yield ident, code, data


def command_value(name: str) -> int:
    return {
        "arm": ARM,
        "ping": PING,
        "halt": HALT,
        "reboot": SC64_REBOOT,
        "sc64-reboot": SC64_REBOOT,
        "t6rb": REBOOT,
    }[name]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("identify", "arm", "ping", "halt", "reboot", "sc64-reboot", "t6rb"))
    ap.add_argument("--port")
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--no-reset-link", action="store_true")
    ap.add_argument("--no-lock", action="store_true", help="Bypass exclusive lock if already held by caller (does not bypass hold admission)")
    ap.add_argument("--trace", action="store_true",
                    help="Print every SC64 packet seen after the AUX send to stderr (diagnostics)")
    args = ap.parse_args()

    lock = None
    admission = None
    if not args.no_lock and os.environ.get("T64_SC64_LOCK_HELD") != "1":
        try:
            lock = acquire_sc64_lock(f"aux-{args.command}")
        except SC64LockError as exc:
            print(f"sc64_aux_control: {exc}", file=sys.stderr)
            return 2
    else:
        # Neither the flag nor environment marker proves exclusive ownership.
        # A direct parent must pass its actual held flock descriptor.
        try:
            verify_delegated_lock()
        except SC64LockError as exc:
            print(f"sc64_aux_control: {exc}", file=sys.stderr)
            return 2
        # Reuse the parent's admission flock when it passes one, so a waiting
        # transition does not prevent teardown of this already-admitted session.
        # A parent that predates the admission guard passes only the lock
        # descriptor; the hold was already checked in that parent.
        hold_fd_env = os.environ.get('T64_SC64_HOLD_FD')
        if hold_fd_env is not None:
            try:
                hold_fd = int(hold_fd_env)
                admission = sc64_hold.delegated_admission(hold_fd)
                admission.__enter__()
            except (KeyError, ValueError, AttributeError, sc64_hold.SC64HoldError) as exc:
                print(f"sc64_aux_control: {exc}", file=sys.stderr)
                return 2

    try:
        port = find_port(args.port)
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            configure(fd)
            if not args.no_reset_link:
                reset_link(fd)
            deadline = time.monotonic() + args.timeout
            if args.command == "identify":
                send_command(fd, ord("v"))
                for ident, code, data in packets(fd, deadline):
                    if ident == b"CMP" and code == ord("v") and data == b"SCv2":
                        print(f"SC64 identify: {data.decode()}")
                        return 0
                raise SystemExit("SC64 identify: no valid response")

            value = command_value(args.command)
            t_send = time.monotonic()
            send_aux(fd, value)
            for ident, code, data in packets(fd, deadline):
                if args.trace:
                    print(f"trace t={time.monotonic() - t_send:.4f} {ident.decode(errors='replace')} "
                          f"{chr(code)} len={len(data)} data={data[:8].hex()}", file=sys.stderr)
                if ident == b"PKT" and code == ord("X") and len(data) == 4:
                    echoed = struct.unpack(">I", data)[0]
                    if echoed == value:
                        print(f"SC64 AUX {args.command}: acknowledged 0x{value:08x}")
                        return 0
            raise SystemExit(
                f"SC64 AUX {args.command}: no matching N64 acknowledgement "
                f"within {args.timeout:.1f}s")
        finally:
            os.close(fd)
    finally:
        if lock is not None:
            release_sc64_lock(lock)
        if admission is not None:
            admission.__exit__(None, None, None)


if __name__ == "__main__":
    raise SystemExit(main())
