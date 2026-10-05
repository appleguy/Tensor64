#!/usr/bin/env python3
"""Direct SummerCart64 AUX control-plane probe for Tensor64 physical N64 runs.

Uses only Python's standard library on macOS. This separates two questions:
whether the SC64 USB command channel is alive, and whether the N64 guest is
actually servicing SC64 AUX messages.

Tensor64 ROMs with interrupt-driven AUX rescue may abort an in-flight PI DMA
when an AUX interrupt arrives. Therefore ping, halt, and reboot are debug or
recovery operations and MUST NOT be sent during timed measurements.
"""

from __future__ import annotations

import argparse
import array
import fcntl
import glob
import os
import select
import struct
import subprocess
import sys
import termios
import time

BAUD = termios.B115200
AUX_PING = 0xFF000000
AUX_HALT = 0xFF000001
AUX_REBOOT = 0xFF000002
AUX_NAMES = {
    AUX_PING: "PING",
    AUX_HALT: "HALT",
    AUX_REBOOT: "REBOOT",
}


class SC64Error(RuntimeError):
    pass


class SC64Serial:
    def __init__(self, path: str, timeout: float):
        self.path = path
        self.timeout = timeout
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        self._configure()

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "SC64Serial":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _configure(self) -> None:
        attrs = termios.tcgetattr(self.fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CLOCAL | termios.CREAD | termios.CS8
        attrs[3] = 0
        attrs[4] = BAUD
        attrs[5] = BAUD
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)

    def _modem_bits(self) -> int:
        bits = array.array("i", [0])
        fcntl.ioctl(self.fd, termios.TIOCMGET, bits, True)
        return int(bits[0])

    def _set_dtr(self, enabled: bool) -> None:
        bits = array.array("i", [termios.TIOCM_DTR])
        request = termios.TIOCMBIS if enabled else termios.TIOCMBIC
        fcntl.ioctl(self.fd, request, bits, True)

    def resync(self, timeout: float = 2.0) -> None:
        """Perform SC64's documented DTR/DSR USB framing reset."""
        deadline = time.monotonic() + timeout
        self._set_dtr(True)
        while not (self._modem_bits() & termios.TIOCM_DSR):
            if time.monotonic() >= deadline:
                raise SC64Error("timed out waiting for DSR high during link resync")
            time.sleep(0.001)
        termios.tcflush(self.fd, termios.TCIOFLUSH)

        self._set_dtr(False)
        while self._modem_bits() & termios.TIOCM_DSR:
            if time.monotonic() >= deadline:
                raise SC64Error("timed out waiting for DSR low during link resync")
            time.sleep(0.001)

    def _write_all(self, data: bytes) -> None:
        view = memoryview(data)
        deadline = time.monotonic() + self.timeout
        while view:
            try:
                count = os.write(self.fd, view)
                view = view[count:]
            except BlockingIOError:
                pass
            if view:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SC64Error("serial write timed out")
                select.select([], [self.fd], [], remaining)

    def _read_exact(self, count: int, deadline: float) -> bytes:
        out = bytearray()
        while len(out) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"serial read timed out ({len(out)}/{count} bytes)")
            readable, _, _ = select.select([self.fd], [], [], remaining)
            if not readable:
                continue
            try:
                chunk = os.read(self.fd, count - len(out))
            except BlockingIOError:
                continue
            if chunk:
                out.extend(chunk)
        return bytes(out)

    def frame(self, deadline: float) -> tuple[bytes, bytes, bytes]:
        header = self._read_exact(8, deadline)
        ident = header[:3]
        command = header[3:4]
        length = struct.unpack(">I", header[4:8])[0]
        if length > 64 * 1024 * 1024:
            raise SC64Error(f"implausible frame length {length}; link is desynchronized")
        body = self._read_exact(length, deadline) if length else b""
        return ident, command, body

    def aux(self, value: int) -> dict[str, object]:
        """Send AUX_WRITE and wait for command completion plus the N64 echo."""
        termios.tcflush(self.fd, termios.TCIFLUSH)
        started = time.monotonic()
        self._write_all(b"CMDX" + struct.pack(">II", value, 0))
        deadline = started + self.timeout
        command_complete = False
        echo: int | None = None
        frames: list[str] = []

        while time.monotonic() < deadline:
            try:
                ident, command, body = self.frame(deadline)
            except TimeoutError:
                break
            frames.append(
                f"{ident.decode('ascii', 'replace')}/"
                f"{command.decode('ascii', 'replace')}:{len(body)}"
            )
            if ident == b"ERR" and command == b"X":
                raise SC64Error(f"SC64 rejected AUX_WRITE: {body.hex()}")
            if ident == b"CMP" and command == b"X":
                command_complete = True
                continue
            if ident == b"PKT" and command == b"X" and len(body) >= 4:
                echo = struct.unpack(">I", body[:4])[0]
                if echo == value and command_complete:
                    break

        return {
            "command_complete": command_complete,
            "echo": echo,
            "elapsed_ms": (time.monotonic() - started) * 1000.0,
            "frames": frames,
        }


def candidate_ports() -> list[str]:
    ports = sorted(glob.glob("/dev/cu.usbserial-SC64*"))
    if not ports:
        ports = sorted(glob.glob("/dev/cu.usbserial-*"))
    return ports


def holders(port: str) -> str:
    cp = subprocess.run(
        ["lsof", "-n", "-P", port],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    lines = cp.stdout.strip().splitlines()
    return "\n".join(lines[1:]) if len(lines) > 1 else ""


def choose_port(requested: str | None) -> str:
    if requested:
        return requested
    ports = candidate_ports()
    if not ports:
        raise SC64Error("no SC64 serial port found")
    if len(ports) > 1:
        raise SC64Error("multiple candidate serial ports: " + ", ".join(ports))
    return ports[0]


def print_result(value: int, result: dict[str, object]) -> int:
    name = AUX_NAMES.get(value, f"0x{value:08x}")
    complete = bool(result["command_complete"])
    echo = result["echo"]
    print(f"SC64_USB={'alive' if complete else 'no-command-completion'}")
    if echo is None:
        print("N64_AUX=no-echo")
    else:
        print(f"N64_AUX={'alive' if echo == value else 'unexpected-echo'}")
        print(f"AUX_ECHO=0x{int(echo):08x}")
    print(f"AUX_COMMAND={name}")
    print(f"ELAPSED_MS={float(result['elapsed_ms']):.1f}")
    frames = result["frames"]
    if frames:
        print("FRAMES=" + ",".join(str(x) for x in frames))
    return 0 if complete and echo == value else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "diagnose", "ping", "halt", "reboot"))
    parser.add_argument("--port")
    parser.add_argument("--timeout", type=float, default=1.5)
    parser.add_argument(
        "--no-resync",
        action="store_true",
        help="skip DTR/DSR framing resynchronization",
    )
    args = parser.parse_args()

    try:
        port = choose_port(args.port)
        print(f"PORT={port}")
        held = holders(port)
        if held:
            print("PORT_HOLDER:")
            print(held)
            if args.command != "status":
                raise SC64Error(
                    "serial port is already open; stop the holder before AUX control"
                )

        if args.command == "status":
            print("SC64_SERIAL=present")
            print(f"PORT_STATE={'busy' if held else 'free'}")
            return 0

        value = {
            "diagnose": AUX_PING,
            "ping": AUX_PING,
            "halt": AUX_HALT,
            "reboot": AUX_REBOOT,
        }[args.command]

        if args.command in {"halt", "reboot"}:
            print(f"WARNING={args.command} changes N64 execution state")

        with SC64Serial(port, args.timeout) as link:
            if not args.no_resync:
                link.resync()
            result = link.aux(value)
            rc = print_result(value, result)
            if args.command == "diagnose":
                complete = bool(result["command_complete"])
                echo = result["echo"]
                if complete and echo == AUX_PING:
                    print("RESET_SIGNAL=warm-reboot-available")
                    print("RECOVERY_ACTION=use AUX reboot; physical reset is not required")
                elif complete:
                    print("RESET_SIGNAL=physical-reset-required")
                    print("RECOVERY_ACTION=SC64 USB is alive but the N64 guest did not answer AUX")
                else:
                    print("RESET_SIGNAL=host-link-fault")
                    print("RECOVERY_ACTION=repair SC64 USB/serial access before judging N64 state")
            return rc
    except (OSError, SC64Error) as exc:
        print(f"ERROR={exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
