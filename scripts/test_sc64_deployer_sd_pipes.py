"""Exercise installed macOS sc64deployer against an in-memory FAT16 card."""
import os
import socket
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic


SECTOR = 512
SECTORS = 8192
BUFFER = 0x03FE0000
NAME = "/PIPE.BIN"
CHUNK = bytes(range(256)) * 16
FULL = 160_257
SHORT = 21_137


def fresh_disk():
    disk = bytearray(SECTOR * SECTORS)
    disk[:3] = b"\xeb\x3c\x90"
    disk[3:11] = b"MSDOS5.0"
    struct.pack_into("<HBHBHHBHHHII", disk, 11, SECTOR, 1, 1, 1, 32,
                     SECTORS, 0xF8, 32, 64, 32, 0, 0)
    disk[510:512] = b"\x55\xaa"
    disk[512:516] = b"\xf8\xff\xff\xff"
    return disk


def serve(listener, disk):
    memory = b""
    initialized = False
    commands = []
    connection, _ = listener.accept()
    with connection, connection.makefile("rb") as stream:
        connection.settimeout(10)
        while header := stream.read(17):
            kind, command, address, arg, length = struct.unpack(">IcIII", header)
            assert kind == 1 and length <= 128 * 1024
            data = stream.read(length)
            assert len(data) == length
            commands.append(command)
            if command == b"v":
                reply = b"SCv2"
            elif command == b"V":
                reply = struct.pack(">HHI", 2, 20, 2)
            elif command == b"?":
                reply = bytes(7) + b"\x70"  # Force the independent stdin prompt.
            elif command == b"R":
                reply = b""  # Emulated state reset acknowledgment only.
            elif command == b"i":
                assert arg in (0, 1, 2)
                if arg != 2:
                    initialized = arg == 1
                reply = struct.pack(">II", 0, 5 | (2 if initialized else 0))
            elif command == b"M":
                assert address == BUFFER and arg == len(data)
                memory = data
                reply = b""
            elif command == b"m":
                assert address == BUFFER and arg == len(memory)
                reply = memory
            elif command in (b"s", b"S"):
                assert initialized and address == BUFFER
                sector, = struct.unpack(">I", data)
                assert sector + arg <= SECTORS
                start, end = sector * SECTOR, (sector + arg) * SECTOR
                if command == b"s":
                    memory = disk[start:end]
                else:
                    assert len(memory) == end - start
                    disk[start:end] = memory
                reply = bytes(4)
            else:
                raise AssertionError(f"unexpected command {command!r}")
            connection.sendall(struct.pack(">IcBI", 2, command, 0, len(reply)) + reply)
    return commands


def feed(fd, size):
    with os.fdopen(fd, "wb", buffering=0) as pipe:
        while size:
            block = memoryview(CHUNK)[:size]
            while block:
                sent = pipe.write(block)
                size -= sent
                block = block[sent:]


def verify(fd, size):
    received = 0
    with os.fdopen(fd, "rb", buffering=0) as pipe:
        while block := pipe.read(len(CHUNK)):
            offset = received % len(CHUNK)
            assert block == (CHUNK + CHUNK)[offset:offset + len(block)]
            received += len(block)
    assert received == size, (received, size)
    return received


def exercise(binary, disk, direction, size):
    read_fd, write_fd = os.pipe()
    upload = direction == "upload"
    child_fd, worker_fd = (read_fd, write_fd) if upload else (write_fd, read_fd)
    with socket.socket() as listener, ThreadPoolExecutor(2) as workers:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(10)
        remote = f"127.0.0.1:{listener.getsockname()[1]}"
        server = workers.submit(serve, listener, disk)
        descriptor = f"/dev/fd/{child_fd}"
        paths = [descriptor, NAME] if upload else [NAME, descriptor]
        start = monotonic()
        try:
            process = subprocess.Popen(
                [binary, "--remote", remote, "sd", direction, *paths],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                pass_fds=(child_fd,),
            )
        except BaseException:
            os.close(worker_fd)
            raise
        finally:
            os.close(child_fd)
        transfer = workers.submit(feed if upload else verify, worker_fd, size)
        with process:
            try:
                out, err = process.communicate(b"y\n", timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
        elapsed = monotonic() - start
        commands = server.result()
        assert process.returncode == 0, (process.returncode, out, err, commands)
        assert b"Continue anyways?" in out and b"done" in out, out
        transfer.result()
        assert b"R" in commands and (b"S" in commands) == upload, commands
        print(f"{direction}: {size} B, rc=0, {elapsed:.3f} s, "
              f"{len(commands)} loopback commands", flush=True)


def main():
    if sys.platform != "darwin" or len(sys.argv) != 2:
        raise SystemExit("usage on macOS: test_sc64_deployer_sd_pipes.py INSTALLED_DEPLOYER")
    for label, size in (("complete", FULL), ("early EOF", SHORT)):
        print(f"{label}: expected artifact {FULL} B, producer emits {size} B")
        disk = fresh_disk()
        exercise(sys.argv[1], disk, "upload", size)
        exercise(sys.argv[1], disk, "download", size)


if __name__ == "__main__":
    main()
