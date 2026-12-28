"""Probe installed sc64deployer against .309's synthetic loopback FAT16 only."""
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from scripts import test_sc64_deployer_sd_pipes as pipes


PARENT = "/T64"
FOLDER = PARENT + "/T64V8.NEW"
NAME = "TB360V8.GGUF"
STAGED = FOLDER + "/" + NAME
FINAL = PARENT + "/" + NAME
NO_FILE = "Could not find the file"
NO_PATH = "Could not find the path"
EXISTS = "Access denied due to prohibited access"


def command(binary, disk, *args, error=None, decline=False):
    with socket.socket() as listener, ThreadPoolExecutor(1) as worker:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(10)
        server = worker.submit(pipes.serve, listener, disk)
        remote = f"127.0.0.1:{listener.getsockname()[1]}"
        result = subprocess.run([binary, "--remote", remote, "sd", *args],
                                input="n\n" if decline else "y\n", text=True,
                                capture_output=True, timeout=20)
        commands = server.result()
    warning, prompt, text = result.stdout.partition("Continue anyways? [y/N] ")
    writes = commands.count(b"S")
    print(*args, f"rc={result.returncode} writes={writes}", result.stderr.strip() or text.strip())
    assert prompt and "powered on" in warning
    if decline:
        assert (result.returncode, result.stderr, text) == (0, "", "SD card access aborted\n")
        assert not set(commands).intersection((b"R", b"s", b"S"))
        return
    assert commands.count(b"R") == 1
    assert bool(writes) == (error is None and args[0] in ("mkdir", "mv", "rm"))
    if error is None:
        assert result.returncode == 0 and not result.stderr
        if args[0] in ("mkdir", "mv", "rm"):
            verb = {"mkdir": "created", "mv": "moved", "rm": "deleted"}[args[0]]
            assert text == f"Successfully {verb} {' to '.join(args[1:])}\n"
    else:
        assert (result.returncode, result.stderr, text) == (1, f"FatFs error: {error}\n", "")
    return text.strip()


def transfer(binary, disk, direction, name, size):
    with patch.object(pipes, "NAME", name):
        pipes.exercise(binary, disk, direction, size)


def main(binary):
    disk = pipes.fresh_disk()
    for operation in (("stat", FINAL), ("mkdir", FOLDER), ("mv", STAGED, FINAL), ("rm", FOLDER)):
        command(binary, disk, *operation, decline=True)
    command(binary, disk, "stat", FINAL, error=NO_PATH)
    command(binary, disk, "mkdir", PARENT)
    directory = command(binary, disk, "stat", PARENT)
    assert directory.startswith("d ---- ") and directory.endswith(" | /T64")
    command(binary, disk, "stat", FINAL, error=NO_FILE)
    command(binary, disk, "stat", "/T64/BAD?.GGUF", error="The path name format is invalid")
    command(binary, bytearray(len(disk)), "stat", FINAL, error="There is no valid FAT volume")

    # A fresh directory isolates the one upload. Stock upload can truncate.
    command(binary, disk, "mkdir", FOLDER)
    command(binary, disk, "mkdir", FOLDER, error=EXISTS)
    command(binary, disk, "mkdir", FOLDER.lower(), error=EXISTS)
    assert not command(binary, disk, "ls", FOLDER)
    transfer(binary, disk, "upload", STAGED, pipes.FULL)
    assert command(binary, disk, "ls", FOLDER).split(" | ")[1:] == [NAME]
    transfer(binary, disk, "download", STAGED, pipes.FULL)
    command(binary, disk, "stat", FINAL, error=NO_FILE)
    command(binary, disk, "mv", STAGED, FINAL)
    command(binary, disk, "stat", STAGED, error=NO_FILE)
    assert not command(binary, disk, "ls", FOLDER)
    command(binary, disk, "rm", FOLDER)
    command(binary, disk, "stat", FOLDER, error=NO_FILE)
    # stat echoes the query name. Check the actual long name with ls.
    assert command(binary, disk, "ls", PARENT).split(" | ")[1:] == [NAME]
    transfer(binary, disk, "download", FINAL, pipes.FULL)

    # Simulate an already-published final object. Even an attempted mv must
    # preserve both files, including when the destination uses the FAT alias.
    command(binary, disk, "mkdir", FOLDER)
    transfer(binary, disk, "upload", STAGED, pipes.SHORT)
    for dest in (FINAL, FINAL.lower(), "/T64/TB360V~1.GGU"):
        assert command(binary, disk, "stat", dest).startswith("f ")
        command(binary, disk, "mv", STAGED, dest, error=EXISTS)
    command(binary, disk, "rm", FOLDER, error=EXISTS + " or directory full")
    transfer(binary, disk, "download", FINAL, pipes.FULL)
    transfer(binary, disk, "download", STAGED, pipes.SHORT)
    print("PASS: long name, isolated upload, empty removal and non-replacing rename")


if __name__ == "__main__":
    if not __debug__ or sys.platform != "darwin" or len(sys.argv) != 2:
        raise SystemExit("usage on macOS: python3 -B -m scripts.test_sc64_sd_rename INSTALLED_DEPLOYER")
    main(sys.argv[1])


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.315
