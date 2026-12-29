"""Bounded native V8 stream and the create-new, verified-readback protocol.

The caller owns the operator session, binary pin and transport. There is no
device discovery, command-line write action, replacement or deletion here.
The producer and receiver can run on different hosts. Neither needs a local
image. The final source block is released only on a successful exporter exit.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import os
import re
import select
import struct
import subprocess
import sys
from time import monotonic


BLOCK = 128 * 1024
DIRECTORY = "/T64"
TARGET = DIRECTORY + "/TB360V8.GGUF"
PROMPT = b"Continue anyways? [y/N] "
READY = "T64-V8-READY"
TRANSFER_SECONDS = 1800
HAND_BACK_SECONDS = 10


@dataclass(frozen=True)
class Image:
    size: int
    zhash: str
    header: bytes


NATIVE = Image(239_386_336, "443144f66687c37b1ca8efe9a84718955bebccbe8b55a51cf8198251118e80b9",
               struct.pack("<4sIQQ", b"GGUF", 3, 122, 37))


class StreamError(RuntimeError):
    """Stop the session. A failed write may have left a short or complete file."""


def _remaining(deadline):
    if deadline is None:
        return None
    left = deadline - monotonic()
    if left <= 0:
        raise StreamError("stream deadline exceeded")
    return left


class _TimedPipe:
    """A raw POSIX pipe. One deadline spans every short read and write."""
    def __init__(self, stream, deadline):
        self.fd = stream.fileno()
        self.deadline = deadline

    def __enter__(self):
        self.blocking = os.get_blocking(self.fd)
        os.set_blocking(self.fd, False)
        return self

    def __exit__(self, *exc):
        os.set_blocking(self.fd, self.blocking)

    def _io(self, reading, value):
        inputs, outputs = ([self.fd], []) if reading else ([], [self.fd])
        while True:
            r, w, _ = select.select(inputs, outputs, [], _remaining(self.deadline))
            if not (r or w):
                raise StreamError("stream deadline exceeded")
            try:
                return os.read(self.fd, value) if reading else os.write(self.fd, value)
            except BlockingIOError:
                continue

    def read(self, size):
        return self._io(True, size)

    def write(self, block):
        return self._io(False, block)

    def flush(self):
        pass  # All transfers use the raw descriptor.


def _timed(stream, deadline):
    return _TimedPipe(stream, deadline) if deadline is not None else nullcontext(stream)


def _complete(child, timeout):
    """Collect the small status streams. An unconfirmed handback is a failure."""
    try:
        return child.communicate(timeout=timeout)
    except BaseException as exc:
        if child.poll() is None:
            child.kill()
        child.communicate()
        if isinstance(exc, subprocess.TimeoutExpired):
            raise StreamError("child timed out, handback unconfirmed") from exc
        raise


def _write(stream, block):
    remaining = memoryview(block)
    while remaining:
        n = stream.write(remaining)
        if not n:
            raise StreamError("stream refused a write")
        remaining = remaining[n:]


def _block(stream, size):
    # Pipes can split reads anywhere, even inside the GGUF header.
    block = bytearray()
    while len(block) < size:
        data = stream.read(size - len(block))
        if not data:
            break
        block.extend(data)
    return block


def _pump(source, image, sink=None, finish=None, *, first=None, deadline=None):
    """Withhold one block until length, EOF, zhash and any producer exit agree."""
    count = 0
    if image.size < len(image.header) or image.size <= 0:
        raise StreamError("invalid image length")
    _remaining(deadline)
    with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          bufsize=0) as h:
        try:
            with _timed(h.stdin, deadline) as hasher:
                while count < image.size:
                    want = min(BLOCK, image.size-count)
                    data = first if not count and first is not None else _block(source, want)
                    if len(data) != want:
                        count += len(data)
                        raise StreamError(f"early EOF at {count} of {image.size}")
                    if not count and not data.startswith(image.header):
                        raise StreamError("wrong native header")
                    _write(hasher, data)
                    count += len(data)
                    if count == image.size:
                        break
                    if sink is not None:
                        _write(sink, data)
                if source.read(1):
                    raise StreamError("extra bytes after expected end")
        finally:
            h.stdin.close()
            h.stdin = None
            digest = _complete(h, HAND_BACK_SECONDS)[0].split()
        if h.returncode or not digest or digest[0] != image.zhash.encode("ascii"):
            raise StreamError("zhash failed or digest differs")
        if finish is not None:
            rc = finish()
            if rc != 0:
                raise StreamError(f"producer exit {rc}")
        if sink is not None:
            _remaining(deadline)
            _write(sink, data)
            sink.flush()
    return {"bytes": count, "zhash": image.zhash}


def send_export(producer, stream, image=NATIVE, *, deadline=None):
    """The operator passes a Popen with stdout=PIPE and a binary output stream.

    Producer diagnostics stay on stderr. On failure close the outgoing stream
    so the receiver can report a short input, even if the producer wrote all
    the expected bytes before failing.
    """
    def finish():
        return producer.wait(timeout=_remaining(deadline))

    try:
        with stream, producer.stdout:
            with _timed(producer.stdout, deadline) as src, _timed(stream, deadline) as dst:
                return _pump(src, image, dst, finish, deadline=deadline)
    except BaseException:
        if producer.poll() is None:
            producer.kill()
        producer.wait()
        raise


def _require(rc, out, err, expected, *, absent=False):
    if out.startswith(PROMPT):
        out = out[len(PROMPT):]
    if absent and (rc, out, err) == (3, b"", b"stat: FR_NO_FILE (4)\n"):
        return
    if not absent and rc == 0 and not err and re.fullmatch(expected, out):
        return
    why = (err or out)[:180].decode("ascii", errors="replace").strip()
    raise StreamError(f"unexpected create-new reply (exit {rc}): {why}")


class NewFile:
    """Interface to the dedicated FatFs entry. No stock upload is supported.

    command() supplies the pinned executable and connection arguments inside
    the operator's active session, or a fresh loopback server per test call.
    """
    def __init__(self, command, *, answer, deadline=None, target=TARGET):
        self.command = command
        self.answer = answer
        self.deadline = deadline
        self.target = target

    def stat(self, path, expected, *, absent=False):
        p = subprocess.run([*self.command(), "stat", path], input=self.answer,
                           capture_output=True, check=False, timeout=_remaining(self.deadline))
        _require(p.returncode, p.stdout, p.stderr, expected, absent=absent)

    @contextmanager
    def pipe(self, direction, size):
        upload = direction == "upload-new"
        if not upload and direction != "download":
            raise ValueError("unsupported operation")
        args = self.command()
        _remaining(self.deadline)
        r, w = os.pipe()
        child, local = (r, w) if upload else (w, r)
        descriptor = f"/dev/fd/{child}"
        paths = [descriptor, self.target] if upload else [self.target, descriptor]
        with os.fdopen(local, "wb" if upload else "rb", buffering=0) as stream:
            try:
                p = subprocess.Popen([*args, direction, *paths, str(size)], pass_fds=(child,),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
            finally:
                os.close(child)
            with p:
                transfer_error = None
                try:
                    p.stdin.write(self.answer)
                    p.stdin.close()
                    p.stdin = None
                    with _timed(stream, self.deadline) as port:
                        yield port
                except (StreamError, OSError) as exc:
                    transfer_error = exc
                    raise
                finally:
                    # The child checks for EOF, even after the final expected byte.
                    stream.close()
                    out, err = _complete(p, HAND_BACK_SECONDS)
                    rc = p.returncode
                    verb = "created" if upload else "downloaded"
                    try:
                        _require(rc, out, err, f"{verb} bytes={size}\n".encode())
                    except StreamError as helper_error:
                        if transfer_error is None:
                            raise
                        # A withheld tail normally causes a second failure.
                        # Keep both the actual cause and the operator response.
                        raise StreamError(f"{transfer_error} / {helper_error}") from transfer_error

    def receive(self, source, image=NATIVE, *, ready=None):
        """Write one new image. Verification here covers content, not allocation."""
        begin = monotonic()
        self.stat(DIRECTORY, rb"present kind=dir bytes=[0-9]+\n")
        self.stat(self.target, None, absent=True)
        with _timed(source, self.deadline) as incoming:
            _remaining(self.deadline)
            if ready is not None:
                ready()
            first = _block(incoming, min(BLOCK, image.size))
            if len(first) != min(BLOCK, image.size) or not first.startswith(image.header):
                raise StreamError("no valid native first block, create skipped")
            checked_at = monotonic()
            with self.pipe("upload-new", image.size) as output:
                sent = _pump(incoming, image, output, first=first, deadline=self.deadline)
        uploaded = monotonic()
        # The dedicated download supports prefix reads. Require exact size first.
        self.stat(self.target, f"present kind=file bytes={image.size}\n".encode())
        with self.pipe("download", image.size) as reader:
            checked = _pump(reader, image, deadline=self.deadline)
        end = monotonic()
        _remaining(self.deadline)
        return {"target": self.target, "uploaded": sent, "readback": checked,
                "precheck_s": checked_at-begin, "upload_s": uploaded-checked_at,
                "verify_s": end-uploaded}


def operator_bridge(argv_prefix, inventory_receipt_path):
    """Callback inside the HW operator's verified, exclusive inventory session.

    The parent checks the inventory receipt, port and executable identity,
    owns both idle transitions, and keeps the device locked through handback.
    It must preserve the raw stdin pipe for this function. The two read-only
    stat operations finish before the publisher receives the readiness line.
    """
    if len(argv_prefix) != 3 or argv_prefix[1] != "--port" or not inventory_receipt_path.is_file():
        raise StreamError("missing operator handoff")
    args = list(argv_prefix)
    receiver = NewFile(lambda: args, answer=b"y\n", deadline=monotonic()+TRANSFER_SECONDS)
    return receiver.receive(sys.stdin.buffer, ready=lambda: print(READY, flush=True))


def exchange(receiver, program, launch_publisher, image=NATIVE, *,
             start_seconds=480, stream_seconds=TRANSFER_SECONDS, return_seconds=720):
    """Run the two pipes from an operator's caller, with no direct device I/O.

    The receiver reads a fixed-size source frame first. Its verified session
    must send READY before the publisher is launched. The operator verifies
    the file after publisher EOF, within the same transfer deadline. Reserve
    return_seconds for the subsequent inventory, idle and final JSON.
    """
    started = monotonic()
    end = started
    try:
        with _timed(receiver.stdin, started + start_seconds) as tx:
            _write(tx, program)
        with _timed(receiver.stdout, started + start_seconds) as rx:
            marker = (READY + "\n").encode()
            if _block(rx, len(marker)) != marker:
                raise StreamError("operator did not report readiness")
        end = monotonic() + stream_seconds
        producer = launch_publisher()
        sent = send_export(producer, receiver.stdin, image, deadline=end)
    finally:
        if not receiver.stdin.closed:
            receiver.stdin.close()
        receiver.stdin = None
        # Even a producer failure can leave a partial file. Let the operator
        # record its state, without a second attempt or an implicit reset.
        # The last byte in the upload pipe does not finish the Mac's
        # readback. Give it the unspent budget without restarting the clock.
        out, _ = _complete(receiver, max(0, end - monotonic()) + return_seconds)
    if receiver.returncode:
        raise StreamError(f"operator session exit {receiver.returncode}, inspect the manifest")
    try:
        report = json.loads(out)
        if (report["status"] != "complete" or report["board"] != "verified-idle"
                or report["media"] != "content-and-extent-verified" or report["target"] != TARGET
                or report["bridge"]["uploaded"] != sent or report["bridge"]["readback"] != sent
                or report["extent"]["sectors"] != (image.size+511)//512):
            raise StreamError("operator handback or file mismatch")
    except (KeyError, TypeError, ValueError) as err:
        raise StreamError("operator did not return a complete placement receipt") from err
    return {"publisher": sent, "operator": report, "elapsed_s": monotonic()-started}


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.310 / .330
