"""Bounded native V8 stream and the create-new, verified-readback protocol.

The caller owns the operator session, binary pin and transport. There is no
device discovery, command-line write action, replacement or deletion here.
The producer and receiver can run on different hosts. Neither needs a local
image. The final source block is released only on a successful exporter exit.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import os
import re
import struct
import subprocess
from time import monotonic


BLOCK = 128 * 1024
DIRECTORY = "/T64"
TARGET = DIRECTORY + "/TB360V8.GGUF"
PROMPT = b"Continue anyways? [y/N] "


@dataclass(frozen=True)
class Image:
    size: int
    zhash: str
    header: bytes


NATIVE = Image(239_386_336, "443144f66687c37b1ca8efe9a84718955bebccbe8b55a51cf8198251118e80b9",
               struct.pack("<4sIQQ", b"GGUF", 3, 122, 37))


class StreamError(RuntimeError):
    """Stop the session. A failed write may have left a short or complete file."""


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


def _pump(source, image, sink=None, finish=None, *, first=None):
    """Withhold one block until length, EOF, zhash and any producer exit agree."""
    count = 0
    if image.size < len(image.header) or image.size <= 0:
        raise StreamError("invalid image length")
    with subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as h:
        try:
            while count < image.size:
                want = min(BLOCK, image.size-count)
                data = first if not count and first is not None else _block(source, want)
                if len(data) != want:
                    count += len(data)
                    raise StreamError(f"early EOF at {count} of {image.size}")
                if not count and not data.startswith(image.header):
                    raise StreamError("wrong native header")
                h.stdin.write(data)
                count += len(data)
                if count == image.size:
                    break
                if sink is not None:
                    _write(sink, data)
            if source.read(1):
                raise StreamError("extra bytes after expected end")
        finally:
            h.stdin.close()
        digest = h.stdout.read().split()
        if h.wait() or not digest or digest[0] != image.zhash.encode("ascii"):
            raise StreamError("zhash failed or digest differs")
        if finish is not None:
            rc = finish()
            if rc != 0:
                raise StreamError(f"producer exit {rc}")
        if sink is not None:
            _write(sink, data)
            sink.flush()
    return {"bytes": count, "zhash": image.zhash}


def send_export(producer, stream, image=NATIVE):
    """The operator passes a Popen with stdout=PIPE and a binary output stream.

    Producer diagnostics stay on stderr. On failure close the outgoing stream
    so the receiver can report a short input, even if the producer wrote all
    the expected bytes before failing.
    """
    with stream, producer.stdout:
        return _pump(producer.stdout, image, stream, producer.wait)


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
    def __init__(self, command, *, answer):
        self.command = command
        self.answer = answer

    def stat(self, path, expected, *, absent=False):
        p = subprocess.run([*self.command(), "stat", path], input=self.answer,
                           capture_output=True, check=False)
        _require(p.returncode, p.stdout, p.stderr, expected, absent=absent)

    @contextmanager
    def pipe(self, direction, size):
        upload = direction == "upload-new"
        if not upload and direction != "download":
            raise ValueError("unsupported operation")
        args = self.command()
        r, w = os.pipe()
        child, local = (r, w) if upload else (w, r)
        descriptor = f"/dev/fd/{child}"
        paths = [descriptor, TARGET] if upload else [TARGET, descriptor]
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
                    yield stream
                except (StreamError, OSError) as exc:
                    transfer_error = exc
                    raise
                finally:
                    # The child checks for EOF, even after the final expected byte.
                    stream.close()
                    out = p.stdout.read()
                    err = p.stderr.read()
                    rc = p.wait()
                    verb = "created" if upload else "downloaded"
                    try:
                        _require(rc, out, err, f"{verb} bytes={size}\n".encode())
                    except StreamError as helper_error:
                        if transfer_error is None:
                            raise
                        # A withheld tail normally causes a second failure.
                        # Keep both the actual cause and the operator response.
                        raise StreamError(f"{transfer_error} / {helper_error}") from transfer_error

    def receive(self, source, image=NATIVE):
        """Write one new image. Verification here covers content, not allocation."""
        begin = monotonic()
        self.stat(DIRECTORY, rb"present kind=dir bytes=[0-9]+\n")
        self.stat(TARGET, None, absent=True)
        first = _block(source, min(BLOCK, image.size))
        if len(first) != min(BLOCK, image.size) or not first.startswith(image.header):
            raise StreamError("no valid native first block, create skipped")
        ready = monotonic()
        with self.pipe("upload-new", image.size) as output:
            sent = _pump(source, image, output, first=first)
        uploaded = monotonic()
        # The dedicated download supports prefix reads. Require exact size first.
        self.stat(TARGET, f"present kind=file bytes={image.size}\n".encode())
        with self.pipe("download", image.size) as reader:
            checked = _pump(reader, image)
        end = monotonic()
        return {"target": TARGET, "uploaded": sent, "readback": checked,
                "precheck_s": ready-begin, "upload_s": uploaded-ready, "verify_s": end-uploaded}


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.310
