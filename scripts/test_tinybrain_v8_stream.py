"""TinyBrain create-new tests use synthetic bytes only and no physical route."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import json
import os
import socket
import struct
import subprocess
import sys
from time import monotonic
import unittest
from unittest import mock

from scripts import test_sc64_deployer_sd_pipes as fat16
from scripts import tinybrain_v8_stream as v8


def fake_image(size=160257):
    payload = v8.NATIVE.header + (bytes(range(256))*((size+255)//256))[:size-len(v8.NATIVE.header)]
    digest = subprocess.check_output(["zhash", "-"], input=payload).split()[0].decode()
    return v8.Image(len(payload), digest, v8.NATIVE.header), payload


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image, cls.payload = fake_image()

    def test_publisher(self):
        target = io.BytesIO()
        result = v8._pump(io.BytesIO(self.payload), self.image, target, lambda: 0)
        self.assertEqual(result, dict(bytes=len(self.payload), zhash=self.image.zhash))
        self.assertEqual(target.getvalue(), self.payload)

    def test_accept_short_system_reads_and_writes(self):
        class Fragment(io.BytesIO):
            def read(self, n):
                return super().read(min(997, n))

            def write(self, b):
                return super().write(b[:131])
        target = Fragment()
        v8._pump(Fragment(self.payload), self.image, target, lambda: 0)
        self.assertEqual(target.getvalue(), self.payload)

    def test_holds_back_last_block(self):
        for data, rc in ((self.payload, 5), (self.payload[:-1], 0),
                         (self.payload+b"x", 0), (self.payload[:-2]+b"xy", 0),
                         (b"V8S1"+self.payload[4:], 0), (b"", 0)):
            with self.subTest(length=len(data), rc=rc):
                target = io.BytesIO()
                with self.assertRaises(v8.StreamError):
                    v8._pump(io.BytesIO(data), self.image, target, lambda: rc)
                self.assertLess(len(target.getvalue()), self.image.size)

    def test_failed_process_after_complete_write(self):
        script = ("import sys; data=sys.stdin.buffer.read(); "
                  "sys.stdout.buffer.write(data); sys.stdout.buffer.flush(); sys.exit(6)")
        # Use one small block. No byte can be submitted before the exit.
        image, data = fake_image(4096)
        r, w = os.pipe()
        with subprocess.Popen([sys.executable, "-B", "-c", script], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as producer, os.fdopen(r, "rb") as reader:
            producer.stdin.write(data)
            producer.stdin.close()
            with self.assertRaisesRegex(v8.StreamError, "producer exit 6"):
                v8.send_export(producer, os.fdopen(w, "wb"), image)
            self.assertEqual(reader.read(), b"")

    def test_only_no_file_means_absent(self):
        missing = b"stat: FR_NO_FILE (4)\n"
        for prefix in (b"", v8.PROMPT):
            v8._require(3, prefix, missing, None, absent=True)
        for rc, out, err in ((3, b"", b"create: FR_EXIST (8)\n"),
                             (3, b"", missing+b"error\n"),
                             (1, b"", b"stat: FRESULT=5\n"),
                             (1, b"", b"stat: FRESULT=13\n"),
                             (1, b"", missing),
                             (0, b"present kind=file bytes=42\n", b""),
                             (0, b"SD card access aborted\n", b""),
                             (1, b"", b"SD DEINIT: failed\n")):
            with self.assertRaises(v8.StreamError):
                v8._require(rc, out, err, None, absent=True)

    def test_errors_even_after_right_output(self):
        for rc, err in ((1, b""), (0, b"failed release\n")):
            with self.assertRaises(v8.StreamError):
                v8._require(rc, b"created bytes=48\n", err, rb"created bytes=48\n")

    def test_preserve_local_error_and_operator_failure(self):
        script = ("import os,sys; sys.stdin.read(); "
                  "fd=int(sys.argv[2].split('/')[-1]); "
                  "n=len(os.fdopen(fd,'rb').read()); "
                  "print('early EOF: bytes=%d'%n,file=sys.stderr); sys.exit(4)")
        client = v8.NewFile(lambda: [sys.executable, "-B", "-c", script], answer=b"y\n")
        with self.assertRaisesRegex(v8.StreamError, "digest.*exit 4.*bytes=131072"):
            with client.pipe("upload-new", self.image.size) as out:
                v8._pump(io.BytesIO(self.payload[:-1]+b"x"), self.image, out)

    def test_exact_block_multiple_still_holds_back_a_block(self):
        image, data = fake_image(2*v8.BLOCK)
        target = io.BytesIO()
        with self.assertRaisesRegex(v8.StreamError, "producer exit 6"):
            v8._pump(io.BytesIO(data), image, target, lambda: 6)
        self.assertEqual(target.getvalue(), data[:v8.BLOCK])

    def test_never_create_on_bad_source(self):
        client = v8.NewFile(None, answer=b"n\n")
        with mock.patch.object(client, "stat"), mock.patch.object(client, "pipe") as operation:
            for data in (b"", b"GGUF", b"----"+self.payload[4:]):
                with self.assertRaises(v8.StreamError):
                    client.receive(io.BytesIO(data), self.image)
            operation.assert_not_called()

    def test_stalled_reader_restores_original_flags(self):
        r, w = os.pipe()
        with os.fdopen(r, "rb", buffering=0) as reader, os.fdopen(w, "wb"):
            with self.assertRaisesRegex(v8.StreamError, "deadline"):
                with v8._timed(reader, monotonic()+0.04) as stream:
                    stream.read(1)
            self.assertTrue(os.get_blocking(reader.fileno()))

    def test_stalled_writer_stops_and_restores_flags(self):
        r, w = os.pipe()
        with os.fdopen(r, "rb"), os.fdopen(w, "wb", buffering=0) as writer:
            with self.assertRaisesRegex(v8.StreamError, "deadline"):
                with v8._timed(writer, monotonic()+0.04) as stream:
                    v8._write(stream, b"X" * (4*v8.BLOCK))
            self.assertTrue(os.get_blocking(writer.fileno()))

    def test_stalled_receipt_is_reaped(self):
        with subprocess.Popen([sys.executable, "-B", "-c", "import signal; signal.pause()"],
                              stdout=subprocess.PIPE) as process:
            with self.assertRaisesRegex(v8.StreamError, "handback unconfirmed"):
                v8._complete(process, 0.05)
            self.assertIsNotNone(process.returncode)

    def test_receiver_failure_prevents_publisher(self):
        publisher = mock.Mock()
        cmd = "import sys; sys.stdin.buffer.read(3); sys.exit(1)"
        with subprocess.Popen([sys.executable, "-B", "-c", cmd], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as client:
            with self.assertRaisesRegex(v8.StreamError, "readiness"):
                v8.exchange(client, b"abc", publisher, self.image)
            self.assertEqual(client.returncode, 1)
        publisher.assert_not_called()

    def test_receiver_deadline_reaps_silent_producer_and_collects_status(self):
        cmd = ("import sys; assert sys.stdin.buffer.read(3)==b'abc'; "
               "print('T64-V8-READY',flush=True); assert not sys.stdin.buffer.read()")
        children = []

        def launch():
            producer = subprocess.Popen([sys.executable, "-B", "-c",
                                         "import signal; signal.pause()"], stdout=subprocess.PIPE)
            children.append(producer)
            return producer

        with subprocess.Popen([sys.executable, "-B", "-c", cmd], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as client:
            with self.assertRaisesRegex(v8.StreamError, "deadline"):
                v8.exchange(client, b"abc", launch, self.image, stream_seconds=0.06)
            self.assertEqual(client.returncode, 0)
        self.assertIsNotNone(children[0].returncode)

    def test_exchange_requires_verified_extent_and_idle(self):
        img, data = fake_image(1007)
        receipt = dict(bytes=img.size, zhash=img.zhash)
        ack = dict(status="complete", board="verified-idle", target=v8.TARGET,
                   media="content-and-extent-verified", extent=dict(sectors=2),
                   bridge=dict(uploaded=receipt, readback=receipt))
        cmd = ("import sys; assert sys.stdin.buffer.read(3)==b'abc'; "
               "print('T64-V8-READY',flush=True); "
               f"assert sys.stdin.buffer.read()=={data!r}; print(sys.argv[1])")
        producer = f"import sys; sys.stdout.buffer.write({data!r})"
        for bad in ({}, {"board":"unknown"}, {"extent":dict(sectors=1)}, {"bridge":{}}):
            with self.subTest(bad=bad), subprocess.Popen(
                    [sys.executable, "-B", "-c", cmd, json.dumps(dict(ack, **bad))],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE) as client:
                def run():
                    return v8.exchange(client, b"abc", lambda: subprocess.Popen(
                        [sys.executable, "-B", "-c", producer], stdout=subprocess.PIPE), img)
                if bad:
                    with self.assertRaises(v8.StreamError):
                        run()
                else:
                    with mock.patch.object(v8, "monotonic", return_value=300), \
                            mock.patch.object(v8, "_complete", wraps=v8._complete) as complete:
                        self.assertEqual(run()["publisher"], receipt)
                        # The operator still owns the full download and handback.
                        complete.assert_called_with(client, 1800 + 720)

    def test_upload_eof_keeps_only_unspent_readback_time_plus_return(self):
        cmd = ("import sys; assert sys.stdin.buffer.read(3)==b'abc'; "
               "print('T64-V8-READY',flush=True); assert not sys.stdin.buffer.read()")
        for upload, expected in ((120, 2400), (1799, 721), (1801, 720)):
            now = [0]
            def finish(*args, **kwargs):
                now[0] += upload
                raise v8.StreamError("unconfirmed upload")
            with self.subTest(upload=upload), subprocess.Popen(
                    [sys.executable, "-B", "-c", cmd], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE) as client, mock.patch.object(
                    v8, "monotonic", side_effect=lambda: now[0]), mock.patch.object(
                    v8, "send_export", side_effect=finish), mock.patch.object(
                    v8, "_complete", wraps=v8._complete) as complete:
                with self.assertRaisesRegex(v8.StreamError, "unconfirmed upload"):
                    v8.exchange(client, b"abc", lambda: None, self.image,
                                stream_seconds=1800, return_seconds=720)
                complete.assert_called_once_with(client, expected)
                self.assertEqual(client.returncode, 0)

    def test_download_requires_exact_stat_and_hash(self):
        @contextmanager
        def pipe(verb, size):
            yield io.BytesIO() if verb == "upload-new" else io.BytesIO(self.payload[:-1]+b"x")

        client = v8.NewFile(None, answer=b"n\n")
        with mock.patch.object(client, "stat") as stat, mock.patch.object(client, "pipe", pipe):
            with self.assertRaisesRegex(v8.StreamError, "digest"):
                client.receive(io.BytesIO(self.payload), self.image)
            self.assertEqual(stat.call_args.args, (v8.TARGET, b"present kind=file bytes=160257\n"))
        with self.assertRaises(v8.StreamError):
            v8._require(0, b"present kind=file bytes=160258\n", b"", b"present kind=file bytes=160257\n")


def _with_directory():
    disk = fat16.fresh_disk()
    # First slot in FAT16 root, cluster 2 allocated to the directory.
    struct.pack_into("<H", disk, 512+4, 0xffff)
    struct.pack_into("<11sB14xH", disk, 33*512, b"T64        ", 16, 2)
    return disk


def loopback(binary, *, scratch=0x03fe0000, exfat=False):
    """No physical backend. Every CLI command connects to a new local socket."""
    if exfat:
        from scripts import test_sc64_exfat_pipes as volume
        disk = volume.fresh_disk()
        def serve(server):
            return volume.serve(server, disk, buffer=scratch)
    else:
        disk = _with_directory()
        def serve(server):
            return fat16.serve(server, disk)
    image, payload = fake_image()
    records = []
    with ThreadPoolExecutor(1) as pool, mock.patch.object(fat16, "BUFFER", scratch):
        def command():
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(10)
            def run():
                with listener:
                    return serve(listener)
            records.append(pool.submit(run))
            return [binary, "--remote", "127.0.0.1:" + str(listener.getsockname()[1])]
        client = v8.NewFile(command, answer=b"y\n")
        result = client.receive(io.BytesIO(payload), image)
        assert result["uploaded"] == result["readback"]
        assert len(records) == 5
        try:
            client.receive(io.BytesIO(payload), image)
        except v8.StreamError as error:
            assert "present kind=file" in str(error), error
        else:
            raise AssertionError("attempted a second create")
        assert len(records) == 7
        commands = [i.result() for i in records]
        assert all(b"R" not in tx for tx in commands)
        assert [i for i, tx in enumerate(commands) if b"S" in tx] == [2]
        print("exfat" if exfat else "fat16", result, "existing refused; writes only during upload")
        if exfat:
            info = disk.inspect(v8.TARGET)
            assert info["size"] == len(payload) and info["contiguous"]
            print(info)


if __name__ == "__main__":
    unittest.main()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.310
