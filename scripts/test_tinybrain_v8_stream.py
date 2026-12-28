"""TinyBrain create-new tests use synthetic bytes only and no physical route."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import os
import socket
import struct
import subprocess
import sys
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
