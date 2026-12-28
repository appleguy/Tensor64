"""Exercise the real weight_mix code on small synthetic GGUF tensor records."""
from enum import IntEnum
import inspect
import io
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

import export_v8 as export
import weight_mix


class Type(IntEnum):
    Q4_K = 12
    Q6_K = 14
    Q8_0 = 8


def synthetic(kind, one_value=False):
    """Build either source or the independent expected image, including offsets."""
    data = bytearray(1536)
    data[:8] = b"GGUF\x03\x00\x00\x00"
    tensors = []
    for i in range(122):
        layer, slot = divmod(i, 10)
        is_v = slot == 4
        key = f"blk.{layer}.attn_v.weight" if is_v else f"other.{i}.weight"
        use_q8 = kind == "Q8" or (kind == "V8" and is_v and (not one_value or i == 4))
        dtype = Type.Q8_0 if use_q8 else (Type.Q6_K if slot == 0 else Type.Q4_K)
        size = {Type.Q4_K: 144, Type.Q6_K: 210, Type.Q8_0: 272}[dtype] * 16
        shape = (4096,)
        if is_v:
            shape = (768, 256)
            size = {Type.Q4_K: 144, Type.Q8_0: 272}[dtype] * 3 * 256
        field = Record(offset=32 + i*12, parts=[Record(nbytes=4), Record(nbytes=8)])
        struct.pack_into("<IQ", data, field.offset, dtype, len(data) - 1536)
        tensors.append(Record(name=key, shape=shape, n_elements=shape[0] * (256 if len(shape) == 2 else 1),
                              field=field,
                              tensor_type=dtype, data_offset=len(data), n_bytes=size))
        if one_value and i == 4 and use_q8:
            for record in range(size // 34):
                data.extend(struct.pack("<H", record) * 17)
        else:
            data.extend(bytes([i + 128*use_q8]) * size)
    return Record(data=data, data_offset=1536, alignment=32, tensors=tensors)


class MemoryFile:
    """A single anonymous descriptor, including on hosts without Linux memfd."""
    def memfd_create(self, name):
        self.image = io.BytesIO()
        return 17

    def pwrite(self, fd, block, offset):
        self.image.seek(offset)
        return self.image.write(block)

    def pread(self, fd, count, offset):
        self.image.seek(offset)
        return self.image.read(min(4096, count))

    def fstat(self, fd):
        return Record(st_size=len(self.image.getvalue()))

    def close(self, fd):
        self.image.close()


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.fs = MemoryFile()
        self.expected = synthetic("V8").data
        self.enterContext(patch.object(export, "IMAGE_BYTES", len(self.expected)))
        self.enterContext(patch.object(export, "os", self.fs))
        self.enterContext(patch.object(weight_mix, "os", self.fs))
        self.enterContext(patch.object(sys, "path", sys.path[:]))
        self.enterContext(patch.dict(sys.modules, gguf=Record(
            GGUFReader=lambda kind, *_: synthetic(kind))))
        self.hashes = self.enterContext(patch.object(export.subprocess, "check_output",
                                                     side_effect=[export.Q4, export.BLOB]))

    def test_binary_stdout_matches_all_offsets_types_and_payloads(self):
        sink = io.BytesIO()
        with patch.object(sys, "stdout", Record(buffer=sink, isatty=lambda: False)):
            self.assertEqual(export.main(["Q4", "Q8"]), 0)
        self.assertEqual(sink.getvalue(), self.expected)
        self.assertTrue(self.fs.image.closed)

    def test_reader_inherits_the_seekable_descriptor_and_exit_code(self):
        with patch.object(export.subprocess, "run", return_value=Record(returncode=3)) as run:
            self.assertEqual(export.main(["Q4", "Q8", "--run", "./reader", "both", "128"]), 3)
            run.assert_called_once_with(["./reader", Path("/proc/self/fd/17"), "both", "128"],
                                        pass_fds=(17,))
        self.assertTrue(self.fs.image.closed)

    def test_native_stream_matches_all_tensors_without_memfd(self):
        class Narrow(io.BytesIO):
            def write(self, block):
                if len(block) > 4096:
                    raise AssertionError("write exceeded the stream chunk")
                return super().write(block[:127])

        sink, stderr = Narrow(), io.StringIO()
        with (patch.object(export, "STREAM_CHUNK", 4096),
              patch.object(Path, "resolve", lambda self, **_: self),
              patch.object(sys, "stdout", Record(buffer=sink, isatty=lambda: False)),
              patch.object(sys, "stderr", stderr)):
            self.assertEqual(export.main(["Q4", "Q8", "--stream-native"]), 0)
        self.assertEqual(sink.getvalue(), self.expected)
        self.assertEqual(stderr.getvalue(), "")
        self.assertFalse(hasattr(self.fs, "image"))

    def test_native_stream_aborts_on_sink_failure(self):
        class ClosedPipe:
            def write(self, _):
                raise BrokenPipeError("synthetic sink failure")

        stderr = io.StringIO()
        with (patch.object(Path, "resolve", lambda self, **_: self),
              patch.object(sys, "stdout", Record(buffer=ClosedPipe(), isatty=lambda: False)),
              patch.object(sys, "stderr", stderr),
              self.assertRaises(SystemExit) as caught):
            export.main(["Q4", "Q8", "--stream-native"])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("synthetic sink failure", stderr.getvalue())
        self.assertFalse(hasattr(self.fs, "image"))

    def test_native_stream_and_reader_mode_are_incompatible(self):
        stderr = io.StringIO()
        with patch.object(sys, "stderr", stderr), self.assertRaises(SystemExit) as caught:
            export.main(["Q4", "Q8", "--stream-native", "--run", "./reader"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("not allowed with argument --stream-native", stderr.getvalue())
        self.hashes.assert_not_called()

    def test_native_stream_checks_layout_before_writing(self):
        sink = io.BytesIO()
        with (patch.object(Path, "resolve", lambda self, **_: self),
              patch.object(export, "IMAGE_BYTES", len(self.expected) - 1),
              self.assertRaisesRegex(ValueError, "image length")):
            export.stream_values(Path("Q4"), Path("Q8"), sink, stripe32=False)
        self.assertEqual(sink.getvalue(), b"")

    def test_bad_release_rejected_before_mix(self):
        self.hashes.side_effect = [export.Q4, "wrong"]
        with self.assertRaisesRegex(ValueError, "Q8 input"):
            with export.v8_image("Q4", "Q8"):
                self.fail("unexpected image")
        self.assertFalse(hasattr(self.fs, "image"))

    def test_wrong_length_closes_the_descriptor(self):
        with patch.object(export, "IMAGE_BYTES", len(self.expected) - 1):
            with self.assertRaisesRegex(ValueError, "image length"):
                with export.v8_image("Q4", "Q8"):
                    self.fail("unexpected image")
        self.assertTrue(self.fs.image.closed)

    def test_wrong_twelve_swaps_with_same_total_size(self):
        wrong = {f"other.{10*i+1}.weight": "Q8" for i in range(12)}
        with patch.dict(weight_mix.LAYOUTS, V8=wrong):
            with self.assertRaisesRegex(ValueError, "tensor replacements"):
                with export.v8_image("Q4", "Q8"):
                    self.fail("unexpected image")
        self.assertTrue(self.fs.image.closed)

    def test_short_output_writes_and_truncated_input(self):
        class Narrow(io.BytesIO):
            def write(self, b):
                return super().write(b[:127])

        with export.v8_image("Q4", "Q8") as (_, fd):
            sink = Narrow()
            export.stream(fd, sink)
            self.assertEqual(sink.getvalue(), self.expected)
            self.fs.image.truncate(11)
            with self.assertRaisesRegex(OSError, "byte 11"):
                export.stream(fd, io.BytesIO())
        self.assertTrue(self.fs.image.closed)

    def test_stripe32_cli_preserves_offsets_and_emits_manifest(self):
        native = synthetic("V8", one_value=True)
        expected = native.data
        expected[:4] = b"V8S1"
        at = native.tensors[4].data_offset
        for band in range(4):
            for start in (0, 32):
                for group in range(24):
                    for row in range(start, start + 32):
                        original = (band * 64 + row) * 24 + group
                        expected[at:at+34] = struct.pack("<H", original) * 17
                        at += 34
        sink, manifest = io.BytesIO(), io.StringIO()
        with (patch.object(export, "IMAGE_BYTES", len(expected)),
              patch.object(export, "VALUES", export.VALUES[:1]),
              patch.object(Path, "resolve", lambda self, **_: self),
              patch.dict(sys.modules, gguf=Record(GGUFReader=lambda kind, _: synthetic(kind, True))),
              patch.object(sys, "stdout", Record(buffer=sink, isatty=lambda: False)),
              patch.object(sys, "stderr", manifest)):
            self.assertEqual(export.main(["Q4", "Q8", "--stripe32"]), 0)
        self.assertEqual(sink.getvalue(), expected)
        self.assertEqual(json.loads(manifest.getvalue()), dict(
            magic="V8S1", layout="v8-v-q8_0-stripe32-v1", bytes=len(expected)))
        self.assertFalse(hasattr(self.fs, "image"))

    def test_tagged_publisher_rejects_unsupported_source_magic_before_output(self):
        q4 = synthetic("Q4")
        q4.data[:4] = b"V8S1"
        with self.assertRaisesRegex(ValueError, "native GGUF"):
            next(export.stripe32_segments(q4, synthetic("Q8")))

    def test_stripe_segment_planner_can_be_streamed_as_standalone_source(self):
        # The existing deployment verifier sends this one function to Flux.
        remote = dict(IMAGE_BYTES=len(self.expected), VALUES=export.VALUES,
                      STRIPE_MAGIC=export.STRIPE_MAGIC, stripe=export.stripe, struct=struct)
        exec(inspect.getsource(export.stripe32_segments), remote)
        segments = remote["stripe32_segments"](synthetic("Q4"), synthetic("Q8"))
        self.assertEqual(next(segments)[1][:4], b"V8S1")
        self.assertEqual(sum(len(data) for _, data in segments), len(self.expected) - 1536)


if __name__ == "__main__":
    unittest.main()

# Author · sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.23
