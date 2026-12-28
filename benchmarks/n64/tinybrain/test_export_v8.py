"""Exercise the real weight_mix code on small synthetic GGUF tensor records."""
from enum import IntEnum
import io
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


def synthetic(kind):
    """Build either source or the independent expected image, including offsets."""
    data = bytearray(1536)
    data[:4] = b"GGUF"
    tensors = []
    for i in range(122):
        layer, slot = divmod(i, 10)
        is_v = slot == 4
        key = f"blk.{layer}.attn_v.weight" if is_v else f"other.{i}.weight"
        use_q8 = kind == "Q8" or (kind == "V8" and is_v)
        dtype = Type.Q8_0 if use_q8 else (Type.Q6_K if slot == 0 else Type.Q4_K)
        size = {Type.Q4_K: 144, Type.Q6_K: 210, Type.Q8_0: 272}[dtype] * 16
        field = Record(offset=32 + i*12, parts=[Record(nbytes=4), Record(nbytes=8)])
        struct.pack_into("<IQ", data, field.offset, dtype, len(data) - 1536)
        tensors.append(Record(name=key, shape=(4096,), n_elements=4096, field=field,
                              tensor_type=dtype, data_offset=len(data), n_bytes=size))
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
        self.enterContext(patch.dict(sys.modules, gguf=Record(GGUFReader=synthetic)))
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


if __name__ == "__main__":
    unittest.main()

# Author · sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.23
