import io
import os
import unittest

from run_console import capture


class Child:
    def __init__(self, data):
        read, write = os.pipe()
        os.write(write, data)
        os.close(write)
        self.stdout = os.fdopen(read, 'rb', buffering=0)

    def poll(self):
        return 0


class CaptureTest(unittest.TestCase):
    def test_done_line_preserved(self):
        child = Child(b'prefix\nT64CPU,DONE,samples=0,errors=0,crc32=00000000\n')
        with child.stdout:
            out = io.BytesIO()
            capture(child, out, 1)
        self.assertIn(b'T64CPU,DONE,', out.getvalue())

    def test_truncated_line_is_failure(self):
        child = Child(b'T64CPU,DONE,samples=0')
        with child.stdout, self.assertRaises(RuntimeError):
            capture(child, io.BytesIO(), 1)


if __name__ == '__main__':
    unittest.main()
