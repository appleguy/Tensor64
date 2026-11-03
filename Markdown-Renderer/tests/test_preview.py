import pathlib
import struct
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "t64-md-preview"


class PreviewTests(unittest.TestCase):
    def test_1080p_png_and_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            output = pathlib.Path(d) / "result.png"
            done = subprocess.run(
                [str(EXE), "--input", str(ROOT / "samples" / "showcase.md"),
                 "--output", str(output), "--width", "1920", "--height", "1080"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("HOST  1920x1080", done.stdout)
            self.assertIn("overflows=0", done.stdout)
            image = output.read_bytes()
            self.assertGreater(len(image), 12000)
            self.assertEqual(image[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", image[16:24]), (1920, 1080))
            # Byte-identical to the committed reference render.
            reference = (ROOT / "samples" / "reference-1920x1080.png").read_bytes()
            self.assertEqual(image, reference)

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            output = pathlib.Path(d) / "result.png"
            for extra in (["--width", "0"], ["--height", "9000"],
                          ["--repeat", "0"],
                          ["--input", str(output) + "-missing"]):
                result = subprocess.run(
                    [str(EXE), "--output", str(output), *extra],
                    text=True, capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
