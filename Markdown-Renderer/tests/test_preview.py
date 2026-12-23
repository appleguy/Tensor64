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
            self.assertNotIn("page=", done.stdout)
            image = output.read_bytes()
            self.assertGreater(len(image), 12000)
            self.assertEqual(image[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", image[16:24]), (1920, 1080))
            # Byte-identical to the committed reference render.
            reference = (ROOT / "samples" / "reference-1920x1080.png").read_bytes()
            self.assertEqual(image, reference)

    def test_realistic_answer_pages(self):
        with tempfile.TemporaryDirectory() as d:
            output = pathlib.Path(d) / "page.png"
            command = [str(EXE), "--input", str(ROOT / "samples" / "tensor64-answer.md"),
                       "--output", str(output)]
            images = []
            for page in (1, 2, 3, 2):
                result = subprocess.run(
                    [*command, "--page", str(page)], text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"page={page}/3", result.stdout)
                self.assertIn("clipped_runs=0", result.stdout)
                self.assertIn("overflows=0", result.stdout)
                images.append(output.read_bytes())
            self.assertEqual(len(set(images[:3])), 3)
            self.assertEqual(images[1], images[3])

            output.unlink()
            result = subprocess.run(
                [*command, "--page", "4"], text=True, capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Page 4 is outside 1-3", result.stderr)
            self.assertFalse(output.exists())

            default_command = command[:-2]
            for page in (1, 2):
                result = subprocess.run(
                    [*default_command, "--page", str(page)], cwd=d,
                    text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((pathlib.Path(d) / "preview-1920x1080.png").read_bytes(), images[0])
            self.assertEqual((pathlib.Path(d) / "preview-1920x1080-page-2.png").read_bytes(), images[1])

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            output = pathlib.Path(d) / "result.png"
            for extra in (["--width", "0"], ["--height", "9000"],
                          ["--repeat", "0"],
                          ["--page", "0"], ["--page", "2x"], ["--page"],
                          ["--input", str(output) + "-missing"]):
                result = subprocess.run(
                    [str(EXE), "--output", str(output), *extra],
                    text=True, capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
