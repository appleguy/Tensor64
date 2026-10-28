"""Keep the committed Q6 output manifest bound to the independent C oracle."""
import json
from pathlib import Path
import re
import subprocess
import unittest


ROOT = Path(__file__).parent
MANIFEST = ROOT / "q6_expected_output_hashes.json"


class Q6OutputHashesTest(unittest.TestCase):
    def test_committed_hashes_match_host_oracle_bytes(self):
        binary = ROOT / "obj_q6" / "test_q6_contract"
        result = subprocess.run([str(binary)], check=True, text=True,
                                capture_output=True)
        fixture_hashes = {}
        zero_hashes = {}
        for line in result.stdout.splitlines():
            match = re.fullmatch(r"Q6GOLDEN,fixture=(\d+),m=(\d+),hash=([0-9a-f]{8})", line)
            if match:
                fixture, m, digest = match.groups()
                fixture_hashes[(int(m), int(fixture))] = digest
            match = re.fullmatch(r"Q6ZERO,m=(\d+),hash=([0-9a-f]{8})", line)
            if match:
                m, digest = match.groups()
                zero_hashes[int(m)] = digest

        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "tensor64.q6-output-hashes.v1")
        for m in (1, 2, 4, 8):
            expected = manifest["by_m"][str(m)]
            self.assertEqual(
                [fixture_hashes[(m, fixture)] for fixture in range(4)],
                expected["fixtures"],
            )
            self.assertEqual(zero_hashes[m], expected["zero"])


if __name__ == "__main__":
    unittest.main()
