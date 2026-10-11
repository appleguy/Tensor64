"""Muse visual assessment may not displace active local inference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import retro_muse_glimmer_review as muse


class MuseResourceGuard(unittest.TestCase):
    def test_colibri_server_blocks(self):
        class Ps:
            stdout = "1234 /opt/homebrew/bin/python3 ./coli serve --model x --ram 96"
        with patch.object(muse.subprocess, "run", return_value=Ps()):
            with self.assertRaisesRegex(RuntimeError, "Resident inference"):
                muse.check_unloaded("mps")

    def test_deepseek_binary_blocks(self):
        class Ps:
            stdout = "4321 /Volumes/bin/deepseek_v41 28"
        with patch.object(muse.subprocess, "run", return_value=Ps()):
            with self.assertRaisesRegex(RuntimeError, "Resident inference"):
                muse.check_unloaded("mps")

    def test_idle_permits_validation_only(self):
        class Ps:
            stdout = "123 launchd\n456 kernel_task"
        with patch.object(muse.subprocess, "run", return_value=Ps()):
            muse.check_unloaded("mps")

    def test_result_filename_is_path(self):
        root = Path("/tmp/retro-muse-results")
        sha = "a" * 64
        page = 113
        target = root / "derived_ocr" / sha / "vlm" / (
            "p" + str(page).zfill(4) + "-muse-glimmer-v1.json")
        self.assertEqual(target.name, "p0113-muse-glimmer-v1.json")
