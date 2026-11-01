"""Builder integrity guards must also run under Python optimization."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILDER = ROOT / "scripts/build_e2e_decoder_v1.py"


class BuilderGuards(unittest.TestCase):
    def test_guards_in_normal_and_optimized_python(self):
        code = '''
import hashlib, importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("builder", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
p = Path(sys.argv[2])
p.write_text(json.dumps({"prompts": [{"ids": [1]}]}))
if not m.prompts_bin(p, 127):
    raise RuntimeError("valid prompt rejected")
m.verify_weights(b"weights", {"blob_sha256": hashlib.sha256(b"weights").hexdigest()})
for action in (lambda: m.prompts_bin(p, 128),
               lambda: m.verify_weights(b"wrong", {"blob_sha256": hashlib.sha256(b"weights").hexdigest()})):
    try:
        action()
    except ValueError:
        continue
    raise RuntimeError("guard accepted invalid input")
'''
        with tempfile.TemporaryDirectory() as tmp:
            for flags in ([], ["-O"]):
                subprocess.run([sys.executable, *flags, "-c", code, str(BUILDER),
                                str(Path(tmp) / "prompts.json")], check=True)


if __name__ == "__main__":
    unittest.main()
