import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SRC = Path(__file__).with_name('continue_arm.sh').read_text()
ORIGINAL = '6b68ade24dc55802f73ca12abb0371f48cf637eea6b513a3b4c1a303ee641878'


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.t = self.root / 'T'; self.t.mkdir()
        for x in ('teacher19-continuations/abcdefgh/sqqwen', 'teacher19-continuations/claims', 'seeds/quality-queue-19', 'out-sqqwen19'):
            (self.t / x).mkdir(parents=True, exist_ok=True)
        self.a = self.t / 'teacher19-continuations/abcdefgh/sqqwen'
        (self.a / 'status').write_text('PREPARED\n')
        (self.t / 'out-sqqwen19/final.pt').write_bytes(b'checkpoint')
        sha = hashlib.sha256(b'checkpoint').hexdigest()
        self.bin = self.root / 'bin'; self.bin.mkdir()
        (self.bin / 'nvidia-smi').write_text('#!/bin/bash\nif [[ "$*" == *"--query-gpu=uuid"* ]]; then echo GPU-2032d9d2-0a99-8395-db50-f6351549c1e2; fi\n')
        (self.bin / 'df').write_text('#!/bin/bash\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\necho "fake 90000000 1 80000000 1% /"\n')
        (self.bin / 'sha256sum').write_text('''#!/usr/bin/python3
import hashlib, pathlib, sys
if sys.argv[1:] == ['-c']:
    expected, name = sys.stdin.read().strip().split('  ', 1)
    sys.exit(0 if hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == expected else 1)
for name in sys.argv[1:]:
    print(hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest(), name)
''')
        fake = self.bin / 'fakepy'
        fake.write_text('''#!/bin/bash
set -eu
echo "$*" >> "$FAKE_CALLS"
while (($#)); do if [[ $1 == --out ]]; then out=$2; break; fi; shift; done
mkdir "$out"
printf '{}\\n' > "$out/summary.json"
if [[ $out == seeds/loop-* ]]; then for i in {1..400}; do echo '{}'; done > "$out/generations.jsonl"; fi
''')
        for f in self.bin.iterdir(): f.chmod(0o755)
        script = SRC.replace('/srv/wrx-windows/T/Tensor64/b-vi34-sqresume', str(self.t)).replace('/home/tech/t64-venv/bin/python', str(fake)).replace(ORIGINAL, sha)
        self.script = self.root / 'runner.sh'; self.script.write_text(script)
        self.env = dict(os.environ, PATH=str(self.bin)+':'+os.environ['PATH'], FAKE_CALLS=str(self.root/'calls'))

    def invoke(self):
        return subprocess.run(['bash', str(self.script), 'abcdefgh', 'sqqwen', '--notify-verified'], env=self.env, capture_output=True)

    def test_full_posttraining_sequence(self):
        p = self.invoke(); self.assertEqual(p.returncode, 0, (self.a/'continuation.log').read_text())
        calls = (self.root/'calls').read_text().splitlines()
        self.assertEqual(len(calls), 4)
        self.assertIn('export_g3_checkpoint', calls[0]); self.assertIn('--sampler t75', calls[1]); self.assertIn('--sampler greedy', calls[2]); self.assertIn('--only-extra', calls[3])
        self.assertEqual((self.a/'status').read_text().strip(), 'SUCCESS')
        self.assertFalse((self.t/'seeds/quality-queue-19/gpu0.lock').exists())

    def test_collision_stops_before_export(self):
        (self.t/'exp-sqqwen19').mkdir()
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertFalse((self.root/'calls').exists())
        self.assertIn('collision', (self.a/'continuation.log').read_text())
        self.assertTrue((self.a/'status').read_text().startswith('ERROR'))

    def test_checkpoint_drift_stops_before_export(self):
        (self.t/'out-sqqwen19/final.pt').write_bytes(b'drift')
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertFalse((self.root/'calls').exists())
        self.assertTrue((self.a/'status').read_text().startswith('ERROR'))

    def test_occupied_gpu_stops_before_export(self):
        (self.bin/'nvidia-smi').write_text('#!/bin/bash\necho GPU-2032d9d2-0a99-8395-db50-f6351549c1e2\n')
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertFalse((self.root/'calls').exists())
        self.assertIn('gpu-occupied', (self.a/'continuation.log').read_text())


if __name__ == '__main__': unittest.main()
