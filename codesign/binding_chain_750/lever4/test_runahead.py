"""Source ownership and native host RSP-queue functional comparisons."""
from pathlib import Path
import hashlib
import subprocess
import tempfile
import unittest

from .stage_runahead import patch_pipeline, DEPTHS

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h'
RSP = ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1/rsp_attention_kv_sched.S'


class RunAhead(unittest.TestCase):
    def test_exact_scalar_and_command_arithmetic(self):
        src=SOURCE.read_bytes()
        baseline=src.decode()
        scalar=baseline[baseline.index('        const float *ks='):baseline.index('        rspq_flush();')]
        for depth in DEPTHS:
            patch=patch_pipeline(src,depth).decode()
            self.assertIn(scalar,patch)
            self.assertIn('if (h+'+str(depth)+'u<E_NH)',patch)
            self.assertIn('key[ahead]=g3_key_submit(s,l,ahead);',patch)
            self.assertIn('kernel_cache_inv(raw+h*E_CTX*2,E_CTX*4u)',patch)
            self.assertEqual(patch.count('rspq_write(kv_overlay, 0,'),1)
            self.assertEqual(patch.count('rspq_write(kv_overlay, 1,'),1)
            self.assertEqual(patch.count('for (unsigned half=0; half<2; half++)'),2)
            self.assertEqual(hashlib.sha256(RSP.read_bytes()).hexdigest(),
                             'bf0ff214c921bd19b19ddd8b9cf710807354cd6a6f0a31e7ec251a473295a06d')
    def test_invalid_depth_and_anchor_drift(self):
        for n in (0,1,5,9,-1,True):
            with self.assertRaises(ValueError):patch_pipeline(SOURCE.read_bytes(),n)
        with self.assertRaises(ValueError):
            patch_pipeline(SOURCE.read_bytes().replace(b'if (h+2<E_NH)',b'if (h+3<E_NH)'),4)

    def test_native_queue_replay_byte_exact(self):
        source=SOURCE.read_bytes()
        with tempfile.TemporaryDirectory(prefix='t64-runahead-',dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as tmp:
            temp=Path(tmp)
            variants={'baseline':source} | {str(n):patch_pipeline(source,n) for n in DEPTHS}
            hashes={}
            for name,src in variants.items():
                sub=temp/name;sub.mkdir()
                (sub/'g3_attention_pipeline.h').write_bytes(src)
                binary=sub/'compare'
                command=['clang','-O2','-fno-fast-math','-ffp-contract=off',
                         '-std=c11','-Wall','-Wextra','-Werror',
                         '-I',str(sub),str(HERE/'mock_attention.c'),'-lm','-o',str(binary)]
                if name!='baseline': command.insert(1,'-DPRECISE')
                subprocess.run(command,check=True,capture_output=True,text=True)
                run=subprocess.run([str(binary)],check=True,capture_output=True,text=True)
                hashes[name]=run.stdout.strip()
            self.assertEqual(len(set(hashes.values())),1,hashes)
            print('native RSP-queue outputs all depths:',hashes)


if __name__ == '__main__':unittest.main()
