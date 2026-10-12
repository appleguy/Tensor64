"""MPS must not asynchronously copy from freed NumPy-owned host buffers."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from experiments.t64_quality.train_t64cs import MixtureSampler

class TestSamplerBackendParity(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(),"macOS MPS")
    def test_cpu_mps_identical_256_seeded_batches_and_valid_token_range(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            rng=np.random.default_rng(1996)
            data=rng.integers(0,8192,32768,dtype=np.uint16)
            for name in ("train_fineweb.bin","val_fineweb.bin","val_tinystories.bin","val_instruct.bin"):
                data.tofile(base/name)
            a=MixtureSampler(base,None,{"fineweb":1.},96,0,1996)
            b=MixtureSampler(base,None,{"fineweb":1.},96,0,1996)
            for step in range(256):
                xc,yc,lc=a.batch(8,torch.device("cpu"))
                xm,ym,lm=b.batch(8,torch.device("mps"))
                # Force device synchronization before the next step recycles
                # NumPy/CPU temporary storage.
                self.assertTrue(torch.equal(xc,xm.cpu()),step)
                self.assertTrue(torch.equal(yc,ym.cpu()),step)
                self.assertTrue(torch.equal(lc,lm.cpu()),step)
                self.assertLess(int(xm.max()),8192)
                self.assertLess(int(lm.max()),8192)

if __name__=="__main__":unittest.main()
