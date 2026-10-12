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
            a=MixtureSampler(base,None,{"fineweb":1.},96,0,1996,vocab_size=8192)
            b=MixtureSampler(base,None,{"fineweb":1.},96,0,1996,vocab_size=8192)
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

    def test_invalid_source_token_fail_closed_on_cpu_before_device_dma(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            sample=np.full(4096,1,dtype=np.uint16)
            sample.tofile(base/"train_fineweb.bin")
            sample.tofile(base/"val_fineweb.bin")
            sample.tofile(base/"val_instruct.bin")
            sample.tofile(base/"val_tinystories.bin")
            s=MixtureSampler(base,None,{"fineweb":1.},64,0,1996,vocab_size=8192)
            s.train["fineweb"][...] # deliberately no write to source bytes
            # Replace only the in-memory private test source; real source files stay RO.
            poisoned=sample.copy()
            poisoned[:]=9000
            s.train["fineweb"]=poisoned
            with self.assertRaisesRegex(ValueError,"training source token"):
                s.batch(4,torch.device("cpu"))
            s.val["fineweb"]=poisoned
            with self.assertRaisesRegex(ValueError,"validation source token"):
                list(s.val_batches("fineweb",1,1,torch.device("cpu")))
if __name__=="__main__":unittest.main()
