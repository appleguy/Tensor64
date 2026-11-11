#!/usr/bin/env python3
"""Numerical comparison contract: divergences, margins and invalid outputs."""
import unittest
import tempfile
import hashlib
import json
import struct
from pathlib import Path
import numpy as np
from scripts.g3_cpu_equivalence import compare, cpu_qat_context, verify_checkpoint_export_binding

class ContractTest(unittest.TestCase):
    def test_cpu_qat_context_opt_in_and_restore(self):
        from experiments.t64_quality.t64cs_hybrid import build_model
        model=build_model(dict(vocab_size=64, d_model=512, n_heads=8, n_kv_heads=2,
                               head_dim=64, max_seq_len=4, n_physical_layers=1,
                               loops=1, shared_ffn_hidden=64, use_moe=True, num_experts=4,
                               top_k=1, moe_top1_raw_gate=True,
                               use_engram=False, head_rank=64))
        with cpu_qat_context(model, False):
            self.assertNotIn('_shared_c_head_linear', model.__dict__)
        original = model.rope.cos_cached
        with tempfile.TemporaryDirectory() as td:
            blob = bytearray(64)
            blob[:8] = b'T64X5R01'
            cos = np.full((4, 32), .25, dtype='>f4').tobytes()
            sin = np.full((4, 32), .75, dtype='>f4').tobytes()
            struct.pack_into('>II', blob, 16 + 3*8, len(blob), len(cos)); blob.extend(cos)
            struct.pack_into('>II', blob, 16 + 4*8, len(blob), len(sin)); blob.extend(sin)
            Path(td, 'x5_resident.bin').write_bytes(blob)
            with cpu_qat_context(model, True, Path(td)):
                self.assertIn('_shared_c_head_linear', model.__dict__)
                self.assertIn('_opt_attention', model.blocks[0].attn.__dict__)
                self.assertEqual(model.rope.cos_cached[0, 63].item(), .25)
                self.assertEqual(model.rope.sin_cached[0, 63].item(), .75)
                with self.assertRaisesRegex(ValueError, 'exceeds'):
                    model.rope(5, model.rope.cos_cached.device)
            self.assertIs(model.rope.cos_cached, original)
        self.assertNotIn('_shared_c_head_linear', model.__dict__)
        self.assertNotIn('_opt_attention', model.blocks[0].attn.__dict__)

    def test_checkpoint_export_binding_allows_new_checkpoint_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            checkpoint, architecture = root / 'checkpoint.pt', root / 'architecture.json'
            checkpoint.write_bytes(b'new checkpoint')
            architecture.write_bytes(b'architecture')
            export, build = root / 'export', root / 'build'
            export.mkdir(); build.mkdir()
            (export / 'manifest.json').write_text('{"schema":"export"}')
            sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            ck_sha, export_sha, arch_sha = sha(checkpoint), sha(export / 'manifest.json'), sha(architecture)
            meta = {'checkpoint_sha256': ck_sha, 'export_manifest_sha256': export_sha, 'architecture_sha256': arch_sha}
            (build / 'manifest.json').write_text(json.dumps({'g3_runtime': {'trained_export': meta}}))
            verify_checkpoint_export_binding(checkpoint, export, build, architecture, ck_sha, export_sha)
            with self.assertRaisesRegex(ValueError, 'checkpoint/export binding'):
                verify_checkpoint_export_binding(checkpoint, export, build, architecture, '0' * 64, export_sha)
            meta['checkpoint_sha256'] = '0' * 64
            (build / 'manifest.json').write_text(json.dumps({'g3_runtime': {'trained_export': meta}}))
            with self.assertRaisesRegex(ValueError, 'oracle binding'):
                verify_checkpoint_export_binding(checkpoint, export, build, architecture, ck_sha, export_sha)

    def test_teacher_divergences_and_margin(self):
        a=np.array([[[1.,3.,2.],[0.,4.,2.]]],dtype=np.float32)
        b=np.array([[[1.,2.,3.],[0.,4.,2.]]],dtype=np.float32)
        r=compare(a,b,[{'id':'dev-1'}])
        self.assertEqual(r['max_abs'],1.)
        self.assertAlmostEqual(r['mean_abs'],1/3)
        self.assertEqual(r['top1_agreement'],.5)
        self.assertEqual(r['divergences'],[{'prompt':'dev-1','position':0,'trainer':1,'oracle':2,'trainer_margin':1.}])
    def test_bad_or_nan_outputs_fail(self):
        with self.assertRaises(ValueError): compare(np.ones((1,1,2)),np.zeros((1,2,2)),[{'id':'x'}])
        with self.assertRaises(ValueError): compare(np.ones((1,1,2)),np.array([[[float('nan'),0.]]]),[{'id':'x'}])

if __name__=='__main__': unittest.main()
