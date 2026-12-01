from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'test_memory_projection_compose_v2.py').read_text()
source = source.replace('import hashlib\n', 'import hashlib\nimport math\nfrom test_engram_gate_v2 import scalar as gate_scalar\n')
source = source.replace('            width.Width.setUpClass()\n', '''            gate_lib = pathlib.Path(td) / 'gate.dylib'
            subprocess.run(['cc', '-std=c11', '-O2', '-ffp-contract=off', '-fno-fast-math',
                            '-Wall', '-Wextra', '-Werror', '-dynamiclib',
                            str(HERE / 'engram_gate_v2.c'), '-o', str(gate_lib)], check=True)
            gate_fn = c.CDLL(str(gate_lib)).sco340_engram_gate
            fp = P(c.c_float)
            gate_fn.argtypes = [fp, fp, fp, fp, fp, c.c_size_t, c.c_float, c.c_float, fp, fp, fp]
            gate_fn.restype = c.c_int
            width.Width.setUpClass()
''')
source = source.replace('                for i in range(n):\n                    values =', '''                ep = width.Width.lib.t64_q6_epilogue
                ep.argtypes = [c.c_int32, c.c_float, P(c.c_float)]
                ep.restype = c.c_bool
                for i in range(n):
                    actual, expected = [], []
                    values =''')
needle = '                        self.assertEqual(result.tolist(), scalar.scores(8, 512, bytes(packed), bytes(scale_bytes), expected_codes))\n'
replacement = '''                        ref = scalar.scores(8, 512, bytes(packed), bytes(scale_bytes), expected_codes)
                        self.assertEqual(result.tolist(), ref)
                        projected = np.empty(8, dtype=np.float32)
                        for j, score in enumerate(result):
                            val = c.c_float()
                            self.assertTrue(ep(int(score), q.scale, c.byref(val)))
                            projected[j] = val.value
                        f = np.float32
                        ref_float = np.array([f(f(s) * f(f(q.scale) / f(64))) for s in ref], dtype=f)
                        np.testing.assert_array_equal(projected.view(np.uint32), ref_float.view(np.uint32))
                        actual.append(projected)
                        expected.append(ref_float)
                    x, hg, kg = [rng.normal(size=8).astype(np.float32) for _ in range(3)]
                    scratch, gated = np.empty(8, np.float32), np.empty(8, np.float32)
                    gate = c.c_float()
                    eps, scale = np.float32(1e-6), np.float32(1 / math.sqrt(8))
                    self.assertEqual(gate_fn(*[k.ptr(a, c.c_float) for a in (x, *actual, hg, kg)],
                                             8, eps, scale, k.ptr(scratch, c.c_float),
                                             k.ptr(gated, c.c_float), c.byref(gate)), 0)
                    ref_out, ref_gate = gate_scalar(x, *expected, hg, kg, eps, scale)
                    np.testing.assert_allclose(gated, ref_out, rtol=2e-6, atol=2e-6)
                    self.assertLessEqual(abs(gate.value - float(ref_gate)), 1e-7)
'''
assert source.count(needle) == 1
source = source.replace(needle, replacement)
(root / 'test_memory_gate_compose_v2.py').write_text(source)
