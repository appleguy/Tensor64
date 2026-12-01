"""Derive an integer-gate composition test from the preserved scalar-address fixture."""
from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / 'test_memory_gate_scalar_address_v2.py').read_text()
changes = [
    ('from test_engram_gate_v2 import scalar as gate_scalar',
     'from test_engram_gate_q30_v2 import scalar as gate_scalar'),
    ("str(HERE / 'engram_gate_v2.c'), '-o', str(gate_lib)",
     "*(str(HERE / name) for name in ('engram_gate_integer_v2.c', 'sigmoid_q30_v2.c', "
     "'router_input_bits_v2.c', 'router_q30_core_v2.c', 'sqrt_f32_v2.c')), '-o', str(gate_lib)"),
    ('.sco340_engram_gate\n', '.sco340_engram_gate_integer\n'),
    ('gate_scalar(x, *expected, hg, kg, eps, scale)', 'gate_scalar([x, *expected, hg, kg], eps, scale)'),
    ('np.testing.assert_allclose(gated, ref_out, rtol=2e-6, atol=2e-6)\n                    self.assertLessEqual(abs(gate.value - float(ref_gate)), 1e-7)',
     'np.testing.assert_array_equal(gated.view(np.uint32), ref_out.view(np.uint32))\n                    self.assertEqual(np.float32(gate.value).view(np.uint32), ref_gate.view(np.uint32))'),
]
for old, new in changes:
    if source.count(old) != 1:
        raise ValueError(f'expected one occurrence: {old!r}')
    source = source.replace(old, new)
(root / 'test_memory_gate_integer_compose_v2.py').write_text(source)
