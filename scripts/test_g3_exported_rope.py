import struct
from types import SimpleNamespace

import numpy as np
import importlib.util
import sys
import types
from pathlib import Path
import torch

package = types.ModuleType('scripts')
package.__path__ = [str(Path(__file__).parent)]
sys.modules['scripts'] = package
spec = importlib.util.spec_from_file_location('g3_cpu_equivalence', Path(__file__).with_name('g3_cpu_equivalence.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
exported_rope_context = module.exported_rope_context


def test_exported_rope_binding_and_cleanup(tmp_path):
    cos = np.arange(64, dtype=np.float32).reshape(2, 32)
    sin = -cos
    data = bytearray(64)
    data[:8] = b'T64X5R01'
    for index, values in ((3, cos), (4, sin)):
        raw = values.astype('>f4').tobytes()
        struct.pack_into('>II', data, 16 + 8 * index, len(data), len(raw))
        data.extend(raw)
    (tmp_path / 'x5_resident.bin').write_bytes(data)
    rope = SimpleNamespace(cos_cached=torch.zeros(3, 64), sin_cached=torch.zeros(3, 64), max_seq_len=3)
    original = rope.cos_cached, rope.sin_cached
    model = SimpleNamespace(rope=rope)
    with exported_rope_context(model, tmp_path):
        actual_cos, actual_sin = rope.forward(2, 'cpu')
        np.testing.assert_array_equal(actual_cos.numpy(), np.concatenate((cos, cos), axis=1))
        np.testing.assert_array_equal(actual_sin.numpy(), np.concatenate((sin, sin), axis=1))
        try:
            rope.forward(3, 'cpu')
        except ValueError as exc:
            assert 'sequence exceeds' in str(exc)
        else:
            raise AssertionError('out-of-range sequence accepted')
    assert rope.cos_cached is original[0] and rope.sin_cached is original[1]
    assert rope.max_seq_len == 3 and not hasattr(rope, 'forward')


if __name__ == '__main__':
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        test_exported_rope_binding_and_cleanup(Path(tmp))
