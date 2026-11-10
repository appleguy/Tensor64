import struct
import unittest

from scripts import build_heldout_x5_v6 as packer
from scripts.g3_resident_manifest import inspect


class ManifestTest(unittest.TestCase):
    def test_actual_packer_and_exact_tail(self):
        old = packer.base.MAT_SHAPE.copy()
        try:
            packer.base.MAT_SHAPE.update(wg=(704, 512), wu=(704, 512), wd=(512, 704))
            sections = {}
            for layer in range(2):
                for name, (rows, cols) in packer.base.MAT_SHAPE.items():
                    sections[f'L{layer}.{name}.codes'] = bytes([layer + 1]) * (rows * cols // 2)
                    sections[f'L{layer}.{name}.scales'] = bytes([layer + 3]) * ((rows // 8) * ((cols + 63) // 64) * 2)
            sections['attn_norm'] = b'A' * 4096
            sections['ffn_norm'] = b'B' * 4096
            sections['step_embed'] = b'C' * 8192
            blob = packer.make_group_blob(sections, 0, 2, 64)
            result = inspect(blob, 704, 2, 64)
            for layer in result['layers']:
                start = layer['norm_step_offset']
                self.assertEqual(blob[start:start + layer['norm_step_bytes']], b'A'*2048 + b'B'*2048 + b'C'*4096)
                self.assertEqual(layer['shared_suffix_end'], start)
            self.assertIsNone(result['physical_bytes_omitted'])
            with self.assertRaises(ValueError):
                inspect(blob, 704, 3, 64)
            broken = bytearray(blob)
            struct.pack_into('>I', broken, 24, 64)
            with self.assertRaises(ValueError):
                inspect(broken, 704, 2, 64)
        finally:
            packer.base.MAT_SHAPE.clear()
            packer.base.MAT_SHAPE.update(old)


if __name__ == '__main__':
    unittest.main()
