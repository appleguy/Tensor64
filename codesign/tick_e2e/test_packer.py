import copy
import unittest

from codesign.tick_e2e.packer import inventory_overlay


class PackerTest(unittest.TestCase):
    def setUp(self):
        binding = dict(layout_id='a', tensor_id='weights', semantic_op_id='matmul',
            pack=dict(format='fixture', sha256='a' * 64),
            byte_range=dict(offset=16, length=32),
            quantization=dict(representation='fixture', group_size=2),
            packing=dict(slab_rows=2, slab_count=2, slab_bytes=16,
                         code_bytes_per_slab=12, order='row', alignment_bytes=16))
        self.doc = dict(schema_version=1, model_id='m', model_revision='r', bindings=[binding])

    def test_reconcile(self):
        result = inventory_overlay(self.doc, 'layout.json')
        self.assertEqual(result[0].size.value, 32)
        self.assertEqual(result[0].offset, 16)
        self.assertEqual(result[0].size.source, 'layout.json')
        self.assertEqual(inventory_overlay(self.doc, 'layout.json'), result)

    def test_refusals(self):
        with self.assertRaises(ValueError):
            inventory_overlay(self.doc, '')
        for key, value in [('slab_count', 3), ('slab_rows', 0), ('code_bytes_per_slab', 17)]:
            doc = copy.deepcopy(self.doc)
            doc['bindings'][0]['packing'][key] = value
            with self.assertRaises(ValueError):
                inventory_overlay(doc, 'layout.json')
        doc = copy.deepcopy(self.doc)
        second = copy.deepcopy(doc['bindings'][0]); second['layout_id'] = 'b'
        doc['bindings'].append(second)
        with self.assertRaises(ValueError):
            inventory_overlay(doc, 'layout.json')


if __name__ == '__main__':
    unittest.main()
