import unittest

from codesign.tick_e2e.architecture import Architecture, Asset, Packing, layer_transfers
from codesign.tick_e2e.inventory import g3_layer_inventory


class ArchitectureTest(unittest.TestCase):
    def setUp(self):
        self.p = Packing(2, 1, 'packer.py:pack', 'SOURCE')
        self.arch = Architecture(5, 2, 2, (
            Asset('weights', (16, 16), self.p),
            Asset('heap', (128,), self.p, 'heap'),
            Asset('buffer', (64,), self.p, 'heap_member', 'heap'),
        ), 'architecture.json')

    def test_roundtrip_and_heap(self):
        self.assertEqual(Architecture.from_json(self.arch.to_json()), self.arch)
        self.assertEqual(self.arch.totals(), {'backing': 128, 'heap': 64, 'heap_member': 32})

    def test_validation(self):
        for f in (lambda: Packing(2, 1, '', 'SOURCE'),
                  lambda: Asset('a', (3,), self.p),
                  lambda: Asset('a', (0,), self.p),
                  lambda: Architecture(1, 1, 2, (), ''),
                  lambda: Architecture(1, 1, 2, (Asset('m', (2,), self.p, 'heap_member', 'x'),), 'src'),
                  lambda: Architecture.from_json('{"schema":"x","schema":"y"}')):
            with self.assertRaises(ValueError):
                f()

    def test_g3_and_new_layer_count(self):
        source = g3_layer_inventory(1, 1)
        phase = [t.size for t in source]
        transfers = layer_transfers(self.arch, *phase)
        self.assertEqual(len(transfers), 20)
        self.assertEqual(sum(x.size.value for x in transfers), 13786880)
        novel = Architecture(5, 3, 2, self.arch.assets, self.arch.source)
        self.assertEqual(len(layer_transfers(novel, *phase)), 30)
        with self.assertRaises(ValueError):
            layer_transfers(Architecture(1, 1, 3, (), 'src'), *phase)


if __name__ == '__main__':
    unittest.main()
