import unittest

from codesign.tick_e2e.inventory import Quantity, g3_layer_inventory, compile_g3_inventory


class InventoryTest(unittest.TestCase):
    def test_g3_geometry_and_novel_layer_count(self):
        transfers = g3_layer_inventory(5, 2)
        self.assertEqual(len(transfers), 20)
        self.assertEqual(sum(t.size.value for t in transfers), 13_786_880)
        self.assertEqual(len({t.id for t in transfers}), 20)
        self.assertEqual(len(g3_layer_inventory(5, 3)), 30)

    def test_components_reconcile_per_phase(self):
        compiled = compile_g3_inventory(5, 2, 2)
        self.assertEqual(len(compiled.components), 40)
        self.assertEqual(sum(x.size.value for x in compiled.components), 13_786_880)
        self.assertEqual(sum(x.size.value for x in compiled.transfers), 13_786_880)
        novel = compile_g3_inventory(5, 3, 2)
        self.assertEqual(len(novel.transfers), 30)
        self.assertFalse(hasattr(novel, 'duration'))
        with self.assertRaises(ValueError):
            compile_g3_inventory(5, 2, 3)

    def test_validation(self):
        for dimensions in ((0, 2), (5, -1), (True, 2)):
            with self.assertRaises(ValueError):
                g3_layer_inventory(*dimensions)
        with self.assertRaises(ValueError):
            Quantity(1, 'byte', 'SIM-TICK', '')


if __name__ == '__main__':
    unittest.main()
