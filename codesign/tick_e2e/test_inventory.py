import unittest

from codesign.tick_e2e.inventory import Quantity, g3_layer_inventory


class InventoryTest(unittest.TestCase):
    def test_g3_geometry_and_novel_layer_count(self):
        transfers = g3_layer_inventory(5, 2)
        self.assertEqual(len(transfers), 20)
        self.assertEqual(sum(t.size.value for t in transfers), 13_786_880)
        self.assertEqual(len({t.id for t in transfers}), 20)
        self.assertEqual(len(g3_layer_inventory(5, 3)), 30)

    def test_validation(self):
        for dimensions in ((0, 2), (5, -1), (True, 2)):
            with self.assertRaises(ValueError):
                g3_layer_inventory(*dimensions)
        with self.assertRaises(ValueError):
            Quantity(1, 'byte', 'SIM-TICK', '')


if __name__ == '__main__':
    unittest.main()
