import unittest
from .extract import SOURCE, extract


class ExtractTest(unittest.TestCase):
    def test_production_sequences_and_guards(self):
        text = SOURCE.read_text()
        arms = extract(text)
        self.assertEqual(arms['ka_vector_load'].count(' lqv '), 8)
        self.assertEqual(arms['ko_result_init'].count(' sqv '), 16)
        self.assertIn('li t0,511', arms['output_512'])
        self.assertIn('li t0,255', arms['output_256'])
        with self.assertRaises(ValueError):
            extract(text.replace(' sqv $v00,0,240,t0', ' nop', 1))
        with self.assertRaises(ValueError):
            extract(text.replace(' li t0,511\n move t1,zero\n jal DMAOut',
                                 ' li t0,255\n move t1,zero\n jal DMAOut', 1))
