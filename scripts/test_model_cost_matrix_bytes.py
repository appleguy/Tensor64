"""Portable regression cases for matrix-byte accounting."""
import unittest
from model_cost import matrix_bytes

class MatrixBytesTests(unittest.TestCase):
    def test_packing_and_scale_group_rounding(self):
        self.assertEqual(matrix_bytes(2,9,1,4,8,2),18)
        self.assertEqual(matrix_bytes(3,8,2,2,8,1),18)
    def test_zero_scale_bytes(self):
        self.assertEqual(matrix_bytes(3,9,2,4,8,0),30)
    def test_exact_large_integer_group_count(self):
        cols=2**53+1
        groups=(cols+6)//7
        expected=(cols+7)//8+groups*2
        self.assertEqual(matrix_bytes(1,cols,1,1,7,2),expected)
    def test_reject_nonpositive_dimensions_and_quantization(self):
        defaults=(2,9,1,4,8,2)
        for index in range(5):
            for invalid in (0,-1):
                values=list(defaults)
                values[index]=invalid
                with self.subTest(index=index,invalid=invalid):
                    with self.assertRaisesRegex(ValueError,"positive integer"):
                        matrix_bytes(*values)
    def test_reject_negative_scale_bytes(self):
        with self.assertRaisesRegex(ValueError,"nonnegative integer"):
            matrix_bytes(2,9,1,4,8,-1)
    def test_reject_noninteger_values(self):
        with self.assertRaises(ValueError):
            matrix_bytes(True,9,1,4,8,2)
        with self.assertRaises(ValueError):
            matrix_bytes(2,9,1,4.5,8,2)

if __name__=="__main__":
    unittest.main()
