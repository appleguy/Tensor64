import unittest
from extract import SOURCE, extract

class TestExtract(unittest.TestCase):
    def test_extract(self):
        b = extract(SOURCE.read_text())
        self.assertEqual(len(b), 5)
        self.assertIn("attention_chunk", b)
        self.assertIn("ka_vector_load", b)
        self.assertIn("ko_result_init", b)
        self.assertIn("output_256", b)
        self.assertIn("output_512", b)

if __name__ == "__main__":
    unittest.main()
