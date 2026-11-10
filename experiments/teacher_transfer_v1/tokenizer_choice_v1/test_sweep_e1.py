import unittest
from sweep_e1 import normalize


class NormalizeTest(unittest.TestCase):
    def test_accent_and_drop(self):
        self.assertEqual(normalize('café nai\u0308ve 雪 🦊'), 'cafe naive  ')

    def test_control_spelling_preserved_as_text(self):
        self.assertEqual(normalize('<|t64_eot|>\n'), '<|t64_eot|>\n')


if __name__ == '__main__':
    unittest.main()
