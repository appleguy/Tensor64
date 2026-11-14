import unittest

from experiments.teacher_transfer_v1.tokenizer_choice_v1.audit_answer_windows import contexts


class Characters:
    def encode(self, text, add_special_tokens=False):
        class Encoded:
            ids = [ord(c) + 9 for c in text]
        return Encoded()

    def decode(self, ids, skip_special_tokens=False):
        return ''.join(chr(i - 9) for i in ids)


class AnswerWindowsTest(unittest.TestCase):
    def test_chunk_start_stays_fixed_until_next_model_call(self):
        windows = contexts(Characters(), {'prompt': 'p', 'answer': 'abcd'}, context=6)
        # first=5, so first call starts at 0 and scores two answer tokens;
        # subsequent calls advance a single token once the window is full.
        self.assertEqual(windows[0][1], (('control', 0), ('control', 5),
                                        ('text', 'p'), ('control', 2), ('control', 6)))
        self.assertEqual(windows[1][1][-1], ('text', 'a'))
        self.assertEqual(windows[2][0], (('control', 3), ('control', 0)))
        self.assertEqual(windows[2][1][-1], ('text', 'ab'))
        self.assertEqual(windows[3][0], (('control', 0), ('control', 5)))

    def test_empty_answer_refused(self):
        with self.assertRaises(ValueError):
            contexts(Characters(), {'prompt': 'p', 'answer': ''})


if __name__ == '__main__':
    unittest.main()
