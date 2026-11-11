import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.tokenizer_identity import CONTROLS, EXPECTED, verify_identity


class Tokenizer:
    def __init__(self, bad=None):
        self.bad = bad
    def get_vocab_size(self, with_added_tokens=True):
        return 16383 if self.bad == 'size' else 16384
    def token_to_id(self, name):
        return 20 if self.bad == name else CONTROLS.index(name)


class IdentityTest(unittest.TestCase):
    def test_valid_and_mismatched(self):
        for arm, (sha, _) in EXPECTED.items():
            self.assertEqual(verify_identity(arm, sha, Tokenizer())['vocab_size'], 16384)
            for bad_sha, tok in [('f'*64, Tokenizer()), (sha, Tokenizer('size')),
                                 (sha, Tokenizer(CONTROLS[2]))]:
                with self.assertRaises(ValueError):
                    verify_identity(arm, bad_sha, tok)


if __name__ == '__main__':
    unittest.main()
