import unittest
from answer_tokens import extract, InvalidCompletion


def response(pieces):
    return {'content': ''.join(pieces), 'tokens': list(range(len(pieces))),
            'completion_probabilities': [{'id': i, 'token': p, 'top_logprobs': [
                {'id': k, 'logprob': -float(k + 1)} for k in range(32)]}
                for i, p in enumerate(pieces)]}


class AnswerTests(unittest.TestCase):
    def test_answer_only(self):
        x = extract(response(['<think>', 'reason', '</think>', ' Answer', '.']))
        self.assertEqual(x['thinking'], 'reason')
        self.assertEqual(x['answer_token_ids'], [3, 4])
        self.assertEqual(len(x['topk']), 2)

    def test_split_marker_across_tokens(self):
        self.assertEqual(extract(response(['reason</thi', 'nk>', ' yes']))['answer'], ' yes')

    def test_thinking_hidden_token_and_answer_alignment(self):
        r = response(['reason', '</think>', ' yes'])
        r['tokens'].insert(1, 999)
        x = extract(r)
        self.assertEqual(x['thinking_tokens'], 3)
        self.assertEqual(x['answer_token_ids'], [2])
        r['tokens'][-1] = 998
        with self.assertRaises(InvalidCompletion):
            extract(r)

    def test_mixed_marker_answer_token_fails_closed(self):
        with self.assertRaises(InvalidCompletion):
            extract(response(['reason', '</think> yes']))

    def test_missing_or_bad_probabilities(self):
        r = response(['reason', '</think>', ' yes'])
        r['completion_probabilities'][-1]['top_logprobs'].pop()
        with self.assertRaises(InvalidCompletion):
            extract(r)
        with self.assertRaises(InvalidCompletion):
            extract(response(['reason only']))


if __name__ == '__main__':
    unittest.main()
