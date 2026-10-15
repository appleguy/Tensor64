"""Focused deterministic eval-harness tests; no GPU, no checkpoint required."""
import hashlib
import unittest
from experiments.open_checkpoints.eval_published_slm_v1 import select_stratified
from experiments.open_checkpoints.eval_published_slm_letters_v1 import prompt_and_answer, letter_prefix


class EvalPublishedSlmTest(unittest.TestCase):
    def test_heldout_sampling_deterministic_and_balanced(self):
        src=[{"id":f"{cat}-{j:03d}","category":cat,"answer_index":j%4} for cat in ("a","b","c")
             for j in range(12)]
        x=select_stratified(src,5)
        self.assertEqual(x,select_stratified(src,5))
        self.assertEqual(len(x),15)
        self.assertEqual({k:sum(t["category"]==k for t in x) for k in ("a","b","c")},
                         {"a":5,"b":5,"c":5})

    def test_letter_rotation_preserves_label_answer_identity(self):
        for n in (2,3,4,5):
            for correct in range(n):
                q={"id":f"m-{n}-{correct}","question":"Which is correct?",
                   "choices":[f"option-{i}" for i in range(n)],"answer_index":correct}
                prompt,idx,size,rotation=prompt_and_answer(q)
                self.assertEqual(size,n)
                self.assertEqual(idx,(correct-rotation)%n)
                self.assertIn(f"{chr(65+idx)}. option-{correct}",prompt)
                for i in range(n):
                    self.assertIn(f"{chr(65+i)}. option-{(i+rotation)%n}",prompt)
                self.assertTrue(prompt.endswith("\nAnswer:"))
                self.assertNotIn("The correct answer",prompt)

    def test_plain_letter_prompt_contains_one_answer_marker(self):
        q={"id":"fixed","question":"Question?", "choices":["Yes","No"],"answer_index":0}
        prompt,*_=prompt_and_answer(q)
        self.assertEqual(letter_prefix(None,prompt,"plain"),prompt)
        self.assertEqual(prompt.count("\nAnswer:"),1)

    def test_rotation_independent_of_correct_answer(self):
        src={"id":"one","question":"Q?","choices":["a","b","c","d"]}
        r={prompt_and_answer({**src,"answer_index":i})[3] for i in range(4)}
        self.assertEqual(len(r),1)

    def test_long_choices_are_not_modified(self):
        text="First possible answer. Second sentence."
        question={"id":"a","question":"Something?","choices":[text,"Other."],"answer_index":0}
        p,*_=prompt_and_answer(question)
        self.assertIn(text,p)

    def test_no_option_prefix_beyond_e(self):
        with self.assertRaises(ValueError):
            prompt_and_answer({"id":"bad","question":"?","choices":["a"]*6,"answer_index":0})


if __name__=="__main__":
    unittest.main()
