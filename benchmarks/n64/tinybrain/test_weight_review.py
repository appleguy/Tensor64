"""Small review fixtures, independent of the V6 panel."""
import unittest
from weight_review import blinded, labels, paired_pvalue, score


def response(text,stop=True):
    return dict(text=text,stop=stop,ids=[2,7],forced=[2,7],changed=[],kl_sum=0)


class Review(unittest.TestCase):
    def test_reuse_only_with_same_prompt_final_and_stop(self):
        prior={"S":{"arms":{"Q8":response("<think>one</think>yes")}}}
        known=labels(prior,{"S":"A"})
        new={"S":{"arms":{"Q8":response("yes"),"X":response("<think>two</think>yes"),
                          "Y":response("yes",False)}}}
        self.assertEqual(list(blinded(new,known)),[("S","A",False,"yes",["Y"])])
        metrics=score(new,{"S":""},{"S":"A"},known)
        self.assertEqual((metrics["x_useful"],metrics["y_useful"]),(1,0))
        self.assertEqual(metrics["y_losses"],1)

    def test_no_leak_from_reasoning(self):
        rows={"S":{"arms":{"Q8":response("<think>unclosed answer")}}}
        self.assertEqual(score(rows,{"S":""},{"S":"A"})["q8_useful"],0)

    def test_paired_unit(self):
        self.assertEqual(paired_pvalue([2,2,0]),0.5)
        self.assertEqual(paired_pvalue([1,-1,0]),1)

    def test_bad_grade(self):
        rows={"S":{"arms":{"Q8":response("yes")}}}
        with self.assertRaises(AssertionError):
            labels(rows,{"S":"B"})

if __name__=="__main__":
    unittest.main()
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.21
