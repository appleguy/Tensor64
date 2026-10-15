"""Deterministic selection and score aggregation contracts; no weights or private assets."""
import unittest
from experiments.open_checkpoints.run_official_ifeval_mlx_v1 import sample_rows,_group_by_category
from experiments.open_checkpoints.analyze_ifeval_subsets_v1 import summarize,paired_bootstrap


class IFEvalRunnerTest(unittest.TestCase):
    def setUp(self):
        self.rows=[{"key":i,"prompt":str(i),"instruction_id_list":["keywords:existence"]}
                   for i in range(541)]

    def test_full_original_order(self):
        self.assertEqual(sample_rows(self.rows,0,1996),self.rows)
        self.assertEqual(sample_rows(self.rows,541,1996),self.rows)

    def test_subset_deterministic_and_no_answer_key_leakage(self):
        a=sample_rows(self.rows,120,1996)
        b=sample_rows(self.rows,120,1996)
        self.assertEqual(a,b)
        self.assertEqual(len(a),120)
        self.assertEqual([x["key"] for x in a],sorted(x["key"] for x in a))
        self.assertEqual(len({x["key"] for x in a}),120)
        self.assertNotEqual([x["key"] for x in a],
                            [x["key"] for x in sample_rows(self.rows,120,1997)])

    def test_invalid_limits_fail_closed(self):
        with self.assertRaises(ValueError):sample_rows(self.rows,-1,1996)
        with self.assertRaises(ValueError):sample_rows(self.rows,542,1996)

    def test_paired_score_counts_instructions_not_independent_rows(self):
        a=[{"prompt":"1","instruction_id_list":["keywords:existence","punctuation:no_comma"],
            "follow_instruction_list":[True,False],"follow_all_instructions":False},
           {"prompt":"2","instruction_id_list":["keywords:existence"],
            "follow_instruction_list":[True],"follow_all_instructions":True}]
        b=[{"prompt":"1","instruction_id_list":["keywords:existence","punctuation:no_comma"],
            "follow_instruction_list":[True,True],"follow_all_instructions":True},
           {"prompt":"2","instruction_id_list":["keywords:existence"],
            "follow_instruction_list":[False],"follow_all_instructions":False}]
        self.assertAlmostEqual(summarize(a)["instruction_strict"],2/3)
        self.assertAlmostEqual(summarize(a)["prompt_strict"],.5)
        x=paired_bootstrap(a,b,"instruction_strict",replicates=100)
        self.assertAlmostEqual(x["difference_a_minus_b"],0)
        self.assertEqual(x["n_paired_prompts"],2)
        self.assertEqual(x,paired_bootstrap(a,b,"instruction_strict",replicates=100))
        b[0]["prompt"]="changed"
        with self.assertRaises(ValueError):paired_bootstrap(a,b,replicates=100)

    def test_instruction_level_categories_count_repeated_ids(self):
        rows=[{"instruction_id_list":["keywords:existence","length_constraints:number_words",
                "keywords:existence"],"follow_instruction_list":[True,False,False]}]
        groups=_group_by_category(rows)
        self.assertEqual(groups["keywords"],[True,False])
        self.assertEqual(groups["length_constraints"],[False])
        self.assertEqual(set(groups),{"keywords","length_constraints"})


if __name__=="__main__":
    unittest.main()
