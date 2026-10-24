#!/usr/bin/env python3
"""CPU-only adversarial witness against treating common byte boundaries as exact
cross-tokenizer soft labels. Reads repository marginal_next; no weights, GPU, private
data or repository modifications. Run using Tensor64/.venv/bin/python -B.
"""
from __future__ import annotations
import ast
import math
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, models

ROOT=Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/"experiments/teacher_transfer_v1"))
from marginalization_fixture import build_prefix_index, marginal_next, _normalise
from tt_common import load_tokenizer

def make_student(merge: bool) -> Tokenizer:
    vocabulary={"a":0,"b":1,"ab":2,"<unk>":3}
    return Tokenizer(models.BPE(vocab=vocabulary,merges=[("a","b")] if merge else [],
                               unk_token="<unk>"))

def teacher_first_piece(teacher_support, probs, student):
    """Repository's marginal_next at a teacher boundary using isolated decomposition.
    Teacher output-token IDs here are toy IDs, not student IDs."""
    decomposition={tid:tuple(student.encode(s,add_special_tokens=False).ids)
                   for tid,s in teacher_support.items()}
    mass, end, total=marginal_next(np.array(probs,float),decomposition,
                                  build_prefix_index(decomposition),())
    assert end==0 and abs(total-1)<1e-10
    return {k:v for k,v in _normalise(mass).items() if v>0}

class CrossBoundaryRetokenization(unittest.TestCase):
    def test_merge_can_break_exactness_even_with_shared_byte_end(self):
        student=make_student(merge=True)
        # Teacher has vocabulary only {a,b}, and ALWAYS generates the sequence a,b.
        # Teacher conditional after BOS: P(a)=1. After a: P(b)=1. EOS follows.
        # Student BPE recodes the final decoded text "ab" as a single token "ab".
        # The student token ends at byte 2, also a teacher token end: boundary coverage 1/1.
        self.assertEqual(student.encode("ab",add_special_tokens=False).ids,[2])
        isolated=[student.encode(z,add_special_tokens=False).ids[0] for z in ("a","b")]
        self.assertEqual(isolated,[0,1])
        self.assertNotEqual(isolated,student.encode("ab",add_special_tokens=False).ids)
        p1=teacher_first_piece({0:"a",1:"b"},[1.0,0.0],student)
        exact_text_induced={2:1.0}
        tv=0.5*sum(abs(p1.get(i,0)-exact_text_induced.get(i,0))
                   for i in range(student.get_vocab_size()))
        self.assertEqual(p1,{0:1.0})
        self.assertAlmostEqual(tv,1.0)
        self.assertNotIn(2,p1)
        print(f"COUNTEREXAMPLE: teacher boundary shared; P1=[a:1], text recoding=[ab:1], TV={tv:.1f}")

    def test_without_cross_boundary_merge_this_specific_mismatch_disappears(self):
        student=make_student(merge=False)
        self.assertEqual(student.encode("ab",add_special_tokens=False).ids,[0,1])
        p1=teacher_first_piece({0:"a",1:"b"},[1.,0.],student)
        self.assertEqual(p1,{0:1.0})

    def test_repository_p1_source_maps_teacher_a_to_student_a_not_ab(self):
        # Exercise the actual unchanged kd_cache_v1.build_projection function via AST.
        # Source imports torch at module scope; AST avoids needing torch on CPU-only host.
        src=ROOT/"experiments/teacher_transfer_v1/kd_cache_v1.py"
        original=next(n for n in ast.parse(src.read_text()).body
                      if isinstance(n,ast.FunctionDef) and n.name=="build_projection")
        ns={"np":np, "SubsetMap":object, "load_tokenizer":load_tokenizer}
        exec(compile(ast.Module(body=[original],type_ignores=[]),str(src),"exec"),ns)
        student=make_student(merge=True)
        teacher=Tokenizer(models.BPE(vocab={"a":0,"b":1,"<unk>":2},
                                     merges=[],unk_token="<unk>"))
        task_dir=Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="p1_toy_",dir=task_dir) as tempdir:
            tp=Path(tempdir)/"teacher.json"
            sp=Path(tempdir)/"student.json"
            teacher.save(str(tp)); student.save(str(sp))
            # Fake SubsetMap.exact[student_id] = teacher_id when exact vocab string.
            m=SimpleNamespace(exact=[0,1,-1,2])
            p1=ns["build_projection"](m,tp,sp,logits_dim=3)
        self.assertEqual(int(p1[teacher.token_to_id("a")]),student.token_to_id("a"))
        self.assertNotEqual(int(p1[teacher.token_to_id("a")]),
                            student.encode("ab",add_special_tokens=False).ids[0])

    def test_boundary_coverage_metric_misses_cross_boundary_retokenization(self):
        student=make_student(merge=True)
        # Teacher text a,b: ends = [1,2]; student "ab" ends = [2].
        teacher_ends={1,2}
        student_ends={len("ab".encode())}
        self.assertTrue(student_ends <= teacher_ends)
        self.assertEqual(len(student_ends & teacher_ends)/len(student_ends),1.0)
        # Nevertheless the full teacher-induced decoded-text first token is "ab"
        # and the first-piece target is "a", established in test 1.

    @unittest.expectedFailure
    def test_invalid_exactness_equivalence_must_not_be_assumed(self):
        # Deliberately false proposition encoded as XFAIL (no repository change).
        # Full student retokenization cannot be reconstructed from only teacher next-token softmax.
        student=make_student(merge=True)
        p1=teacher_first_piece({0:"a",1:"b"},[1.,0.],student)
        self.assertEqual(p1,{student.encode("ab",add_special_tokens=False).ids[0]:1.0})

if __name__=="__main__":
    unittest.main(verbosity=2)
