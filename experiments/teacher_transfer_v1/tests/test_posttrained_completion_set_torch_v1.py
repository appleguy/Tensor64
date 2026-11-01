#!/usr/bin/env python3
"""CPU gold teacher-token completion-set mathematical + C1 forward-only tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import posttrained_completion_set_torch_v1 as cs


def toy(full:list[int],partial:list[int],gold:int,absolute:int):
    return {
      "student_absolute_global_position":absolute,
      "student_ordinary_gold_id":gold,
      "completion_ids":full,"progress_only_ids":partial,
      "compatible_union_size":len(full)+len(partial),
      "observed_gold_kind":("complete_one_step" if gold in full else "partial_progress"),
      "accepted_for_student_training":False,"source_role":"train",
      "teacher":"lfm-post","is_exact_cross_tokenizer_KL":False,
    }

class SetMath(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_log_mass_grouped_not_equal_probability_targets(self):
        torch.manual_seed(123)
        x=torch.randn(4,cs.VOCAB,requires_grad=True)
        r=[toy([5,6,7],[8,9],6,10),toy([200],[201],201,11)]
        loss,report=cs.student_event_set_loss(x,r,[0,1],mode="compatible")
        p=F.softmax(x.detach(),dim=-1)
        expected=(-torch.log(p[0,[5,6,7,8,9]].sum())
                  -torch.log(p[1,[200,201]].sum()))/2
        self.assertAlmostEqual(float(loss.detach()),float(expected),places=5)
        self.assertEqual(report.selected,2)
        loss.backward()
        self.assertEqual(x.grad[2].abs().sum().item(),0)
        self.assertGreater(x.grad[0].abs().sum().item(),0)
        self.assertGreater(x.grad[1].abs().sum().item(),0)

    def test_finite_difference_event_gradient(self):
        torch.manual_seed(22)
        x=torch.randn(1,cs.VOCAB,requires_grad=True)
        r=[toy([12,13],[14],12,3)]
        loss,receipt=cs.student_event_set_loss(x,r,[0],mode="strict")
        loss.backward()
        grad=x.grad.detach().clone()
        with torch.no_grad():
            delta=1e-3
            for idx in (12,13,14,254):
                xp=x.detach().clone();xm=x.detach().clone()
                xp[0,idx]+=delta;xm[0,idx]-=delta
                lp=cs.student_event_set_loss(xp,r,[0],mode="strict")[0]
                lm=cs.student_event_set_loss(xm,r,[0],mode="strict")[0]
                self.assertAlmostEqual(float((lp-lm)/(2*delta)),
                                       float(grad[0,idx]),delta=1e-3)
        self.assertEqual(receipt.selected,1)
        self.assertEqual(receipt.excluded_partial,0)

    def test_strict_excludes_partial_and_compatible_can_include_it(self):
        x=torch.randn(2,cs.VOCAB)
        rows=[toy([15],[16],16,1),toy([17],[18],17,2)]
        strict,rs=cs.student_event_set_loss(x,rows,[0,1],mode="strict")
        compatible,rc=cs.student_event_set_loss(x,rows,[0,1],mode="compatible")
        self.assertTrue(torch.isfinite(strict))
        self.assertTrue(torch.isfinite(compatible))
        self.assertEqual(rs.selected,1)
        self.assertEqual(rs.excluded_partial,1)
        self.assertEqual(rc.selected,2)
        with self.assertRaises(ValueError):
            cs.student_event_set_loss(x,rows[:1],[0],mode="strict")

    def test_spurious_special_or_wrong_gold_fails_closed(self):
        good=toy([5,6],[7],5,0)
        for error in [
            {**good,"completion_ids":[0,5,6],"compatible_union_size":4},
            {**good,"student_ordinary_gold_id":10},
            {**good,"accepted_for_student_training":True},
            {**good,"is_exact_cross_tokenizer_KL":True},
            {**good,"source_role":"selection"},
            {**good,"completion_ids":[5,5],"compatible_union_size":3},
            {**good,"progress_only_ids":[6,7]},
        ]:
            with self.subTest(error=error):
                with self.assertRaises(ValueError):
                    cs.validate_rows([error])
        with self.assertRaises(ValueError):
            cs.validate_rows([good,good])

    def test_combined_loss_honors_user_and_eos(self):
        x=torch.randn(4,cs.VOCAB,requires_grad=True)
        labels=torch.tensor([-100,5,6,0],dtype=torch.long)
        good=[toy([5],[8],5,1),toy([6],[9],6,2)]
        loss,report=cs.verified_ce_plus_completion(
            x,labels,good,[1,2],mode="strict",weight=0.1)
        self.assertEqual(report["dose"],2)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(float(x.grad[0].abs().sum()),0.)
        self.assertGreater(float(x.grad[3].abs().sum()),0.)
        with self.assertRaises(ValueError):
            cs.verified_ce_plus_completion(x,labels,
                 [toy([0,5],[8],0,3)],[3],weight=0.1)
        ctrl,metrics=cs.verified_ce_plus_completion(
            x,labels,good,[1,2],weight=0)
        self.assertEqual(metrics["dose"],0)
        self.assertTrue(torch.allclose(ctrl,F.cross_entropy(x,labels,ignore_index=-100)))

class ActualSourceBoundSets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=os.getenv("T64_INSTRUCTION_ROOT")
        c1=os.getenv("T64_C1_SOURCE")
        if not root or not c1:raise unittest.SkipTest("private source data missing")
        cls.r=Path(root)
        cls.c1=Path(c1)

    def test_exact_completion_set_counts_and_hash_identity(self):
        for slug,revision,total,strict,partial in [
            ("nemotron-post","a9904d24bcc1d289a1950fa9d2b978c47cf903b9",54,40,14),
            ("lfm-post","5dd22602c2e9f6a097b1de4c4efe0658b605015c",47,38,9),
        ]:
            with self.subTest(model=slug):
                d=self.r/f"c1-completion-{slug}-001"
                rows=cs.read_hashbound_completion_set(d,revision)
                self.assertEqual(len(rows),total)
                self.assertEqual(sum(x["observed_gold_kind"]=="complete_one_step" for x in rows),strict)
                self.assertEqual(sum(x["observed_gold_kind"]=="partial_progress" for x in rows),partial)
                self.assertEqual(len({x["student_absolute_global_position"] for x in rows}),total)
                self.assertTrue(all(x["teacher_remaining_length_bytes"]>=1 for x in rows))
                # No logits from actual teacher have been received.
                manifest=json.loads((d/"MANIFEST.json").read_text())
                self.assertFalse(manifest["teacher_conditional_distribution_measured"])
                self.assertFalse(manifest["student_training_approved"])
                with self.assertRaises(ValueError):
                    cs.read_hashbound_completion_set(d,"NOT_ACTUAL_CHECKPOINT")

    def test_real_c1_21_doc_forward_only_student_completion_sets(self):
        # This is an INTEGRATION smoke: source C1 train-only but no optimizer
        # and no model checkpoint. A tiny random T64CSHybrid head is used.
        from experiments.t64_quality.t64cs_hybrid import T64CSConfig,T64CSHybrid
        import posttrained_c1_scoring_requests_v1 as c1
        proof,records,spans,ids,flags=c1.checked_input(self.c1)
        torch.manual_seed(20261101)
        cfg=T64CSConfig(vocab_size=16384,d_model=32,n_heads=2,n_kv_heads=1,
            head_dim=16,max_seq_len=256,n_physical_layers=1,loops=2,
            shared_ffn_hidden=64,num_experts=2,expert_ffn_hidden=32,
            top_k=1,use_moe=False,use_engram=False,head_rank=16,
            head_tied_input=False)
        model=T64CSHybrid(cfg).cpu().eval()
        for slug,revision,expected_strict,expected_all in [
            ("nemotron-post","a9904d24bcc1d289a1950fa9d2b978c47cf903b9",40,54),
            ("lfm-post","5dd22602c2e9f6a097b1de4c4efe0658b605015c",38,47),
        ]:
            rows=cs.read_hashbound_completion_set(self.r/f"c1-completion-{slug}-001",revision)
            count_strict=count_all=total_ce=0
            with torch.no_grad():
                for span in spans:
                    start,end=span["start"],span["end"]
                    own=[r for r in rows if start<r["student_absolute_global_position"]<end]
                    if not own:continue
                    source_x=torch.tensor(ids[start:end-1],dtype=torch.long)[None,:]
                    labels=torch.tensor(ids[start+1:end],dtype=torch.long)
                    mask=torch.tensor(list(flags[start+1:end]),dtype=torch.uint8).bool()
                    labels[~mask]=-100
                    self.assertEqual(int((labels!=-100).sum()),span["assistant_target_tokens"])
                    positions=[r["student_absolute_global_position"]-start-1 for r in own]
                    score=model(source_x)[0][0]
                    v_s,rec_s=cs.verified_ce_plus_completion(
                          score,labels,own,positions,mode="strict",weight=0.1)
                    v_c,rec_c=cs.verified_ce_plus_completion(
                          score,labels,own,positions,mode="compatible",weight=0.1)
                    self.assertTrue(torch.isfinite(v_s))
                    self.assertTrue(torch.isfinite(v_c))
                    count_strict+=rec_s["dose"]
                    count_all+=rec_c["dose"]
                    total_ce+=int((labels!=-100).sum())
            self.assertEqual(count_strict,expected_strict)
            self.assertEqual(count_all,expected_all)
            self.assertLessEqual(total_ce,733)
            self.assertEqual(proof["assistant_target_positions"],733)

if __name__=="__main__":
    unittest.main()
