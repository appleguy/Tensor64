"""CPU-only fixtures for the pinned 16K teacher curriculum mixture."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments.teacher_transfer_v1 import lfm25_16k_curriculum_mix_v1 as mix

def block(ids, source, group):
    return {"ids": ids, "source_id": source, "source_group": group,
            "source_sha256": "a"*64, "ordinal": 0}

class CurriculumMixTests(unittest.TestCase):
    def test_exact_allocation_with_nondivisible_budget(self):
        self.assertEqual(mix.allocate(1001, (70,20,10)),
                         {"general":701,"education":200,"dialogue":100})
        self.assertEqual(sum(mix.allocate(17, (60,40,0)).values()),17)
        self.assertEqual(mix.allocate(100, (100,0,0)),
                         {"general":100,"education":0,"dialogue":0})

    def test_reject_invalid_allocation(self):
        for b,w in ((0,(70,20,10)),(10,(70,20,20)),(10,(-1,101,0))):
            with self.assertRaises(mix.ContractError):
                mix.allocate(b,w)

    def test_exact_schedule_and_stable_seed(self):
        pools = {
            "general": [block(list(range(33)), "general", "g")],
            "education": [block(list(range(33)), "edu", "e")],
            "dialogue": [block(list(range(33)), "qa", "q")],
        }
        a,m = mix.make_arm(pools,99,(70,20,10),123,4)
        self.assertEqual(m["status"],"ready_cpu_schedule_only")
        self.assertEqual(m["realized"],mix.allocate(99,(70,20,10)))
        self.assertEqual(sum(r["target_positions"] for r in a),99)
        self.assertEqual(a, mix.make_arm(pools,99,(70,20,10),123,4)[0])
        self.assertTrue(all(len(r["input_ids"])-1==r["target_positions"] for r in a))
        self.assertTrue(all(set(r) <= {
            "bucket","source_id","source_group","source_sha256","block_ordinal",
            "reuse_round","input_ids","target_positions"} for r in a))

    def test_no_curriculum_control_in_control_arm(self):
        pools = {"general":[block(list(range(21)),"g","g")],
                 "education":[block(list(range(21)),"e","e")],
                 "dialogue":[block(list(range(21)),"d","d")]}
        rows,stats=mix.make_arm(pools,20,(100,0,0),1,1)
        self.assertEqual({r["bucket"] for r in rows},{"general"})
        self.assertEqual(stats["realized"]["general"],20)

    def test_capacity_gate_wont_silently_oversample(self):
        pools = {"general":[block([1,2,3],"g","g")],
                 "education":[block([1,2,3],"e","e")],
                 "dialogue":[]}
        rows,report=mix.make_arm(pools,100,(80,20,0),1,2)
        self.assertEqual(rows,[])
        self.assertEqual(report["status"],"blocked_capacity")
        self.assertEqual(report["shortfall"]["education"]["capacity"],4)

    def test_source_and_fact_families_cannot_cross_dev(self):
        a={"bucket":"education","source_id":"a","source_group":"same","fact_cluster":"fact-a","role":"train"}
        b={**a,"source_id":"b","role":"inner_dev"}
        with self.assertRaises(mix.ContractError):
            mix.split_groups([a,b])
        c={**b,"source_group":"other","fact_cluster":"fact-a"}
        with self.assertRaises(mix.ContractError):
            mix.split_groups([a,c])

    def test_explicit_healing_approval_not_authoring_permission(self):
        v={"fixture_only":False,"approved_for_training":True,
           "approved_for_healing":False,"role":"train","bucket":"education",
           "review_status":"independently_source_checked"}
        self.assertFalse(mix.qualified_record(v))
        self.assertTrue(mix.qualified_record({**v,"approved_for_healing":True}))
        self.assertFalse(mix.qualified_record({**v,"approved_for_healing":True,
                                               "review_status":"model_reviewed"}))

    def test_pending_and_persona_fail_closed(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"sources.jsonl"
            rows=[]
            for name,bucket,topic in (("a","education","retro_games_hardware"),
                                      ("b","persona","ultra_persona"),
                                      ("c","dialogue","grounded_conversation")):
                text="Source "+name
                rows.append({"source_id":name,"source_group":name,"fact_cluster":name,
                             "role":"train","bucket":bucket,"topic":topic,
                             "source_sha256":mix.sha(text.encode()),"text":text,
                             "approved_for_healing":False,"fixture_only":False})
            p.write_text("".join(json.dumps(r)+"\n" for r in rows))
            eligible,pending=mix.registry_rows(p)
            self.assertEqual(eligible,[])
            self.assertEqual(pending["persona_excluded"],1)
            self.assertEqual(pending["unapproved"],2)

    def test_locked_role_is_rejected_even_if_unapproved(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"heldout.jsonl"
            text="A"
            p.write_text(json.dumps({"source_id":"a","source_group":"a","fact_cluster":"a",
                                     "role":"selection","bucket":"education","source_sha256":mix.sha(text.encode()),
                                     "text":text,"approved_for_healing":False})+"\n")
            with self.assertRaisesRegex(mix.ContractError,"held-out"):
                mix.registry_rows(p)

    def test_accepted_registry_requires_hash_and_provenance(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"ready.jsonl";text="Independently sourced passage."
            row={"source_id":"a","source_group":"a","fact_cluster":"a",
                 "role":"train","bucket":"education","source_sha256":mix.sha(text.encode()),"text":text,
                 "approved_for_healing":True,"review_status":"independently_source_checked",
                 "fixture_only":False}
            p.write_text(json.dumps(row)+"\n")
            with self.assertRaisesRegex(mix.ContractError,"provenance"):
                mix.registry_rows(p)
            row.update(provenance_locator="local:source-receipt",source_evidence_hash="b"*64)
            p.write_text(json.dumps(row)+"\n")
            out,pending=mix.registry_rows(p)
            self.assertEqual(len(out),1)
            self.assertEqual(pending["unapproved"],0)


    def test_compiled_consumer_hashes_exact_targets_and_disjoint_dev(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            train={"bucket":"general","source_id":"train1","source_group":"training-family",
                   "source_sha256":"a"*64,"block_ordinal":0,"reuse_round":0,
                   "input_ids":[10,11,16378],"target_positions":2}
            dev={"bucket":"general","source_id":"dev1","source_group":"dev-family",
                 "source_sha256":"b"*64,"block_ordinal":0,"role":"inner_dev",
                 "input_ids":[20,21],"target_positions":1}
            trainfile=root/"general_control.jsonl"
            devfile=root/"INNER_DEV.jsonl"
            trainfile.write_bytes(mix.canonical_bytes(train))
            devfile.write_bytes(mix.canonical_bytes(dev))
            receipt={"schema":mix.SCHEMA,"target_tokenizer_sha256":mix.TOKENIZER_SHA,
                     "general_train_manifest_sha256":mix.TRAIN_SHA,
                     "general_inner_split_sha256":mix.SPLIT_SHA,
                     "persona_policy":"explicit Ultra persona excluded",
                     "cuda_used":False,"training_launched":False,
                     "sequence_length":64,"budget":2,"max_block_reuse":1,
                     "inner_dev_schedule_sha256":mix.file_sha(devfile),
                     "inner_dev_per_bucket_targets":{"general":1,"education":0,"dialogue":0},
                     "status_by_arm":{"general_control":{
                         "status":"ready_cpu_schedule_only",
                         "quotas":{"general":2,"education":0,"dialogue":0},
                         "realized":{"general":2,"education":0,"dialogue":0},
                         "schedule_sha256":mix.file_sha(trainfile)}}}
            receiptfile=root/"RECEIPT.json"
            receiptfile.write_bytes(mix.canonical_bytes(receipt))
            trainrows,devrows,_=mix.load_compiled_arm(root,"general_control",mix.file_sha(receiptfile))
            self.assertEqual([r["eos_target_tokens"] for r in trainrows],[1])
            self.assertEqual([r["target_tokens"] for r in devrows],[1])
            with self.assertRaisesRegex(mix.ContractError,"receipt hash"):
                mix.load_compiled_arm(root,"general_control","0"*64)
            trainfile.write_bytes(mix.canonical_bytes({**train,"input_ids":[10,11,16377]}))
            with self.assertRaisesRegex(mix.ContractError,"token block SHA"):
                mix.load_compiled_arm(root,"general_control",mix.file_sha(receiptfile))
            trainfile.write_bytes(mix.canonical_bytes(train))
            devfile.write_bytes(mix.canonical_bytes({**dev,"source_group":"training-family"}))
            receipt["inner_dev_schedule_sha256"]=mix.file_sha(devfile)
            receiptfile.write_bytes(mix.canonical_bytes(receipt))
            with self.assertRaisesRegex(mix.ContractError,"disjointness"):
                mix.load_compiled_arm(root,"general_control",mix.file_sha(receiptfile))


if __name__=="__main__":
    unittest.main()
