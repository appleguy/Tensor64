"""Cross-host comparison gates: unidentical persona bins prevent causal conclusions."""
from __future__ import annotations
import copy, json, unittest
from experiments.t64_quality import audit_training_pair_equivalence as audit

class TrialEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snap=json.loads(audit.SNAPSHOT.read_text())
        cls.queue=json.loads(audit.QUEUE.read_text())
    def test_observed_shared_kv_pilots_are_confounded(self):
        v=audit.audit(self.snap,self.queue,"pilot10k_p0_hybrid_nr",
                      "pilot10k_p3_kvshare_nr","kv_share_loops")
        self.assertEqual(v["actual_architecture_differences"],
                         {"kv_share_loops":[False,True]})
        self.assertFalse(v["synthetic_persona_hashes_equal"])
        self.assertFalse(v["training_comparability_pass"])
        self.assertIn("synthetic persona training token bytes differ",v["reasons_blocked"])
        self.assertFalse(v["independent_validation_verified"])
        self.assertFalse(v["launch_authorized"])
    def test_observed_engram_ablation_is_confounded(self):
        v=audit.audit(self.snap,self.queue,"t64cs_hybrid_50k_nr_20261011",
                      "t64cs_ablate_noengram_50k_nr_20261011","use_engram")
        self.assertEqual(v["actual_architecture_differences"],
                         {"use_engram":[True,False]})
        self.assertFalse(v["training_comparability_pass"])
    def test_fake_equal_persona_does_not_imply_approved_quality(self):
        data=copy.deepcopy(self.snap)
        a=next(x for x in data["runs"] if x["name"]=="pilot10k_p0_hybrid_nr")
        b=next(x for x in data["runs"] if x["name"]=="pilot10k_p3_kvshare_nr")
        b["persona_bin_sha256"]=a["persona_bin_sha256"]
        v=audit.audit(data,self.queue,a["name"],b["name"],"kv_share_loops")
        self.assertTrue(v["training_comparability_pass"])
        self.assertFalse(v["independent_validation_verified"])
        self.assertFalse(v["source_rights_cleared_for_new_training"])
        self.assertFalse(v["launch_authorized"])
    def test_wrong_data_digest_fails_closed(self):
        data=copy.deepcopy(self.snap)
        data["dataset_sha256"]["train_fineweb.bin"]="f"*64
        with self.assertRaisesRegex(ValueError,"mismatch"):
            audit.audit(data,self.queue,"pilot10k_p0_hybrid_nr",
                        "pilot10k_p3_kvshare_nr","kv_share_loops")
    def test_wrong_architecture_change_fails(self):
        v=audit.audit(self.snap,self.queue,"pilot10k_p0_hybrid_nr",
                      "pilot10k_p3_kvshare_nr","use_engram")
        self.assertFalse(v["training_comparability_pass"])
        self.assertTrue(any("architectural" in s for s in v["reasons_blocked"]))
    def test_final_run_completed_checkpoint_integrity(self):
        r=next(x for x in self.snap["runs"] if x["name"]=="t64cs_ablate_noengram_50k_nr_20261011")
        self.assertEqual(r["steps"],50000)
        self.assertEqual(r["tokens_seen"],409600000)
        self.assertEqual(r["checkpoint_sha256"],
                         "67a168ee96c2be831988fdae8264c1a946c7aabac226d30083522eea71842beb")
if __name__=="__main__":unittest.main()
