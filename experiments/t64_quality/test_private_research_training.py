"""Private-research override must never become release approval or bypass data hashes."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

from experiments.t64_quality import audit_private_research_training as mod

AUTH=Path(__file__).resolve().parents[2]/"docs/research_notes/2026-10-11_owner_private_training_authorization_v1.json"

class ResearchAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.q=self.root/"queue.json";self.q.write_text('{"schema":"synthetic"}')
        self.a=self.root/"authorization.json"
        self.base=json.loads(AUTH.read_text())
        self.static={"static_checks_pass":True,"errors":[],"runtime_tokenizer":{"working":True}}
    def check(self, value=None, runtime_probe=True, static=None):
        self.a.write_text(json.dumps(value or self.base))
        with patch.object(mod,"static_audit",return_value=static or self.static) as mock:
            r=mod.authorize(self.q,self.a,runtime_probe=runtime_probe)
            mock.assert_called_once_with(self.q,probe_runtime=runtime_probe)
            return r
    def test_private_research_permitted_not_release(self):
        r=self.check()
        self.assertTrue(r["research_data_admitted"])
        self.assertFalse(r["release_provenance_cleared"])
        self.assertFalse(r["independent_validation_proven"])
        self.assertFalse(r["launch_authorized_by_this_audit"])
    def test_cannot_authorize_public_distribution(self):
        a=copy.deepcopy(self.base)
        a["release_policy"]["public_checkpoint_or_weights_authorized"]=True
        r=self.check(a)
        self.assertFalse(r["research_data_admitted"])
        self.assertTrue(any("public_checkpoint" in x for x in r["errors"]))
    def test_cannot_fabricate_provenance(self):
        a=copy.deepcopy(self.base)
        a["verification_claims"]["record_level_provenance_complete"]=True
        r=self.check(a)
        self.assertFalse(r["research_data_admitted"])
        self.assertTrue(any("fabricated" in x for x in r["errors"]))
    def test_no_scope_expansion_or_missing_source(self):
        a=copy.deepcopy(self.base)
        a["permitted_source_families"].pop()
        r=self.check(a)
        self.assertFalse(r["research_data_admitted"])
        self.assertIn("source-family scope mismatch",r["errors"])
    def test_checksum_failure_still_blocks_research(self):
        static={"static_checks_pass":False,"errors":["tokenizer SHA mismatch"],
                "runtime_tokenizer":{"working":True}}
        r=self.check(static=static)
        self.assertFalse(r["research_data_admitted"])
        self.assertIn("tokenizer SHA mismatch",r["errors"])
    def test_missing_or_failing_runtime_probe_blocks(self):
        static={"static_checks_pass":True,"errors":[],
                "runtime_tokenizer":{"working":False}}
        r=self.check(static=static)
        self.assertFalse(r["research_data_admitted"])
        self.assertTrue(any("runtime" in x for x in r["errors"]))
    def test_cannot_omit_frozen_eval_gate(self):
        a=copy.deepcopy(self.base)
        a["safeguards_to_retain"].remove(
            "never train on the immutable 120-case or 40-case evaluation")
        r=self.check(a)
        self.assertFalse(r["research_data_admitted"])
        self.assertTrue(any("safeguard" in x for x in r["errors"]))

if __name__=="__main__":unittest.main()
