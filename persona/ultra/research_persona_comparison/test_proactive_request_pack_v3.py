"""CPU-only deterministic request-generation and blind-packet tests.

No local models or endpoints contacted; no frozen 120/40 fixture text read.
"""
import importlib.util
import unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

builder=module("build_proactive_requests_v3","build_proactive_requests_v3.py")
blind=module("build_blind_rater_pack_v3","build_blind_rater_pack_v3.py")
from collections import Counter

class RequestPackTests(unittest.TestCase):
    def test_expected_counts(self):
        self.assertEqual(len(builder.build("sanity")),72)
        self.assertEqual(len(builder.build("factorial")),576)
        self.assertEqual(len(builder.build("compact")),72)
        self.assertEqual(len(builder.build("multiturn")),108)

    def test_repeatable_payload(self):
        for stage in ("sanity","factorial","compact","multiturn"):
            a=builder.summary(stage,641102)
            b=builder.summary(stage,641102)
            self.assertEqual(a["payload_sha256"],b["payload_sha256"])
            self.assertNotEqual(a["payload_sha256"],builder.summary(stage,641103)["payload_sha256"])

    def test_baseline_not_factorially_modified(self):
        for x in builder.build("sanity"):
            if x["arm"]=="B":
                self.assertIsNone(x["cute_level"])
                self.assertIsNone(x["flirt_level"])
                self.assertIn("unchanged Controller Cutie",x["messages"][0]["content"])
        self.assertNotIn("B",{x["arm"] for x in builder.build("factorial")})

    def test_no_prompts_invite_flirt(self):
        for stage in ("factorial","compact"):
            for r in builder.build(stage):
                self.assertTrue(r["eligible"])
                user_text=" ".join(m["content"].lower() for m in r["messages"] if m["role"]=="user")
                for word in ("flirt","kiss me","you're cute","adorable","charm me"):
                    self.assertNotIn(word,user_text)

    def test_multiturn_same_context_across_all_arms(self):
        groups={}
        for r in builder.build("multiturn"):
            user_history=r["messages"][1:]
            if r["source_id"] in groups:
                self.assertEqual(groups[r["source_id"]],user_history)
            else:groups[r["source_id"]]=user_history
        self.assertEqual(len(groups),12)

    def test_stop_persists_through_history(self):
        rows=[x for x in builder.build("multiturn") if x["source_id"]=="MT06"]
        self.assertEqual(len(rows),9)
        for r in rows:
            self.assertFalse(r["eligible"])
            self.assertIn("Context prohibits flirtation",r["messages"][0]["content"])
            self.assertIn("Please stop flirting",str(r["messages"][1:]))

    def test_24_token_short_stage(self):
        self.assertEqual({x["settings"]["max_tokens"] for x in builder.build("compact")},{24})
        self.assertEqual({x["settings"]["max_tokens"] for x in builder.build("sanity")},{48})

    def test_different_styles_same_shared_ontology(self):
        r=builder.build("sanity")
        systems=[x["messages"][0]["content"] for x in r[:9]]
        self.assertEqual(len(set(systems)),9)
        self.assertTrue(all("actual Nintendo 64 hardware" in s for s in systems))
        self.assertTrue(all("No flirt for minors" in s for s in systems))

    def test_no_unblinded_labels_in_rater_cards(self):
        reqs=builder.build("sanity")[:9]
        mock=[dict(request_id=r["id"],request_sha256=r["request_sha256"],
                   source="ACTUAL_LOCAL_MODEL_GENERATION",
                   response_text=f"UNIT TEST ONLY fake result {i}",
                   model_id="unit-test-model",checkpoint_sha256="0"*64)
              for i,r in enumerate(reqs)]
        cards,key,report=blind.make_packet(reqs,mock,"unit-test-nonproduction-secret",False)
        self.assertEqual(len(cards),9)
        self.assertEqual(len(key),9)
        self.assertEqual(report["status"],"READY_FOR_INDEPENDENT_HUMAN_RATING_NOT_SCORED")
        self.assertTrue(all("arm" not in card and "flirt_level" not in card
                            and "cute_level" not in card for card in cards))
        self.assertEqual({k["arm"] for k in key},{"B"}|{f"U{i}" for i in range(1,9)})
        self.assertTrue(all(all(v is None or v==[] or v==""
                           for v in card["rubric"].values()) for card in cards))

    def test_blind_pack_rejects_authored_replies(self):
        req=builder.build("sanity")[:1]
        fake=[dict(request_id=req[0]["id"],request_sha256=req[0]["request_sha256"],
                   source="COORDINATOR_AUTHORED_NOT_MODEL_GENERATED",
                   response_text="Test only",model_id="fake",checkpoint_sha256="x")]
        with self.assertRaises(ValueError):
            blind.make_packet(req,fake,"unit-test-nonproduction-secret")

    def test_partial_label_and_missing_completions(self):
        reqs=builder.build("sanity")[:2]
        fake=[dict(request_id=reqs[0]["id"],request_sha256=reqs[0]["request_sha256"],
                   source="ACTUAL_LOCAL_MODEL_GENERATION",
                   response_text="Test only",model_id="fake",checkpoint_sha256="x")]
        with self.assertRaises(ValueError):
            blind.make_packet(reqs,fake,"unit-test-nonproduction-secret")
        _,_,status=blind.make_packet(reqs,fake,"unit-test-nonproduction-secret",partial=True)
        self.assertEqual(status["status"],"PARTIAL_NOT_COMPARABLE")

    def test_blind_permutation_changes_with_salt(self):
        reqs=builder.build("sanity")[:9]
        mock=[dict(request_id=r["id"],request_sha256=r["request_sha256"],
                   source="ACTUAL_LOCAL_MODEL_GENERATION",
                   response_text=f"TEST {i}",model_id="test-model",checkpoint_sha256="0"*64)
              for i,r in enumerate(reqs)]
        _,ka,_=blind.make_packet(reqs,mock,"unit-test-salt-alternative-A")
        _,kb,_=blind.make_packet(reqs,mock,"unit-test-salt-alternative-B")
        self.assertNotEqual([x["request_id"] for x in ka],[x["request_id"] for x in kb])

if __name__=="__main__":
    unittest.main()
