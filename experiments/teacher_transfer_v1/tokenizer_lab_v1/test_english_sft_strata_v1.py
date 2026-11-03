#!/usr/bin/env python3
"""English-first candidate-only SFT stratum, exact original-byte preservation."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from english_sft_strata_v1 import classify_dialogue, evaluate

def dialogue(answer, user="How do I use it?", **extra):
    return {"id": "fixture", "source": "fictional_train_fixture",
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": answer, **extra}]}

class EnglishStrataTests(unittest.TestCase):
    def test_plain_answer_and_unicode_user_input_preserved(self):
        row = dialogue("The Nintendo 64 is a game console.", user="中文：这是什么?")
        self.assertEqual(classify_dialogue(row)[0], "plain_ascii_core_candidate")
    def test_markdown_is_optional_not_invalid(self):
        self.assertEqual(classify_dialogue(dialogue("- First\n- Second"))[0],
                         "optional_structured")
    def test_json_is_optional(self):
        self.assertEqual(classify_dialogue(dialogue('{"status":"ok"}'))[0],
                         "optional_structured")
    def test_non_ascii_assistant_is_optional(self):
        self.assertEqual(classify_dialogue(dialogue("I like café."))[0],
                         "optional_unicode")
    def test_thinking_markers_are_routed_without_stripping(self):
        self.assertEqual(classify_dialogue(dialogue("<think>Draft</think> Finished."))[0],
                         "control_review")
        self.assertEqual(classify_dialogue(dialogue("<|im_start|>assistant"))[0],
                         "control_review")
    def test_analysis_channel_requires_control_review(self):
        self.assertEqual(classify_dialogue(dialogue("Invisible text", channel="analysis"))[0],
                         "control_review")
    def test_all_assistant_turns_checked(self):
        row = dialogue("Fine.")
        row["messages"] += [{"role": "user", "content": "More?"},
                            {"role": "assistant", "content": "# Heading"}]
        self.assertEqual(classify_dialogue(row)[0], "optional_structured")
    def test_empty_or_invalid_rejected_without_attempting_repair(self):
        self.assertEqual(classify_dialogue({"messages":[]})[0], "malformed")
        self.assertEqual(classify_dialogue({"messages":[{"role":"user","content":"hello"}]})[0], "malformed")
    def test_sample_byte_identical_and_zero_training_admission(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            src=root/"dialogue.jsonl"
            rows=[dialogue("A plain reply.", user="Καλημέρα"),
                  dialogue("# Heading"),
                  dialogue("<|eot_id|> Control marker"),
                  dialogue("Another English sentence.")]
            raw=[(json.dumps(x, ensure_ascii=False, sort_keys=True)+"\n").encode("utf-8")
                 for x in rows]
            src.write_bytes(b"".join(raw))
            manifest=root/"source_manifest_v2.json"
            manifest.write_text(json.dumps({
                "schema":"t64-raw-document-source-list-v2",
                "source_files":[{"family":"dialogue", "path":str(src),
                    "sha256":hashlib.sha256(src.read_bytes()).hexdigest()}]
            }), encoding="utf-8")
            original_sha=hashlib.sha256(src.read_bytes()).hexdigest()
            out=root/"candidate"
            result=evaluate(src, manifest, out, windows=8, per_window=20)
            self.assertEqual(result["sample_records"],4)
            self.assertEqual(result["classification_counts"],
                {"control_review":1, "optional_structured":1,
                 "plain_ascii_core_candidate":2})
            self.assertEqual((out/"plain_ascii_core_CANDIDATE_ONLY.jsonl").read_bytes(),
                             raw[0]+raw[3])
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(),original_sha)
            self.assertFalse(result["admitted_for_training"])
            self.assertTrue(result["user_input_not_filtered_or_rewritten"])
            with self.assertRaises(FileExistsError):
                evaluate(src, manifest, out, windows=8, per_window=20)
    def test_reject_manifest_source_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            src=root/"dialogue.jsonl"
            src.write_bytes(b"{}\n")
            manifest=root/"source_manifest_v2.json"
            manifest.write_text(json.dumps({
                "schema":"t64-raw-document-source-list-v2",
                "source_files":[{"family":"dialogue","path":str(root/"test.jsonl"),
                                 "sha256":"0"*64}]
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate(src, manifest, root/"candidate",windows=1,per_window=1)

if __name__=="__main__":
    unittest.main()
