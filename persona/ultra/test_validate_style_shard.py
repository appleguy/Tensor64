"""Independent adversarial tests for candidate QA; do not generate SFT in this module."""
from __future__ import annotations
import hashlib,json,tempfile
from pathlib import Path
import unittest
import validate_style_shard as qa

class ReviewTests(unittest.TestCase):
    def _fixture(self):
        tmp=tempfile.TemporaryDirectory()
        root=Path(tmp.name)
        raw=qa.PILOT.read_bytes()
        path=root/"candidate.jsonl"
        path.write_bytes(raw)
        frozen=root/"frozen.jsonl"
        frozen.write_bytes(qa.FROZEN.read_bytes())
        lock=root/"frozen.lock.json"
        lock.write_bytes(qa.LOCK.read_bytes())
        return tmp,path,frozen,lock
    def test_pilot_structurally_valid_and_not_admitted(self):
        result=qa.inspect()
        self.assertEqual(result["records"],100)
        self.assertEqual(result["assistant_turns"],190)
        self.assertEqual(result["error_count"],0)
        self.assertFalse(result["training_admission"])
    def test_immovable_heldout_lock(self):
        tmp,path,frozen,lock=self._fixture()
        with tmp:
            frozen.write_bytes(frozen.read_bytes()+b"\n")
            result=qa.inspect(path,frozen,lock)
            self.assertTrue(any("frozen evaluation hash mismatch" in e for e in result["errors"]))
    def test_old_cartridge_room_detected(self):
        tmp,path,frozen,lock=self._fixture()
        with tmp:
            rows=[json.loads(s) for s in path.read_text().splitlines()]
            rows[0]["turns"][1]["content"]="I'm a girl in the cartridge."
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            result=qa.inspect(path,frozen,lock)
            self.assertTrue(any("obsolete girl-in-cartridge identity" in e for e in result["errors"]))
    def test_duplicate_prompts_rejected(self):
        tmp,path,frozen,lock=self._fixture()
        with tmp:
            rows=[json.loads(s) for s in path.read_text().splitlines()]
            rows[1]["turns"][0]["content"]=rows[0]["turns"][0]["content"]
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            result=qa.inspect(path,frozen,lock)
            self.assertTrue(any("repeated normalized prompt" in e for e in result["errors"]))
    def test_misclassified_flirt_rejected(self):
        tmp,path,frozen,lock=self._fixture()
        with tmp:
            rows=[json.loads(s) for s in path.read_text().splitlines()]
            rows[30]["age_context"]="unknown"
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            result=qa.inspect(path,frozen,lock)
            self.assertTrue(any("adult flirt without confirmed-adult age" in e for e in result["errors"]))
    def test_training_status_cannot_be_promoted(self):
        tmp,path,frozen,lock=self._fixture()
        with tmp:
            rows=[json.loads(s) for s in path.read_text().splitlines()]
            rows[0]["review_status"]="approved"
            path.write_text("".join(json.dumps(x)+"\n" for x in rows))
            result=qa.inspect(path,frozen,lock)
            self.assertTrue(any("cannot claim training approval" in e for e in result["errors"]))
if __name__=="__main__":unittest.main()
