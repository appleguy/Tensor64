"""Pipelined external source-family evaluator safety and exact provenance tests."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.eval_ultra_pandocs_external_holdout import (
    SOURCES,pinned_docs
)

class FakeTokenizer:
    def __call__(self,text,add_special_tokens=False):
        return {"input_ids":[ord(c)%256 for c in text]}

class ExternalHoldoutTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)
        (self.root/"raw").mkdir()
        ids=[]
        for sid,name in SOURCES.items():
            text=sid*150
            p=self.root/"raw"/name
            p.write_text(text)
            ids.append({"source_id":sid,"artifact_sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
        self.lock=self.root/"manifest.lock.json"
        self.lock.write_text(json.dumps({"identities":ids}))

    def test_documents_individual_windows_verified(self):
        groups,lock_sha=pinned_docs(self.root,self.lock,FakeTokenizer(),64)
        self.assertEqual(set(groups),set(SOURCES))
        self.assertEqual(len(lock_sha),64)
        for name,windows in groups.items():
            self.assertGreater(len(windows),1)
            for x,y,left in windows:
                self.assertEqual(len(x),64)
                self.assertEqual(len(y),64)
                self.assertEqual(len(left),2)
                self.assertEqual(x[1:],y[:-1])

    def test_pinned_bytes_mutation_fail_closed(self):
        p=self.root/"raw"/"OAM.md"
        p.write_text("corrupted")
        with self.assertRaisesRegex(ValueError,"do not match pinned manifest"):
            pinned_docs(self.root,self.lock,FakeTokenizer(),64)

    def test_unsafe_window_lengths(self):
        with self.assertRaises(ValueError):
            pinned_docs(self.root,self.lock,FakeTokenizer(),512)

if __name__=="__main__":unittest.main()
