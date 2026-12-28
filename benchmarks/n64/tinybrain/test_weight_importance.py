"""Synthetic checks for expert calibration and transport. No model files."""
from io import StringIO
import json
from pathlib import Path
from unittest import TestCase, mock
import numpy as np

import weight_importance as wi
from weight_importance_review import check_archive


class ImportanceTest(TestCase):
    def test_archived_outputs_bound_to_original_input_sweep(self):
        archive = Path("study/affine-pc")
        pins = {"Q4":"a", "Q8":"b"}
        stats = dict(llama="c", revision="d", weights=pins)
        manifest = dict(study="v6-128-v8-affine-experts", cache="f16/f16", cap=128,
                        llama_cpp="c", model_revision="d", weights=pins,
                        hashes={"confirm.tsv":"out"}, source_hashes={"confirm/sweep.json":"in"})
        with mock.patch.object(Path, "read_bytes", side_effect=lambda: json.dumps(manifest)), \
                mock.patch.object(wi.subprocess, "check_output") as digest:
            digest.side_effect = ["out", "in", "changed", "out", "changed"]
            check_archive(archive, stats)
            for file in ("confirm.tsv", "confirm/sweep.json"):
                with self.assertRaisesRegex(ValueError, file):
                    check_archive(archive, stats)
            manifest["cap"] = 256
            with self.assertRaisesRegex(ValueError, "configuration"):
                check_archive(archive, stats)

    def test_user_text_only(self):
        stream = ''.join('{"prompt":"Question: Item %d?\\nAnswer:","reply":" secret"}\n'%i
                         for i in range(256))
        with mock.patch.object(wi.subprocess, "check_output", return_value=wi.PRACTICE_SHA):
            result = wi.practice(StringIO(stream))
            self.assertEqual(result.splitlines(), [f"Item {i}?" for i in range(256)])
            with self.assertRaises(ValueError):
                wi.practice(StringIO(stream.replace("Item 1?", "Item 2?")))

    def test_both_half_fields_and_interval(self):
        blocks = np.full((5,72), 0xffff, dtype="<u2")
        blocks[:,0] = [0x0400, 0x7bff, 0, 0x8000, 0x7c00]
        blocks[:,1] = [0x0401, 0x2000, 0x03ff, 0x03ff, 0x7e00]
        self.assertEqual(wi.scale_exceptions(blocks), {
            "d":{"0x0000":1,"0x8000":1,"0x7c00":1}, "dmin":{"0x03ff":2,"0x7e00":1}})

    def test_prefill_and_free_route(self):
        one = ",".join(["2,17,1,22"]*12)
        text = ("PROMPT\tt\t4,5\n" + f"STEP\tt\t0\t12\t{one},{one}\n" +
                f"STEP\tt\t1\t7\t{one}\n" + "OUT\tt\t12,7\t61\nBYTES\tt\t1\t0\n")
        generated, ordered = wi.split_routes(text, ["t"])
        self.assertNotIn("STEP", generated)
        self.assertIn("STEP\tt\t4\tfree\t0\t5\t12\t", ordered)
        self.assertIn("STEP\tt\t4\tfree\t1\t12\t7\t", ordered)
        for bad in (text.replace("12,7","13,7"), text.replace(one, "2,1,4", 1),
                    text.replace("17,", "24,"), text.replace("\t1\t7\t", "\t3\t7\t")):
            with self.assertRaises(ValueError):
                wi.split_routes(bad, ["t"])

    def test_counts_must_follow_same_experts(self):
        def simulate(src, paths, data, workers, fds, flags):
            records = []
            for layer in range(12):
                for kind in ("gate", "up", "down"):
                    width = 512 if kind == "down" else 768
                    counts = [128]*4+[0]*20
                    if layer == 11 and kind == "up":
                        counts[0], counts[4] = 0,128
                    records.append(f"INPUT\tblk.{layer}.ffn_{kind}_exps.weight\t{width}\t0\t"+
                                   "\t".join(map(str,counts)))
            return "\n".join(records+["CAL\t128\t128\t0\t1"])
        with mock.patch.object(wi, "execute", create=True, side_effect=simulate), \
                mock.patch.object(wi.os, "memfd_create", create=True, return_value=9), \
                mock.patch.object(wi.os, "close"), \
                mock.patch.object(wi.os, "pread", side_effect=lambda fd,n,pos: bytes(n)):
            with self.assertRaisesRegex(ValueError, "Inconsistent layer routing"):
                wi.moments(None, "", "", ())

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
