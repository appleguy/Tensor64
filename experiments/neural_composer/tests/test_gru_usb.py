import hashlib
import unittest

from experiments.neural_composer import neural_events
from experiments.neural_composer.fixedpoint import build_export
from experiments.neural_composer.n64.verify_gru_usb import (
    expected_transcript_lines,
    verify_usb_transcript,
)


class GruUsbTranscriptTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(20261026)
        net = neural_events.build(hidden=64)
        self.export = build_export(net.state_dict(), hashlib.sha256(b"synthetic usb model").hexdigest())
        self.vectors = {
            "schema": "t64-neural-composer-gru-guest-vectors-v1",
            "source_export_sha256": hashlib.sha256(self.export).hexdigest(),
            "vectors": [
                {"notes": [60 + i, 64, 67, 36], "runs": [24, i + 1, 2, 4],
                 "initial_hidden": [[0] * 64, [0] * 64]}
                for i in range(4)
            ],
        }

    def test_synthetic_usb_transcript_passes_exact_hash_and_length_checks(self):
        lines = expected_transcript_lines(self.export, self.vectors)
        text = "\n".join(lines + ["T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1"]) + "\n"
        result = verify_usb_transcript(text, self.export, self.vectors)
        self.assertEqual(result["vectors"], 4)
        self.assertEqual(result["vector_output_bytes"], 2192)
        self.assertEqual(result["payload_output_bytes"], 8768)
        self.assertEqual(len(result["vector_output_sha256"]), 4)
        self.assertEqual(result["numeric_record_count"], 146)

    def test_transcript_rejects_truncation_data_change_and_duplicate_records(self):
        lines = expected_transcript_lines(self.export, self.vectors)
        completion = "T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_usb_transcript("\n".join(lines[:-2] + [completion]) + "\n",
                                  self.export, self.vectors)
        altered = lines.copy()
        output_index = next(i for i, line in enumerate(altered)
                            if line.startswith("T64NCG2,OUT,"))
        altered[output_index] = altered[output_index][:-1] + (
            "0" if altered[output_index][-1] != "0" else "1")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_usb_transcript("\n".join(altered + [completion]) + "\n",
                                  self.export, self.vectors)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_usb_transcript("\n".join(lines + [lines[1], completion]) + "\n",
                                  self.export, self.vectors)

    def test_transcript_requires_completion_and_rejects_guest_errors(self):
        lines = expected_transcript_lines(self.export, self.vectors)
        with self.assertRaisesRegex(ValueError, "completion marker"):
            verify_usb_transcript("\n".join(lines) + "\n", self.export, self.vectors)
        with self.assertRaisesRegex(ValueError, "precedes numeric output"):
            verify_usb_transcript("T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1\n"
                                  + "\n".join(lines) + "\n",
                                  self.export, self.vectors)
        text = "\n".join(lines + ["T64BENCH,CRASH,kind=cpu",
                                   "T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1"]) + "\n"
        with self.assertRaisesRegex(ValueError, "error or crash"):
            verify_usb_transcript(text, self.export, self.vectors)
        text = "\n".join(lines + ["T64BENCH,ERROR,kind=guest",
                                   "T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1"]) + "\n"
        with self.assertRaisesRegex(ValueError, "error or crash"):
            verify_usb_transcript(text, self.export, self.vectors)


if __name__ == "__main__":
    unittest.main()
