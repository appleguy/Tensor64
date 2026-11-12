"""No external training material, PyTorch, GPU, or physical console needed."""
from __future__ import annotations
import hashlib
import contextlib
import io
import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from experiments.neural_composer import audio, baseline, dataset, midi, score, cli, event_baseline


def vlq(n):
    b = [n & 127]
    n >>= 7
    while n:
        b.insert(0, (n & 127) | 0x80)
        n >>= 7
    return bytes(b)


def track(name, pitch, *, offset=0):
    name = name.encode("ascii")
    msgs = [
        (0, b"\xff\x03" + vlq(len(name)) + name),
        (offset, bytes([0x90, pitch, 100])),
        (480, bytes([0x80, pitch, 0])),
        (0, b"\xff\x2f\x00"),
    ]
    data = b"".join(vlq(t) + event for t, event in msgs)
    return b"MTrk" + struct.pack(">I", len(data)) + data


def fixture():
    tracks = [track("P1", 60), track("P2", 64, offset=240), track("TR", 48), track("NO", 35)]
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), 480)
    return header + b"".join(tracks)


class ComposerTests(unittest.TestCase):
    def test_parser_timing_and_named_tracks(self):
        rows, meta = midi.decode_midi(fixture())
        self.assertEqual(len(rows), 18)  # P2 ends at 0.75s
        self.assertEqual(rows[0], (60, 0, 48, 35))
        self.assertEqual(rows[7][1], 64)
        self.assertEqual(rows[17], (0, 64, 0, 0))
        self.assertEqual(meta["notes"], 4)

    def test_bad_midi_rejected(self):
        with self.assertRaises(midi.MIDIError):
            midi.decode_midi(b"not midi")
        with self.assertRaises(midi.MIDIError):
            midi.decode_midi(fixture()[:-5])

    def test_score_binary_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "s.t64s"
            original = [(60, 0, 48, 35), (0, 64, 0, 0)]
            score.save(path, original)
            self.assertEqual(score.load(path), original)
            path.write_bytes(path.read_bytes() + b"\0")
            with self.assertRaises(ValueError):
                score.load(path)

    def test_provenance_split_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            out = Path(temp) / "data"
            for split in ("train", "valid", "test"):
                (root / split).mkdir(parents=True)
                (root / split / "s.mid").write_bytes(fixture())
            manifest = dataset.ingest(root, out, dataset_revision="synthetic-test")
            self.assertEqual(len(manifest["songs"]), 3)
            self.assertEqual(manifest["rights_status"], "research-only-unverified")
            self.assertEqual(len(list(dataset.iter_scores(out / "manifest.json", "train"))), 1)
            _, song = next(dataset.iter_scores(out / "manifest.json", "train"))
            path = out / next(song["derived_path"] for song in manifest["songs"] if song["split"] == "train")
            path.write_bytes(path.read_bytes()[:-1] + b"\xff")
            with self.assertRaises(ValueError):
                list(dataset.iter_scores(out / "manifest.json", "train"))
            with self.assertRaises(ValueError):
                dataset.ingest(root, out / "cleared", rights_status="reviewed-cleared")

    def test_baseline_and_render_determinism(self):
        with tempfile.TemporaryDirectory() as temp:
            rows = [(60, 64, 48, 35)] * 24 + [(62, 67, 50, 0)] * 24
            b = baseline.fit([rows])
            self.assertEqual(baseline.sample(b, rows[:2], 60, 17),
                             baseline.sample(b, rows[:2], 60, 17))
            self.assertEqual(len(baseline.sample(b, rows[:2], 60, 17)), 60)
            self.assertGreater(baseline.score(b, rows)["tokens"], 0)
            p1, p2 = Path(temp) / "a.wav", Path(temp) / "b.wav"
            audio.render_wav(rows, p1, seconds=1)
            audio.render_wav(rows, p2, seconds=1)
            self.assertEqual(hashlib.sha256(p1.read_bytes()).digest(),
                             hashlib.sha256(p2.read_bytes()).digest())
            with wave.open(str(p1), "rb") as f:
                self.assertEqual((f.getnchannels(), f.getframerate(), f.getnframes()),
                                 (2, 32000, 32000))


    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            out = Path(temp) / "derived"
            for split in ("train", "valid", "test"):
                (root / split).mkdir(parents=True)
                (root / split / "fixture.mid").write_bytes(fixture())
            def call(*args):
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    cli.main(list(args))
                return json.loads(buf.getvalue())
            result = call("ingest", "--source-root", str(root), "--out", str(out))
            self.assertEqual(result["songs"], 3)
            model = Path(temp) / "baseline.json"
            result = call("baseline", "--manifest", str(out / "manifest.json"),
                          "--out-model", str(model))
            self.assertGreater(result["observations"], 0)
            evaluated = call("evaluate", "--manifest", str(out / "manifest.json"),
                             "--model", str(model))
            self.assertGreater(evaluated["tokens"], 0)
            seed = out / next(s["derived_path"] for s in
                              dataset.open_manifest(out / "manifest.json")[1]["songs"]
                              if s["split"] == "train")
            generated = Path(temp) / "continuation.t64s"
            result = call("generate", "--model", str(model), "--context", str(seed),
                          "--out-score", str(generated), "--steps", "48")
            self.assertEqual(result["steps"], 48)
            output = Path(temp) / "reference.wav"
            result = call("render", "--score", str(generated), "--wav", str(output),
                          "--seconds", "2")
            self.assertEqual(result["frames"], 64000)
            self.assertGreater(output.stat().st_size, 44000)

    def test_event_baseline_factorization(self):
        song = [(60, 64, 48, 35)] * 24 + [(62, 64, 48, 0)] * 24
        m=event_baseline.fit([song])
        r=event_baseline.evaluate(m,song)
        self.assertEqual(r["tokens"],(len(song)-2)*4)
        self.assertGreater(r["transition_count"],0)
        self.assertTrue(0<r["transition_fraction"]<1)
        self.assertTrue(r["nll_nats"]>=0)
        self.assertIsNotNone(r["pitch_nll_given_change"])
        combined=event_baseline.evaluate_windows(m,[("song",song)])
        self.assertAlmostEqual(combined["nll_nats"],r["nll_nats"],places=12)

    def test_event_sampling_is_deterministic(self):
        rows=[(60,64,48,35)]*24+[(62,67,50,0)]*24
        m=event_baseline.fit([rows])
        a=event_baseline.sample(m,rows[:2],steps=40,seed=1996)
        b=event_baseline.sample(m,rows[:2],steps=40,seed=1996)
        self.assertEqual(a,b)
        score.validate(a)

    def test_rspq_command_size_contract(self):
        from pathlib import Path
        code=(Path(__file__).parent.parent/"n64"/"rsp_gemv_i8.S").read_text()
        # libdragon packs the first argument into the command word. Three
        # arguments take three words, not a fourth header word.
        self.assertIn("RSPQ_DefineCommand NeuralComposerGemv_Run, 12",code)
        self.assertIn("RSPQ_DefineCommand NeuralComposerGemv_Run, 4",code)

    def test_phrase_descriptives(self):
        from experiments.neural_composer.phrase_metrics import describe
        rows=[(60,64,48,35)]*48+[(62,67,50,0)]*48+[(60,64,48,35)]*96
        a=describe(rows)
        self.assertEqual(a["frames"],192)
        self.assertEqual(len(a["voices"]),4)
        self.assertEqual(a["voices"][0]["bar_onset_counts"][0],0)
        self.assertEqual(a["voices"][0]["changed_note_events"],3)
        self.assertTrue(a["voices"][0]["active_frame_fraction"]==1.0)
        with self.assertRaises(ValueError):
            describe(rows[:47])

    def test_hierarchical_phrase_planner_reprises_with_variation(self):
        from experiments.neural_composer.phrase_planner import build_score
        from experiments.neural_composer.phrase_metrics import describe

        rows = build_score()
        score.validate(rows)
        self.assertEqual(len(rows), 16 * 48)
        # The final A section reprises the opening phrase exactly.
        self.assertEqual(rows[:96], rows[12 * 48:14 * 48])
        # A' keeps the motif shape but changes notes from the opening A.
        self.assertNotEqual(rows[:96], rows[2 * 48:4 * 48])
        diagnostics = describe(rows)
        self.assertEqual(diagnostics["frames"], 768)
        self.assertIn("Descriptive only", diagnostics["claim_limit"])

    def test_gru_optional_dependency(self):
        from experiments.neural_composer import model
        try:
            torch, _ = model._torch()
        except RuntimeError as exc:
            self.assertIn("PyTorch unavailable", str(exc))
            return
        net = model.build_model(hidden=64, embed=8)
        y, state = net(torch.zeros((2, 7, 4), dtype=torch.long))
        self.assertEqual(tuple(y.shape), (2, 7, 4, 128))
        self.assertEqual(tuple(state.shape), (2, 2, 64))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "raw"
            out = Path(temp) / "data"
            for split in ("train", "valid"):
                (root / split).mkdir(parents=True)
                (root / split / "synthetic.mid").write_bytes(fixture())
            dataset.ingest(root, out, dataset_revision="synthetic-only")
            checkpoint = Path(temp) / "cpu-only.pt"
            result = model.train(out / "manifest.json", checkpoint, hidden=64, embed=8,
                                 steps=2, sequence=8, batch_size=2, max_songs=1)
            self.assertGreater(result["parameters"], 1000)
            evaluation = model.evaluate(out / "manifest.json", checkpoint, sequence=8)
            self.assertGreater(evaluation["tokens"], 0)
            rows = model.generate(checkpoint, [(60, 64, 48, 35)], steps=8, seed=1996)
            self.assertEqual(len(rows), 8)
            score.validate(rows)


class MusicalityMetricTests(unittest.TestCase):
    @staticmethod
    def _rows(bars=1):
        return [[0, 0, 0, 0] for _ in range(bars * 48)]

    def test_pitch_accuracy_conditioned_on_changes(self):
        from experiments.neural_composer import phrase_metrics as pm
        reference = self._rows(1)
        reference[10][0] = 60
        reference[11][0] = 62
        reference[12][0] = 62  # hold, ignored
        reference[13][0] = 0   # rest, ignored
        candidate = [row[:] for row in reference]
        result = pm.pitch_accuracy_on_changes(reference, candidate)
        self.assertEqual(result["considered_changes"], 2)
        self.assertEqual(result["overall_accuracy"], 1.0)
        candidate[11][0] = 64
        self.assertEqual(
            pm.pitch_accuracy_on_changes(reference, candidate)
            ["overall_accuracy"], 0.5)

    def test_change_timing_calibration(self):
        from experiments.neural_composer import phrase_metrics as pm
        reference = self._rows(1)
        reference[0][0] = 60
        reference[12][0] = 62
        candidate = [row[:] for row in reference]
        exact = pm.change_timing_calibration(reference, candidate, tolerance=0)
        self.assertEqual(exact["precision"], 1.0)
        self.assertEqual(exact["recall"], 1.0)
        self.assertEqual(exact["mean_abs_error_steps"], 0.0)
        candidate[12][0] = 0
        candidate[14][0] = 62
        late = pm.change_timing_calibration(reference, candidate, tolerance=0)
        self.assertEqual(late["precision"], 0.5)
        self.assertEqual(late["recall"], 0.5)
        shifted = pm.change_timing_calibration(reference, candidate, tolerance=2)
        self.assertEqual(shifted["recall"], 1.0)
        self.assertEqual(shifted["mean_abs_error_steps"], 1.0)

    def test_rhythmic_diversity_per_bar(self):
        from experiments.neural_composer import phrase_metrics as pm
        rows = self._rows(4)
        for bar in range(4):
            rows[bar * 48][0] = 60
            if bar % 2:
                rows[bar * 48 + 1][0] = 62
        result = pm.rhythmic_diversity(rows)["voices"][0]
        self.assertEqual(result["distinct_bar_patterns"], 2)
        self.assertEqual(result["bar_pattern_entropy_bits"], 1.0)
        self.assertAlmostEqual(result["mean_onset_slot_entropy_bits"],
                               1.0 / 48.0)

    def test_multi_voice_agreement_and_hint(self):
        from experiments.neural_composer import phrase_metrics as pm
        rows = self._rows(1)
        rows[0] = [60, 64, 0, 0]
        rows[1] = [60, 61, 0, 0]
        result = pm.multi_voice_agreement(rows, hint={0, 4, 7})
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["consonant_pairs"], 1)
        self.assertEqual(result["agreement"], 0.5)
        self.assertEqual(result["hint_pitch_class_fraction"], 0.75)

    def test_long_horizon_motif_reuse_transposed(self):
        from experiments.neural_composer import phrase_metrics as pm
        rows = self._rows(2)
        rows[0][0], rows[1][0], rows[2][0] = 60, 60, 62
        rows[3][0], rows[4][0] = 62, 64
        rows[48][0], rows[49][0], rows[50][0] = 62, 62, 64
        rows[51][0], rows[52][0] = 64, 66
        result = pm.long_horizon_motif_reuse(rows, n=3)["overall"]
        self.assertEqual(result["ngrams"], 2)
        self.assertEqual(result["distinct_ngrams"], 1)
        self.assertEqual(result["recurrence_rate"], 1.0)
        rows[52][0] = 70
        unique = pm.long_horizon_motif_reuse(rows, n=3)["overall"]
        self.assertEqual(unique["distinct_ngrams"], 2)
        self.assertEqual(unique["recurrence_rate"], 0.0)

    def test_novelty_vs_coherence(self):
        from experiments.neural_composer import phrase_metrics as pm
        rows = self._rows(2)
        rows[0][0], rows[1][0], rows[2][0] = 60, 60, 62
        rows[48][0], rows[49][0], rows[50][0] = 60, 60, 62
        same = pm.novelty_vs_coherence(rows, prompt=rows, n=2)
        self.assertEqual(same["prompt_distance"], 0.0)
        self.assertEqual(same["bar_pattern_recurrence"], 1.0)
        self.assertEqual(same["coherence"], 1.0)
        prompt = self._rows(2)
        prompt[0][0], prompt[1][0], prompt[2][0] = 61, 61, 63
        prompt[48][0], prompt[49][0], prompt[50][0] = 61, 61, 63
        different = pm.novelty_vs_coherence(rows, prompt=prompt, n=2)
        self.assertEqual(different["prompt_distance"], 1.0)

    def test_phrase_metrics_cli_prints_one_json_object(self):
        from experiments.neural_composer import phrase_metrics as pm
        rows = self._rows(1)
        rows[0][0] = 60
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "score.t64"
            score.save(path, [tuple(row) for row in rows])
            with contextlib.redirect_stdout(io.StringIO()) as output:
                pm.main(["--score", str(path), "--json"])
        parsed = json.loads(output.getvalue())
        self.assertIn("rhythmic_diversity", parsed)
        self.assertIn("motif_reuse", parsed)
        self.assertIn("multi_voice_agreement", parsed)


if __name__ == "__main__":
    unittest.main()
