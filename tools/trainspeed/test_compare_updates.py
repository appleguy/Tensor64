"""Small CPU fixtures. No trainer, data stream or tracker is started."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools.profile_training import state_fingerprint, runtime_settings
from tools.trainspeed.compare_updates import compare


class ProfilePair(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.roots = [Path(temp.name) / arm for arm in ("base", "candidate")]
        self.steps = []
        for i, root in enumerate(self.roots):
            (root / "run").mkdir(parents=True)
            layout = ("0", "compact")[i]
            env = dict(T64_MICRO_ROWS="32", T64_RAGGED_LAYOUT=layout, T64_ATTN_GATE="head",
                       T64_ENGRAM_O3_BITS="20")
            state = dict(model="model", dense="dense", sparse="sparse")
            s = dict(start_step=20, start_cursor=1280, checkpoint="same", env=env,
                     mlflow_run_id=str(i), gpu="screen", gpu_uuid="device", torch="test",
                     updates=dict(skip=[1, 1], clean=[2, 3], memory=[4, 5]),
                     initial_state=state, final_state=dict(state, dense=str(i)),
                     global_rows=64, micro_rows=8, capability=[8, 6], time_split_ms={},
                     runtime=dict(head_gate=True, layout=layout, experts=64, syrk_loaded=False),
                     clean_elapsed_s=4-i, peak_allocated_bytes=20, peak_reserved_bytes=24)
            identity = dict(run_id=str(i), data_digest="data", seed=42, engine="keras", graph_sha="graph")
            record = dict(identity=identity, param_groups=[], param_split={})
            (root / "summary.json").write_text(json.dumps(s))
            (root / "run/identity.json").write_text(json.dumps(record))
            self.steps = [dict(step=j, batch_sha256=str(j), live_inputs=7, valid_targets=6, lr=1.,
                               engram_lr=2., loss=1.+i/8, grad_norm=2., seconds=1.,
                               peak_bytes=10 if j in (22, 23) else 20) for j in range(21, 26)]
            self.write_steps(root)

    def write_steps(self, root):
        (root / "run/steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in self.steps))

    def test_wall_throughput_and_drift(self):
        result = compare(*self.roots)
        self.assertEqual(result["micro_rows"], 8)
        self.assertEqual(result["candidate"]["useful_targets_per_s"], 4)
        self.assertEqual(result["time_change_pct"], -25)
        self.assertEqual(result["control"]["clean_peak_bytes"], 10)
        self.assertEqual(result["loss_max_abs"], .125)
        self.assertFalse(result["final_state_equal"]["dense"])

    def test_different_warmup_batch(self):
        self.steps[0]["batch_sha256"] = "different"
        self.write_steps(self.roots[1])
        with self.assertRaisesRegex(ValueError, "batch_sha256"):
            compare(*self.roots)

    def test_trained_parent_local_window(self):
        for root in self.roots:
            path = root / "summary.json"
            summary = json.loads(path.read_text())
            summary["start_step"] = 327680
            summary["start_cursor"] = 327680 * 64
            summary["updates"] = dict(skip=[1, 16], clean=[17, 48], events=[49, 56],
                                      trace=[57, 59], memory=[60, 61])
            path.write_text(json.dumps(summary))
            path = root / "run/steps.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows = [dict(rows[index % len(rows)], step=327681 + index,
                         batch_sha256=str(327681 + index)) for index in range(61)]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        result = compare(*self.roots)
        self.assertEqual(result["start_step"], 327680)
        self.assertEqual(result["matched_batches"], 61)

    def test_wrong_base_or_inactive_gate(self):
        path = self.roots[1] / "summary.json"
        original = path.read_text()
        for key, value in (("initial_state", {}), ("gpu_uuid", "other"), ("micro_rows", 32),
                           ("runtime", dict(head_gate=False, layout="compact", syrk_loaded=False)),
                           ("runtime", dict(head_gate=True, layout="compact", syrk_loaded=True))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                path.write_text(json.dumps({**json.loads(original), key: value}))
                compare(*self.roots)

    def test_state_stream(self):
        import torch
        a = torch.arange(6).view(2, 3)
        opt = {0: {"momentum": a, "step": torch.tensor(1.)}}
        first = state_fingerprint(opt)
        self.assertEqual(first, state_fingerprint({0: dict(reversed(list(opt[0].items())))}))
        opt[0]["momentum"][0, 0] = 42
        self.assertNotEqual(first, state_fingerprint(opt))

    def test_absent_backend(self):
        model = SimpleNamespace(__package__="missing")
        with self.assertRaisesRegex(RuntimeError, "ragged"):
            runtime_settings(SimpleNamespace(lib=SimpleNamespace(model=model)))


class CombinedTiles(ProfilePair):
    def test_wg_split_requires_observed_parts(self):
        for i, root in enumerate(self.roots):
            path = root / "summary.json"
            item = json.loads(path.read_text())
            item.update(capability=[8, 9], micro_rows=32, candidate_calls_per_update={"_weight_grad": 90})
            item["env"].update(T64_RAGGED_LAYOUT="compact", T64_M1="1")
            item["runtime"].update(layout="compact", passes=3, weight_grad_parts=1 + i)
            if i:
                item["env"]["T64_RAGGED_WG_SPLIT"] = "1"
            path.write_text(json.dumps(item))
        self.assertEqual(compare(*self.roots)["candidate"]["weight_grad_parts"], 2)
        item["runtime"]["weight_grad_parts"] = 1
        path.write_text(json.dumps(item))
        with self.assertRaisesRegex(ValueError, "not observed"):
            compare(*self.roots)

    def test_combined_tiles_keeps_other_matching_checks(self):
        for i, root in enumerate(self.roots):
            path = root / 'summary.json'
            item = json.loads(path.read_text())
            item['env']['T64_RAGGED_LAYOUT'] = 'compact'
            item['runtime'].update(layout='compact', hidden=256,
                                   tiles=[[8, 32] if i else [4, 32], [4, 16, 16, 4],
                                          [128, 4] if i else [64, 4], [64, 64, 4]])
            if i:
                item['env']['T64_RAGGED_COMPACT_TILES'] = '1'
            path.write_text(json.dumps(item))
        result = compare(*self.roots)
        self.assertEqual(result['candidate']['tiles'][0], [8, 32])
        path = self.roots[1] / 'summary.json'
        item = json.loads(path.read_text())
        item['runtime']['tiles'][1] = [4, 32, 16, 4]
        path.write_text(json.dumps(item))
        with self.assertRaisesRegex(ValueError, 'specified compact control'):
            compare(*self.roots)

    def test_fused_silu_reports_active_path_on_adopted_tiles(self):
        for i, root in enumerate(self.roots):
            path = root / 'summary.json'
            item = json.loads(path.read_text())
            item['env'].update(T64_RAGGED_LAYOUT='compact', T64_RAGGED_COMPACT_TILES='1', T64_COMPILE_VISIT='1')
            item['runtime'].update(layout='compact', hidden=256, compact=True, visit=True,
                                   fused_silu=bool(i), fused_silu_requested=bool(i),
                                   tiles=[[8, 32], [4, 16, 16, 4], [128, 4], [64, 64, 4]])
            if i:
                item['env']['T64_RAGGED_FUSED_SILU'] = '1'
            path.write_text(json.dumps(item))
        result = compare(*self.roots)
        self.assertEqual(result['candidate']['mode']['T64_RAGGED_FUSED_SILU'], '1')
        path = self.roots[1] / 'summary.json'
        item = json.loads(path.read_text())
        item['runtime']['fused_silu'] = False
        path.write_text(json.dumps(item))
        with self.assertRaisesRegex(ValueError, 'absent from the active compact path'):
            compare(*self.roots)

    def test_fused_silu_current_and_4090_tiles(self):
        for cap, hidden, micro, out in [([8, 6], 128, 8, [64, 4]), ([8, 9], 256, 32, [128, 4])]:
            for i, root in enumerate(self.roots):
                path = root / 'summary.json'
                item = json.loads(path.read_text())
                item.update(capability=cap, micro_rows=micro)
                item['env'].update(T64_RAGGED_LAYOUT='compact', T64_COMPILE_VISIT='1')
                item['env'].pop('T64_RAGGED_COMPACT_TILES', None)
                item['runtime'].update(layout='compact', hidden=hidden, head_gate=hidden == 256,
                                       compact=cap == [8, 6], visit=True, fused_silu=bool(i),
                                       fused_silu_requested=bool(i),
                                       tiles=[[4, 32], [4, 16, 16, 4], out, [64, 64, 4]])
                item['env']['T64_ATTN_GATE'] = 'head' if hidden == 256 else 'none'
                if i:
                    item['env']['T64_RAGGED_FUSED_SILU'] = '1'
                path.write_text(json.dumps(item))
            self.assertEqual(compare(*self.roots)['candidate']['mode']['T64_RAGGED_FUSED_SILU'], '1')
            item['env']['T64_RAGGED_LAYOUT'] = 'transpose'
            item['runtime'].update(layout='transpose', compact=True)
            path.write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError, 'adopted card and shape path'):
                compare(*self.roots)
