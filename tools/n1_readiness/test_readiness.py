"""Host fixtures only. Every synthetic capture is created inside a temporary directory."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
import zlib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blind
import compare
import routing
import verify
from physical import check, digest, host_ns


def h(s):
    return sha256(str(s).encode()).hexdigest()


def write(f, data):
    f.write_text(json.dumps(data, allow_nan=False))


def score(f, n, loss, keys, checkpoint="test", step=16384, panel=None, **extra):
    meta = {
        "width": 128,
        "targets": sum(map(int, n)),
        "mean_nll": float(sum(loss) / sum(n)),
        "layout": ["256", "64", "32"],
        "ckpt_sha256": h(checkpoint),
        "set_sha256": panel or h("data"),
        "scorer": h("scorer"),
        "progress": [1, step, 130000, 123456],
    }
    meta.update(extra)
    np.savez(f, targets=n, nll=loss, window_sha=keys, meta=json.dumps(meta))


def stats(ckpt, panel, positions=128):
    sets = {}
    for w in (128, 512):
        for mode in ("float", "w8"):
            sets[f"doc{w}_{mode}"] = {
                "width": w,
                "mode": mode,
                "geometry": {
                    "experts": 256,
                    "topk": 32,
                    "passes": 3,
                    "sites": 15,
                    "expert_hidden": 64,
                },
                "ckpt_sha256": ckpt,
                "progress": [1, 16384, 130000, 123456],
                "rows": 8,
                "set_sha256": panel if w == 128 else h("doc512"),
                "sites": [
                    {
                        "site": i,
                        "visit": i // 5,
                        "tokens": positions * 32,
                        "hist": [positions // 8] * 256,
                        "dead_experts": 0,
                        "max_over_mean": 1.0,
                        "margin_logit": {"mean": 0.125},
                    }
                    for i in range(15)
                ],
            }
    return sets


def physical(folder, label, tok, ms=900):
    run = "synthetic-" + label
    exp = h("export" + label)
    boot = {
        "boots": [],
        "run_id": run,
        "source": "physical-n64",
        "display": [320, 240, 16],
        "kernels": "real",
        "sd": "real",
        "replay_source": "packed-cpu",
        "replay_engine_sha256": h("cpu"),
        "logit_format": "crc32-f32be-2048",
        "checkpoint_sha256": h(label),
        "tokenizer_sha256": tok,
        "packed_export_sha256": exp,
    }
    (folder / "rom.z64").write_bytes(run.encode())
    boot["rom_sha256"] = digest(folder / "rom.z64")
    man = {"schema": "t64.hil-manifest.v0", "run_id": run, "prompts": []}
    cap = {
        "schema": "t64.g1score.capture.v1",
        "run_id": run,
        "prompts": [],
        "rdram_high_water_bytes": 8200000,
    }
    rep = {"schema": "t64.cpu-replay.v1", "run_id": run, "prompts": []}
    for p in range(5):
        pid = f"prompt-{p}"
        b = {
            "prompt_id": pid,
            "boot_id": run + str(p),
            "cold_boot": True,
            "guards_ok": True,
            "rollover_ok": True,
            "input_ids": [p + 1],
            "bad_words": 0,
            "sd_failures": 0,
            "dma_errors": 0,
        }
        boot["boots"].append(b)
        stamps = []
        items = []
        ids = []
        crcs = []
        raw = np.zeros((256, 2048), dtype=">f4")
        begin = datetime(
            2026,
            1,
            2 if label == "candidate" else 1,
            p,
            0,
            tzinfo=timezone(timedelta(hours=-8)),
        )
        for i in range(256):
            t = begin + timedelta(milliseconds=i * ms)
            stamps.append({"token_index": i, "host_time": t.isoformat()})
            v = (i + p) % 2047 + 1
            raw[i, v] = 1
            crc = f"{zlib.crc32(raw[i].tobytes()):08x}"
            ids.append(v)
            crcs.append(crc)
            items.append(
                {
                    "token_index": i,
                    "token_id": v,
                    "committed": True,
                    "visible": True,
                    "logit_crc": crc,
                }
            )
        f = folder / f"replay-{p}.f32be"
        raw.tofile(f)
        b["logits_sha256"] = digest(f)
        common = {
            "prompt_id": pid,
            "packed_export_sha256": exp,
            "sampler_settings": {"mode": "greedy"},
        }
        man["prompts"].append(dict(**common, token_timestamps=stamps))
        cap["prompts"].append({"prompt_id": pid, "tokens": items})
        rep["prompts"].append(dict(**common, token_ids=ids, token_logit_crcs=crcs))
    for key, data in [("manifest", man), ("capture", cap), ("replay", rep)]:
        f = folder / (key + ".json")
        write(f, data)
        boot[key + "_sha256"] = digest(f)
    write(folder / "boots.json", boot)
    elapsed = 255 * ms * 1000000
    u = {
        "schema": "t64.useful-ns.v1",
        "collector_sha256": h("collector"),
        "boots_sha256": digest(folder / "boots.json"),
        "prompts": [],
    }
    for b in boot["boots"]:
        active = {
            key: [[0, elapsed * (65 if label == "candidate" else 60) // 100]]
            for key in ("cpu", "rsp", "pi")
        }
        u["prompts"].append(
            {
                "boot_id": b["boot_id"],
                "prompt_id": b["prompt_id"],
                "elapsed_ns": elapsed,
                "active": active,
            }
        )
    write(folder / "utilization.json", u)


def create_ballots(root, panel, a, b):
    dest = root / "blind"
    blind.package(panel, a, b, dest)
    mapping = verify.read(dest / "mapping.json")
    for j, family in enumerate(["ds4", "ernie", "beam"]):
        identity = {
            "model": family,
            "variant": "max" if j != 1 else "high",
            "model_sha256": h(family),
            "work_id": f"fixture/{j}",
        }
        data = mapping["ballots"][j]
        rows = []
        for token, (mode, k, flip) in data["order"].items():
            preferred = int(k[-3:]) <= 60 if mode == "greedy" else False
            side = "A" if preferred != bool(flip) else "B"
            rows.append(
                {
                    "id": token,
                    "choice": side,
                    "factuality": side,
                    "persona": side,
                    "coherence": side,
                }
            )
        write(
            dest / f"votes{j}.json",
            dict(**identity, ballot_sha256=data["sha256"], ratings=rows),
        )
        votes = [{"id": key, "choice": ans} for key, ans in data["key"].items()]
        write(
            dest / f"calibration-votes{j}.json",
            dict(**identity, ballot_sha256=data["calibration_sha256"], ratings=votes),
        )


def bundle(root):
    panel = [
        {"id": f"{kind}{i:03d}", "kind": kind, "prompt": f"Synthetic {kind} number {i}"}
        for kind in ("fact", "chat")
        for i in range(1, 101)
    ]
    write(root / "panel.json", panel)
    (root / "inputs.jsonl").write_text("synthetic panel fixture")
    write(
        root / "tokenizer.json", {"model": {"vocab": {"a" * i: i for i in range(2048)}}}
    )
    raw = np.zeros((8, 5, 128), dtype=np.int16)
    raw[:, 4] = 1
    raw[:, 0, 0] = np.arange(8) + 1
    np.save(root / "doc128.npy", raw)
    ids = np.arange(8)
    np.savez(
        root / "sel_meta.npz",
        doc128=np.stack((ids % 2, ids, ids, ids * 0, ids * 0), axis=1),
    )
    pins = {k: digest(root / k) for k in verify.PINS}
    ledger = compare.directory_ledger(root / "doc128.npy", root / "sel_meta.npz")
    n = ledger["targets"]
    key = ledger["window_sha"]
    pool = [
        {"packed_export_sha256": h("exportcontrol"), "qualified": True, "worst_ms": 900}
    ]
    write(root / "selection.json", {"pool": pool})
    for name, side in [("candidate", 1), ("control", 2)]:
        f = root / name
        f.mkdir()
        physical(f, name, pins["tokenizer.json"], 1100 if side == 1 else 900)
        arm = {
            "role": name,
            "confirmation_updates": 16384,
            "confirmation_start": [0, 0, 0, 0],
            "status": "mature",
            "scoring_device": "flux-3070",
            "training_stream_sha256": h("training"),
            "trainer_sha256": h("trainer"),
            "checkpoint_sha256": h(name),
            "packed_export_sha256": h("export" + name),
            "seed": 73,
            "target_count": 123456,
            "comparator": "fastest-qualified-current-n1",
            "selection_record_sha256": digest(root / "selection.json"),
            "scores": {},
        }
        for mode in verify.STAGES:
            out = f / (mode + ".npz")
            score(
                out,
                n,
                np.array([255 + side + 0.002 * i * side for i in ids]),
                key,
                name,
                panel=pins["doc128.npy"],
                arithmetic=mode,
                packed_export_sha256=arm["packed_export_sha256"],
            )
            arm["scores"][mode] = {
                "sha256": digest(out),
                "checkpoint_sha256": h(name),
                "step": 16384,
                "packed_export_sha256": arm["packed_export_sha256"],
                "arithmetic": mode,
            }
        write(f / "routing.json", stats(h(name), pins["doc128.npy"], positions=1024))
        arm["routing_sha256"] = digest(f / "routing.json")
        write(f / "arm.json", arm)
        answer = {"text": "a" * side, "tokens": 1, "token_ids": [side], "eos": True}
        write(
            f / "answers.json",
            {
                "context": 128,
                "seed": 121919,
                "panel_sha256": pins["panel.json"],
                "engine_sha256": h("engine"),
                "tokenizer_sha256": pins["tokenizer.json"],
                "checkpoint_sha256": h(name),
                "inputs_sha256": pins["inputs.jsonl"],
                "packed_export_sha256": arm["packed_export_sha256"],
                "settings": {
                    "max_new": 64,
                    "stop_id": 0,
                    "sample_temperature": 0.8,
                    "sample_top_p": 0.9,
                },
                "answers": [
                    {"id": p["id"], "greedy": answer, "sample": answer} for p in panel
                ],
            },
        )
    create_ballots(
        root,
        root / "panel.json",
        root / "candidate/answers.json",
        root / "control/answers.json",
    )
    return pins


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = TemporaryDirectory()
        cls.r = Path(cls.work.name)
        cls.pins = bundle(cls.r)
        cls.c = cls.r / "candidate"
        cls.b = cls.r / "blind"

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    @contextmanager
    def change(self, file, edit):
        old = file.read_bytes()
        try:
            data = json.loads(old)
            edit(data)
            write(file, data)
            yield
        finally:
            file.write_bytes(old)

    def verify(self):
        with patch.dict(verify.PINS, self.pins):
            return verify.verify(self.r)

    def grade(self):
        return blind.grade(
            self.r / "panel.json",
            self.c / "answers.json",
            self.r / "control/answers.json",
            self.b,
        )

    def test_whole(self):
        result = self.verify()
        self.assertEqual(result["status"], "REVIEW")
        self.assertEqual(result["blind"]["results"]["greedy"]["choice"]["wins"], 120)
        self.assertEqual(result["blind"]["results"]["sample"]["choice"]["wins"], 0)
        self.assertEqual(len(verify.read(self.b / "owner.json")), 20)

    def test_real_pins_reject_fixture(self):
        with self.assertRaisesRegex(ValueError, "panel.json"):
            verify.verify(self.r)

    def test_incomplete_exit(self):
        x = subprocess.run(
            [sys.executable, "-OB", str(HERE / "verify.py"), str(self.r / "missing")],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual((x.returncode, json.loads(x.stdout)["status"]), (1, "HOLD"))

    def test_release_rules(self):
        for ms, delta, se, v, ok in [
            (990, -0.02, 0.001, False, True),
            (1001, -0.02, 0.001, False, False),
            (1200, 0, 0.001, True, False),
            (1030, 0, 0.001, True, True),
            (1200.001, 0, 0, True, False),
            (1010, 0.003, 0.001, True, False),
            (900, 0.005, 0, True, False),
            (900, 0, 0.01, False, False),
        ]:
            with self.subTest(ms=ms, delta=delta):
                self.assertEqual(verify.decision(ms, 900, delta, se, v)["eligible"], ok)
        with self.assertRaises(ValueError):
            verify.decision(900, 900, float("nan"), 0, True)

    def test_utilization(self):
        v = self.verify()
        self.assertTrue(v["decision"]["needs_utilization_gain"])
        self.assertEqual(
            v["utilization"]["mean_change_pp"], {"cpu": 5, "rsp": 5, "pi": 5}
        )
        self.assertTrue(
            verify.decision(1200, 900, 0, 0.001, True, utilization_improved=True)[
                "eligible"
            ]
        )
        self.assertFalse(
            verify.decision(1200.001, 900, 0, 0.001, True, utilization_improved=True)[
                "eligible"
            ]
        )
        self.assertFalse(
            verify.decision(1100, 900, 0, 0.001, False, utilization_improved=True)[
                "eligible"
            ]
        )
        f = self.c / "utilization.json"
        initial = f.read_bytes()
        try:
            f.unlink()
            self.assertIn(
                "full-machine utilization improvement unproven",
                self.verify()["reasons"],
            )
        finally:
            f.write_bytes(initial)
        for edit in (
            lambda d: d.update(boots_sha256=h("stale")),
            lambda d: d.update(collector_sha256=h("other")),
            lambda d: d["prompts"][0].update(elapsed_ns=12),
            lambda d: d["prompts"][0]["active"]["rsp"].append([1, 2]),
            lambda d: d["prompts"][0]["active"].pop("cpu"),
        ):
            with self.change(f, edit), self.assertRaises(ValueError):
                self.verify()
        with self.change(
            f, lambda d: [p["active"].update(pi=[[0, 1]]) for p in d["prompts"]]
        ):
            result = self.verify()
            self.assertTrue(result["utilization"]["mixed"])
            self.assertEqual(result["status"], "HOLD")

    def test_single_prompt_can_reverse_utilization_mean(self):
        good = self.verify()["utilization"]
        self.assertEqual(good["sensitive_to_omitting"], [])
        self.assertEqual(good["leave_one_pair_out_pp"]["cpu"], [5, 5])
        path = self.c / "utilization.json"
        first = verify.read(path)["prompts"][0]["prompt_id"]

        def isolate(data):
            for j, row in enumerate(data["prompts"]):
                busy = row["elapsed_ns"] * (90 if j == 0 else 59) // 100
                for unit in row["active"]:
                    row["active"][unit] = [[0, busy]]

        with self.change(path, isolate):
            stats = self.verify()["utilization"]
            self.assertTrue(stats["improved"])
            self.assertEqual(stats["mean_change_pp"]["pi"], 5.2)
            self.assertEqual(stats["sensitive_to_omitting"], [first])
            self.assertEqual(stats["leave_one_pair_out_pp"]["pi"], [-1, 6.75])

    def test_cross_arm_overlap(self):
        def replay_timestamps(d):
            for row in d["prompts"]:
                for t in row["token_timestamps"]:
                    t["host_time"] = t["host_time"].replace("2026-01-02", "2026-01-01")

        with (
            self.change(self.c / "manifest.json", replay_timestamps),
            self.change(
                self.c / "boots.json",
                lambda d: d.update(manifest_sha256=digest(self.c / "manifest.json")),
            ),
            self.assertRaisesRegex(ValueError, "concurrently"),
        ):
            self.verify()

    def test_false_duration_match(self):
        for fake in ({"target_count": 1}, {"confirmation_start": [0, 1, 0, 0]}):
            with (
                self.change(self.c / "arm.json", lambda d, fake=fake: d.update(fake)),
                self.change(
                    self.r / "control/arm.json", lambda d, fake=fake: d.update(fake)
                ),
                self.assertRaisesRegex(ValueError, "confirmation counters"),
            ):
                self.verify()

    def test_coverage(self):
        self.assertTrue(blind.tally(["A"] * 4 + ["tie"] * 196)["win"])

        def edit(votes):
            order = verify.read(self.b / "mapping.json")["ballots"][
                int(votes["work_id"][-1])
            ]["order"]
            for row in votes["ratings"]:
                if int(order[row["id"]][1][-3:]) > 2:
                    row["choice"] = "tie"

        with (
            self.change(self.b / "votes0.json", edit),
            self.change(self.b / "votes1.json", edit),
        ):
            res = self.grade()
            self.assertEqual(res["results"]["greedy"]["choice"]["wins"], 4)
            self.assertFalse(res["primary_win"])

    def test_near_tie(self):
        self.assertFalse(blind.tally(["A"] * 113 + ["B"] * 87)["win"])
        self.assertTrue(blind.tally(["A"] * 114 + ["B"] * 86)["win"])
        self.assertEqual(blind.adjudicate(["A", "B", "tie"]), "tie")

    def test_judges(self):
        for name, edit in [
            ("votes1", lambda x: x.update(model="qwen4")),
            ("votes1", lambda x: x.update(model="ds4", variant="max")),
            ("votes1", lambda x: x["ratings"].pop()),
            ("votes0", lambda x: x.update(variant="low")),
            ("votes0", lambda x: x.update(ballot_sha256="x")),
            (
                "calibration-votes1",
                lambda x: [row.update(choice="A") for row in x["ratings"]],
            ),
            ("judge2", lambda x: x[0].update(A="altered")),
        ]:
            with (
                self.subTest(name=name),
                self.change(self.b / (name + ".json"), edit),
                self.assertRaises(ValueError),
            ):
                self.grade()

    def test_changed_outputs(self):
        for edit in (
            lambda x: x.update(seed=123),
            lambda x: x["answers"].pop(),
            lambda x: x["answers"][0]["greedy"].update(
                token_ids=[1], text="wrong text"
            ),
            lambda x: x["answers"][2]["sample"].update(eos=False),
        ):
            with (
                self.change(self.c / "answers.json", edit),
                self.assertRaises(ValueError),
            ):
                self.verify()

    def test_judgment_integrity(self):
        with (
            self.change(
                self.b / "mapping.json", lambda x: x["ballots"][0]["order"].popitem()
            ),
            self.assertRaises(ValueError),
        ):
            self.grade()
        with (
            self.change(self.b / "owner.json", lambda x: x[0].update(A="wrong")),
            self.change(
                self.b / "mapping.json",
                lambda x: x["owner"].update(sha256=digest(self.b / "owner.json")),
            ),
            self.assertRaisesRegex(ValueError, "owner pair changed"),
        ):
            self.grade()

    def test_relabeled_score(self):
        path = self.c / "console.npz"
        original = path.read_bytes()
        with np.load(path, allow_pickle=False) as z:
            record = dict(z)
        try:
            for edit, reason in [
                ({"arithmetic": "float"}, "stage identity"),
                ({"packed_export_sha256": h("other")}, "score export"),
                ({"scorer": h("changed")}, "different scorers"),
                ({"progress": [1, 16384, 2, 4]}, "mismatched QAT"),
            ]:
                meta = json.loads(str(record["meta"]))
                meta.update(edit)
                np.savez(path, **dict(record, meta=json.dumps(meta)))
                with (
                    self.subTest(edit=edit),
                    self.change(
                        self.c / "arm.json",
                        lambda x: x["scores"]["console"].update(sha256=digest(path)),
                    ),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    self.verify()
        finally:
            path.write_bytes(original)

    def test_comparator(self):
        f = self.r / "selection.json"
        for extra in (
            {"packed_export_sha256": h("other"), "qualified": True, "worst_ms": 899},
            {"packed_export_sha256": h("other"), "qualified": 1, "worst_ms": 800},
            {
                "packed_export_sha256": h("exportcontrol"),
                "qualified": True,
                "worst_ms": 900,
            },
        ):
            with (
                self.change(f, lambda x, extra=extra: x["pool"].append(extra)),
                self.change(
                    self.r / "control/arm.json",
                    lambda x: x.update(selection_record_sha256=digest(f)),
                ),
                self.assertRaises(ValueError),
            ):
                self.verify()

    def test_boot_workload(self):
        for edit in ({"input_ids": [42]}, {"boot_id": "synthetic-control1"}):
            with (
                self.change(
                    self.c / "boots.json",
                    lambda x, edit=edit: x["boots"][0].update(edit),
                ),
                self.assertRaises(ValueError),
            ):
                self.verify()

        def mode(data):
            data["prompts"][0]["sampler_settings"]["mode"] = "misspelled"

        with (
            self.change(self.c / "manifest.json", mode),
            self.change(self.c / "replay.json", mode),
            self.change(
                self.c / "boots.json",
                lambda x: x.update(
                    manifest_sha256=digest(self.c / "manifest.json"),
                    replay_sha256=digest(self.c / "replay.json"),
                ),
            ),
            self.assertRaisesRegex(ValueError, "greedy replay required"),
        ):
            self.verify()

    def test_score_stage_contract(self):
        for edit in (
            lambda x: x.update(confirmation_updates=4096),
            lambda x: x.update(scoring_device="4090"),
            lambda x: x.update(seed=4),
            lambda x: x["scores"]["console"].update(arithmetic="float"),
            lambda x: x["scores"]["ptq"].update(checkpoint_sha256=h("other")),
        ):
            with self.change(self.c / "arm.json", edit), self.assertRaises(ValueError):
                self.verify()

    def test_routing(self):
        x = stats(h("checkpoint"), h("set"))
        self.assertTrue(routing.evaluate(x)["passed"])
        row = x["doc128_float"]["sites"][4]
        row.update(
            hist=[0] * 16 + [32] * 16 + [16] * 224, dead_experts=16, max_over_mean=2.0
        )
        self.assertFalse(routing.evaluate(x)["passed"])
        row["hist"][200] = 999
        with self.assertRaises(ValueError):
            routing.evaluate(x)

    def test_nan_and_masks(self):
        a = self.r / "a.npz"
        b = self.r / "b.npz"
        score(a, [4, 0, 4], [2, 0, 3], [1, 2, 3])
        score(b, [4, 0, 4], [3, 0, 2], [1, 2, 3])
        self.assertEqual(compare.paired(a, b, groups=["a", "b", "c"])["groups"], 2)
        with self.assertRaises(ValueError):
            compare.paired(a, b, groups=[1, 0, 1])
        for n, ell, k in [
            ([4, 0, 4], [3, 0, 2], [3, 2, 1]),
            ([3, 0, 4], [3, 0, 2], [1, 2, 3]),
            ([4, 0, 4], [2, 1, 3], [1, 2, 3]),
            ([4, 0, 4], [2, 0, np.nan], [1, 2, 3]),
        ]:
            score(b, n, ell, k)
            with self.assertRaises(ValueError):
                compare.paired(a, b)

    def test_capture_rules(self):
        for field, t in [
            ("cold_boot", False),
            ("rollover_ok", False),
            ("guards_ok", False),
            ("bad_words", 1),
            ("sd_failures", 1),
            ("dma_errors", 1),
            ("boot_id", "synthetic-candidate1"),
            ("input_ids", [2]),
        ]:
            with (
                self.subTest(field=field),
                self.change(
                    self.c / "boots.json",
                    lambda x, field=field, t=t: x["boots"][0].update({field: t}),
                ),
                self.assertRaises(ValueError),
            ):
                check(self.c, replay_logits=True)
        for field, t in [
            ("source", "simulation"),
            ("kernels", "sleep"),
            ("sd", "stub"),
            ("display", [640, 240, 16]),
        ]:
            with (
                self.change(
                    self.c / "boots.json",
                    lambda x, field=field, t=t: x.update({field: t}),
                ),
                self.assertRaises(ValueError),
            ):
                check(self.c)

    def test_same_wrong_crc(self):
        with (
            self.change(
                self.c / "capture.json",
                lambda x: x["prompts"][0]["tokens"][0].update(logit_crc="deadbeef"),
            ),
            self.change(
                self.c / "replay.json",
                lambda x: x["prompts"][0]["token_logit_crcs"].__setitem__(
                    0, "deadbeef"
                ),
            ),
            self.change(
                self.c / "boots.json",
                lambda x: x.update(
                    capture_sha256=digest(self.c / "capture.json"),
                    replay_sha256=digest(self.c / "replay.json"),
                ),
            ),
        ):
            self.assertFalse(check(self.c)["raw_replay"])
            with self.assertRaisesRegex(ValueError, "raw logit CRC"):
                check(self.c, replay_logits=True)

    def test_host_ns(self):
        self.assertEqual(
            host_ns("2026-01-01T01:00:00.000000001+01:00")
            - host_ns("2026-01-01T00:00:00Z"),
            1,
        )
        for bad in ("yesterday", "2026-11-01T10:30:00", "2026-11-01T10:30:00+01:96"):
            with self.assertRaises(ValueError):
                host_ns(bad)

    def test_forged_memory_and_time(self):
        for field, value in [
            ("rdram_high_water_bytes", 8388609),
            ("rdram_high_water_bytes", 0),
        ]:
            with (
                self.change(
                    self.c / "capture.json",
                    lambda x, field=field, value=value: x.update({field: value}),
                ),
                self.change(
                    self.c / "boots.json",
                    lambda x: x.update(capture_sha256=digest(self.c / "capture.json")),
                ),
                self.assertRaisesRegex(ValueError, "RDRAM"),
            ):
                check(self.c)
        with (
            self.change(
                self.c / "manifest.json",
                lambda x: x["prompts"][1].update(
                    token_timestamps=x["prompts"][0]["token_timestamps"]
                ),
            ),
            self.change(
                self.c / "boots.json",
                lambda x: x.update(manifest_sha256=digest(self.c / "manifest.json")),
            ),
            self.assertRaisesRegex(ValueError, "overlapping boots"),
        ):
            check(self.c)


if __name__ == "__main__":
    unittest.main()
