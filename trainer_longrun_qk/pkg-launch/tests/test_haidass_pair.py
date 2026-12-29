"""Small CPU checks for matched initialization, PKM use and continuation."""
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from experiments import haidass_pair as study
from experiments import haidass_broad64 as scorer
from experiments import haidass_replica as replica
from experiments import lean_extension
from experiments import recurrent_moe as ref
from experiments import recurrent_pilot as pilot


class HaidassTest(unittest.TestCase):
    def setUp(self):
        self.cfg = ref.Config.haidass(vocab=32, width=16, head_dim=4, dense_width=24,
                                     expert_width=12, experts=4, top=2, hash_rows=37,
                                     hash_rank=4, pkm_heads=2, half_keys=5, half_dim=3,
                                     picks=3, value_width=7, q_heads=4, kv_heads=4)
        self.pair = study.models(ref, self.cfg, pilot.SEED)

    def test_pilot_initializations(self):
        for name, model in self.pair.items():
            old = pilot.pair(ref, [self.cfg, self.cfg], pkm=name == "on", phrases=False)[0][0]
            self.assertIsNone(model.lexical)
            for k, v in old.state_dict().items():
                self.assertTrue(torch.equal(v, model.state_dict()[k]), k)

    def test_panels(self):
        held = torch.randint(1, 32, (3, 4, 512))
        held[2] = torch.arange(512)
        net = self.pair["on"]
        memory = net.pkm
        result = study.panels(pilot, net, held, 2, tokens=512)
        self.assertIs(net.pkm, memory)
        for length in (128, 512):
            read = result[str(length)]
            self.assertEqual(read["pkm"]["picks"], 2048 * 2 * 3)
            control = pilot.evaluate(self.pair["off"], held, length, 2, tokens=512)
            self.assertEqual(read["bypass"], control)

    def test_early_only_keeps_body_and_adamw(self):
        source, body = self.pair["on"], self.pair["off"]
        opt = torch.optim.AdamW(source.parameters())
        batch = pilot.windows(torch.randint(1, 32, (3, 4, 8)), 8)
        pilot.update(source, opt, batch, 1)
        new = torch.optim.AdamW(body.parameters())
        state = dict(model=source.state_dict(), optimizer=opt.state_dict())
        lean_extension.retain_body(source, state, body, new)
        self.assertIsNone(body.pkm)
        self.assertIs(body.embed.weight, body.head.weight)
        named = dict(source.named_parameters())
        for name, param in body.named_parameters():
            self.assertTrue(torch.equal(param, named[name]), name)
            for field in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(new.state[param][field], opt.state[named[name]][field]), name)
        tokens = torch.randint(1, 32, (2, 8))
        self.assertTrue(torch.equal(source(tokens, pkm=False)[0], body(tokens)[0]))
        pilot.update(body, new, batch, 2)
        self.assertTrue(all(int(v["step"]) == 2 for v in new.state.values()))

    def test_final_quarter_checkpoint_lineage(self):
        identity = dict(config=asdict(self.cfg), pkm=False, phrases=False,
                        model_sha=scorer.MODEL, pilot_sha=scorer.PILOT, stream_revision=scorer.SOURCE,
                        cursor_after_4096=1, cursor_after_16384=2, cursor_after_32768=3,
                        train=list(map(str, range(256))), pkm_until=24576,
                        pkm_parent_zhash=lean_extension.ON_24576,
                        cooldown=dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear"))
        state = dict(identity=identity, step=32768, reports=[
            dict(arm="on", start=16384, step=24576), dict(arm="off", start=24576, step=32768)])
        with patch.object(scorer.subprocess, "check_output", return_value=scorer.LATE_BATCHES.encode()):
            def check():
                return scorer.checkpoint_identity(state, self.cfg, "off", 32768, pkm_until=24576)
            self.assertIs(check(), identity)
            with self.assertRaises(ValueError):
                scorer.checkpoint_identity(state, self.cfg, "off", 32768)
            for field, value in (("pkm_until", 16384), ("pkm_parent_zhash", "other")):
                with patch.dict(identity, {field: value}), self.assertRaises(ValueError):
                    check()
            state["reports"][-1]["start"] = 16384
            with self.assertRaises(ValueError):
                check()

    def test_replica_changes_seed_only(self):
        import json
        original = dict(seed=181218, train=list(range(128)), cursor_after_4096=[1],
                        cursor_after_16384=[2])
        first = replica.prefix(original, 4096)
        self.assertEqual(first, dict(seed=181220, train=list(range(32)), cursor_after_4096=[1]))
        self.assertEqual(replica.prefix(original, 16384), dict(original, seed=181220))
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(until=16384, preflight=False, parent=Path(folder))
            path = args.parent / "result.json"
            rows = {arm: [dict(step=4096, arm=arm)] for arm in ("on","off")}
            path.write_text(json.dumps(dict(common=first, **rows)))
            self.assertEqual(replica.parent_for(args, original), first)
            for bad in (dict(seed=181218), dict(cursor_after_4096=[2]), dict(train=[0])):
                path.write_text(json.dumps(dict(common=dict(first, **bad), **rows)))
                with self.assertRaises(ValueError):
                    replica.parent_for(args, original)
        models = study.models(ref, self.cfg, replica.SEED)
        self.assertFalse(torch.equal(self.pair["off"].embed.weight, models["off"].embed.weight))
        self.assertTrue(torch.equal(models["on"].embed.weight, models["off"].embed.weight))

    def test_resume(self):
        batch = pilot.windows(torch.randint(1, 32, (3, 4, 8)), 8)
        net = self.pair["on"]
        opt = torch.optim.AdamW(net.parameters())
        pilot.update(net, opt, batch, 1)
        with tempfile.TemporaryDirectory() as folder, patch.object(study, "SAVES", (1,)):
            path = Path(folder) / "state.pt"
            study.save(path, net, opt, 1, {"seed": 1}, [])
            rng = torch.get_rng_state()
            pilot.update(net, opt, batch, 2)
            new = study.models(ref, self.cfg, 22)["on"]
            new_opt = torch.optim.AdamW(new.parameters())
            self.assertEqual(study.restore(path, new, new_opt, {"seed": 1}), (1, []))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            pilot.update(new, new_opt, batch, 2)
            for k, v in new.state_dict().items():
                self.assertTrue(torch.equal(v, net.state_dict()[k]), k)
            with self.assertRaises(ValueError):
                study.restore(path, new, new_opt, {"seed": 2})

    def test_extension_keeps_parent_and_recovers_child(self):
        net = self.pair["off"]
        opt = torch.optim.AdamW(net.parameters())
        batch = pilot.windows(torch.randint(1, 32, (3, 4, 8)), 8)
        pilot.update(net, opt, batch, 4096)
        original = dict(train=list(range(32)), cursor_after_4096={"source": [321, 44, 0]})
        extended = dict(original, train=list(range(128)), cursor_after_16384={"source": [999, 123, 0]})
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder) / "parent.pt"
            child = Path(folder) / "child.pt"
            study.save(parent, net, opt, 4096, original, [{"step": 4096}])
            fresh = study.models(ref, self.cfg, 9)["off"]
            new_opt = torch.optim.AdamW(fresh.parameters())
            step, reports = study.resume_arm(child, fresh, new_opt, extended, True, parent)
            self.assertEqual(step, 4096)
            for model, optimizer in ((net, opt), (fresh, new_opt)):
                pilot.update(model, optimizer, batch, step + 1)
            for k, v in net.state_dict().items():
                self.assertTrue(torch.equal(v, fresh.state_dict()[k]), k)
            study.save(child, fresh, new_opt, 8192, extended, reports)
            self.assertEqual(study.resume_arm(child, net, opt, extended, True, parent)[0], 8192)
            self.assertEqual(study.restore(parent, net, opt, original)[0], 4096)
            with self.assertRaises(ValueError):
                study.resume_arm(child, net, opt, dict(extended, cursor_after_4096={}), False, parent)

    def test_late_window_does_not_replay_first_128_batches(self):
        net = self.pair["off"]
        opt = torch.optim.AdamW(net.parameters())
        batch = pilot.windows(torch.randint(1, 32, (3, 4, 8)), 8)
        pilot.update(net, opt, batch, 16384)
        prior = dict(train=list(range(128)), cursor_after_4096={"x": [1024, 0, 0]},
                     cursor_after_16384={"x": [4096, 1, 0]})
        full = dict(prior, train=list(range(256)), cursor_after_32768={"x": [8192, 2, 0]})
        first, reads = study.window(full)
        self.assertEqual((first, reads), (16384, (24576, 32768)))
        self.assertEqual(divmod(reads[0] - first, 128), (64, 0))
        with tempfile.TemporaryDirectory() as folder:
            parent, child = Path(folder) / "parent.pt", Path(folder) / "child.pt"
            study.save(parent, net, opt, first, prior, [{"step": first}])
            fresh = study.models(ref, self.cfg, 9)["off"]
            new_opt = torch.optim.AdamW(fresh.parameters())
            self.assertEqual(study.resume_arm(child, fresh, new_opt, full, False, parent)[0], first)
            study.save(child, fresh, new_opt, reads[0], full, [{"step": reads[0]}])
            self.assertEqual(study.resume_arm(child, net, opt, full, True, parent)[0], reads[0])
            with self.assertRaises(ValueError):
                study.resume_arm(child, net, opt, dict(full, cursor_after_16384={}), False, parent)
