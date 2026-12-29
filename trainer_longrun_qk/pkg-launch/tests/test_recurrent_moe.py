"""Tiny synthetic checks for the offline recurrent MoE reference."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from experiments.recurrent_moe import Config, RecurrentMoE


class RecurrentMoETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        cfg = Config.plain(vocab=16, width=16, q_heads=4, kv_heads=2, head_dim=4,
                     dense_width=24, expert_width=12, experts=4, top=2,
                     lexical_rank=3, bigrams=3, trigrams=2, hash_rows=37, hash_rank=4,
                     pkm_heads=2, half_keys=5, half_dim=3, picks=3, value_width=7)
        self.cfg = cfg
        keys = ([[4, 5], [2, 3], [3, 4]], [[2, 3, 4], [3, 4, 5]])
        self.model = RecurrentMoE(cfg, lexical_keys=keys, pkm=True)
        self.hashed = RecurrentMoE(cfg, lexical_hash=True, pkm=True)
        self.tokens = torch.tensor([[2, 3, 4, 5, 8, 2, 3, 4]])
        self.resets = torch.tensor([[False, False, False, False, True, False, False, False]])

    def test_full_geometry_on_meta(self):
        layouts = [(Config.plain(), 66_134_016), (Config.v6(), 68_493_312),
                   (Config.haidass(), 68_546_314)]
        with torch.device("meta"):
            self.assertTrue(RecurrentMoE().entry.attn.haidass)
            for cfg, body in layouts:
                with self.subTest(cfg=cfg):
                    model = RecurrentMoE(cfg, lexical_hash=True, pkm=True)
                    pkm = sum(p.numel() for p in model.pkm.parameters())
                    hashed = sum(p.numel() for p in model.lexical.parameters())
                    total = sum(p.numel() for p in model.parameters())
                    self.assertEqual(total - pkm - hashed, body)
                    self.assertEqual(hashed, 8_651_264)
                    self.assertEqual(pkm, 134_740_992)
                    self.assertIs(model.embed.weight, model.head.weight)
                    self.assertEqual(model.core[0].attn.out.in_features, cfg.q_heads * cfg.head_dim)
                    self.assertEqual(model.rope_rates.numel(), 16 if cfg.attention == "haidass" else 32)

    def test_attention_layouts_are_causal_and_reset_safe_with_gradients(self):
        layouts = [replace(self.cfg, attention="haidass", kv_heads=4),
                   replace(self.cfg, attention="haidass", kv_heads=4, pkm_query_half_layernorm=True),
                   replace(self.cfg, q_heads=6, kv_heads=2)]
        for cfg in layouts:
            with self.subTest(cfg=cfg):
                model = RecurrentMoE(cfg, lexical_hash=True, pkm=True)
                if model.entry.attn.haidass:
                    with torch.no_grad():
                        for block in (model.entry, *model.core, model.exit):
                            block.attn.canon[:, 1:].fill_(.13)
                packed, aux, _ = model(self.tokens, self.resets)
                first = model(self.tokens[:, :4])[0]
                second = model(self.tokens[:, 4:])[0]
                prefix = model(self.tokens[:, :2])[0]
                torch.testing.assert_close(packed, torch.cat((first, second), dim=1))
                torch.testing.assert_close(packed[:, :2], prefix)
                (packed.square().mean() + .01 * aux).backward()
                attn = model.core[1].attn
                params = [attn.out.weight]
                if attn.haidass:
                    params.extend([attn.canon, attn.q_norm.weight, attn.k_norm.weight,
                                   attn.head_gate.weight, attn.value_mix, model.entry.attn.qkv.weight])
                else:
                    params.extend([attn.q.weight, attn.k.weight, attn.v.weight])
                for p in params:
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_haidass_sdpa_uses_entry_value_in_two_visits(self):
        cfg = replace(self.cfg, attention="haidass", kv_heads=4)
        model = RecurrentMoE(cfg)
        first = model.entry.attn
        layer = model.core[0].attn
        with torch.no_grad():
            layer.value_mix.copy_(torch.tensor([0., 1.]))
        values = []
        sdpa = torch.nn.functional.scaled_dot_product_attention

        def record(q, k, v, **kwargs):
            values.append(v)
            return sdpa(q, k, v, **kwargs)

        with patch.object(torch.nn.functional, "scaled_dot_product_attention", side_effect=record):
            model(self.tokens, self.resets)
        self.assertIsNone(first.value_mix)
        self.assertEqual(len(values), 10)
        torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
        torch.testing.assert_close(values[0], values[5], rtol=0, atol=0)

    def test_console_and_pc_context_limits(self):
        for layout, factory in (("haidass", Config.haidass), ("v6", Config.v6)):
            for profile, cap in ((Config.console(layout), 128), (factory(), 512)):
                with self.subTest(layout=layout, cap=cap):
                    self.assertEqual(profile.max_seq_len, cap)
                    self.assertEqual((profile.q_heads, profile.kv_heads),
                                     (factory().q_heads, factory().kv_heads))
                    model = RecurrentMoE(replace(profile, vocab=16, width=16, head_dim=4,
                                                 dense_width=24, expert_width=12, experts=4, top=2))
                    self.assertEqual(model.generation_budget(cap), 0)
                    self.assertEqual(model.generation_budget(cap - 7), 7)
                    self.assertEqual(model.generation_budget(cap - 7, 5), 5)
                    self.assertEqual(model.generation_budget(cap - 7, 7), 7)
                    with self.assertRaisesRegex(ValueError, "remaining 7 IDs"):
                        model.generation_budget(cap - 7, 8)
                    with self.assertRaisesRegex(ValueError, "remaining 0 IDs"):
                        model.generation_budget(cap, 1)
                    with self.assertRaisesRegex(ValueError, "Prompt must contain"):
                        model.generation_budget(cap + 1)
                    with self.assertRaisesRegex(ValueError, f"exceeds {cap} tokens"):
                        model(torch.zeros((1, cap + 1), dtype=torch.long))
                    with torch.no_grad():
                        logits, _, _ = model(torch.zeros((1, cap), dtype=torch.long))
                    self.assertEqual(logits.shape, (1, cap, 16))

    def test_exact_lexical_hits_and_reset(self):
        memory = self.model.lexical
        ids = torch.tensor([[2, 3, 4, 5, 9]])
        positions = torch.tensor([[0, 1, 2, 0, 1]])
        rows = memory.rows(ids, positions)[0]
        torch.testing.assert_close(rows[[0, 3, 4]], torch.zeros(3, 3))
        torch.testing.assert_close(rows[1], memory.bi_values.weight[0])
        torch.testing.assert_close(rows[2], memory.bi_values.weight[1] + memory.tri_values.weight[0])

    def test_hashed_rows_and_no_cross_document_gradients(self):
        memory = self.hashed.lexical
        ids = torch.tensor([[11, 0, 2, 0, 2]])
        positions = torch.tensor([[0, 0, 1, 2, 3]])
        actual = memory.rows(ids, positions)[0].reshape(5, 4, memory.rank)
        self.assertEqual(actual[:2].count_nonzero().item(), 0)
        self.assertEqual(actual[2, 2:].count_nonzero().item(), 0)
        for i, table in enumerate(memory.tables[:2]):
            _, (offset, newest, _) = memory.HASHES[i]
            row = ((offset + newest * 2) % memory.PRIME) % memory.size
            torch.testing.assert_close(actual[2, i], table.weight[row])
        for i, table in enumerate(memory.tables[2:], 2):
            _, (offset, _, previous, _) = memory.HASHES[i]
            row = ((offset + previous * 2) % memory.PRIME) % memory.size
            torch.testing.assert_close(actual[3, i], table.weight[row])
        actual[:3].sum().backward()
        for i, table in enumerate(memory.tables):
            self.assertEqual(table.weight.grad.count_nonzero().item(), memory.rank if i < 2 else 0)

    def test_hashed_forward_and_gradients(self):
        model = self.hashed
        packed, auxiliary, _ = model(self.tokens, self.resets)
        second = model(self.tokens[:, 4:])[0]
        torch.testing.assert_close(packed[:, 4:], second)
        without_pkm = model(self.tokens, self.resets, pkm=False)[0]
        without_lex = model(self.tokens, self.resets, lexical=False)[0]
        self.assertFalse(torch.allclose(packed, without_pkm))
        self.assertFalse(torch.allclose(packed, without_lex))
        (packed.square().mean() + .01 * auxiliary).backward()
        for head in model.lexical.tables:
            self.assertGreater(head.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.lexical.gate.weight.grad.abs().sum().item(), 0)

    def test_product_key_selection_matches_exhaustive(self):
        pkm = self.model.pkm
        q = torch.randn(1, 2, pkm.heads, 2, pkm.half_dim)
        score, ids = pkm.select(q)
        all_halves = torch.einsum("...hsd,hsnd->...hsn", q, pkm.keys)
        all_pairs = all_halves[..., 0, :, None] + all_halves[..., 1, None, :]
        expected, expected_ids = all_pairs.flatten(-2).topk(pkm.picks)
        torch.testing.assert_close(score, expected)
        torch.testing.assert_close(ids, expected_ids)

    def test_product_key_query_half_layernorm(self):
        cfg = replace(self.cfg, attention="haidass", kv_heads=4)
        torch.manual_seed(112)
        control = RecurrentMoE(cfg, lexical_hash=True, pkm=True)
        torch.manual_seed(112)
        treated = RecurrentMoE(replace(cfg, pkm_query_half_layernorm=True),
                              lexical_hash=True, pkm=True)
        self.assertEqual(control.state_dict().keys(), treated.state_dict().keys())
        for name, value in control.state_dict().items():
            torch.testing.assert_close(value, treated.state_dict()[name], rtol=0, atol=0)

        x = torch.randn(2, 3, cfg.width)
        pkm = treated.pkm
        with torch.autocast("cpu", dtype=torch.bfloat16):
            projected = pkm.query(pkm.query_norm(x)).unflatten(-1, (cfg.pkm_heads, 2, cfg.half_dim))
            with patch.object(pkm, "select", wraps=pkm.select) as select:
                read = pkm.read(x)
        actual = select.call_args.args[0]
        self.assertEqual(projected.dtype, torch.bfloat16)
        self.assertEqual(actual.dtype, torch.float32)
        projected = projected.float()
        centered = projected - projected.mean(-1, keepdim=True)
        expected = centered * (centered.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        torch.testing.assert_close(actual, expected)
        with patch.object(control.pkm, "select", wraps=control.pkm.select) as select:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                control.pkm.read(x)
        torch.testing.assert_close(select.call_args.args[0], projected.to(torch.bfloat16))

        pkm.inject(x, read).square().mean().backward()
        for param in (pkm.query.weight, pkm.keys, pkm.gate.weight):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_product_key_placement_and_site_bypass(self):
        cfg = replace(self.cfg, attention="haidass", kv_heads=4)
        models = {}
        for placement in ("early", "late", "early+late"):
            torch.manual_seed(112)
            models[placement] = RecurrentMoE(replace(cfg, pkm_placement=placement), pkm=True)
        early, late, dual = models["early"], models["late"], models["early+late"]
        for net in (late, dual):
            torch.testing.assert_close(early.state_dict(), net.state_dict(), rtol=0, atol=0)

        events = []
        handles = [
            dual.core[1].register_forward_hook(lambda *_: events.append("block2")),
            dual.core[3].register_forward_hook(lambda *_: events.append("block4")),
            dual.exit.register_forward_pre_hook(lambda *_: events.append("exit")),
            dual.pkm.query.register_forward_pre_hook(lambda *_: events.append("read")),
            dual.pkm.gate.register_forward_pre_hook(lambda *_: events.append("inject")),
        ]
        try:
            packed = dual(self.tokens, self.resets)[0]
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(events, ["block2", "read", "block4", "inject",
                                  "block2", "read", "block4", "inject", "exit"])
        packed.square().mean().backward()
        for param in dual.pkm.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

        with torch.no_grad():
            args = self.tokens, self.resets
            for site in ("early", "late"):
                restricted = dual(*args, pkm_sites=(site,))[0]
                torch.testing.assert_close(restricted, models[site](*args)[0], rtol=0, atol=0)
                self.assertFalse(torch.equal(restricted, packed))
            torch.testing.assert_close(dual(*args, pkm_sites=())[0], dual(*args, pkm=False)[0],
                                       rtol=0, atol=0)
            first = dual(self.tokens[:, :4])[0]
            second = dual(self.tokens[:, 4:])[0]
            torch.testing.assert_close(packed, torch.cat((first, second), dim=1))
            torch.testing.assert_close(packed[:, :2], dual(self.tokens[:, :2])[0])
            with self.assertRaisesRegex(ValueError, "site was not configured"):
                late(*args, pkm_sites=("early",))

    @torch.no_grad()
    def test_causal_reset_isolation_and_switches(self):
        model = self.model.eval()
        tokens, resets = self.tokens, self.resets
        for lexical, pkm in ((False, False), (True, False), (False, True), (True, True)):
            options = dict(lexical=lexical, pkm=pkm)
            packed = model(tokens, resets, **options)[0]
            first = model(tokens[:, :4], **options)[0]
            second = model(tokens[:, 4:], **options)[0]
            prefix = model(tokens[:, :2], **options)[0]
            torch.testing.assert_close(packed, torch.cat((first, second), dim=1))
            torch.testing.assert_close(packed[:, :2], prefix)
        off = model(tokens, resets, lexical=False, pkm=False)[0]
        self.assertFalse(torch.allclose(off, model(tokens, resets, lexical=True, pkm=False)[0]))
        self.assertFalse(torch.allclose(off, model(tokens, resets, lexical=False, pkm=True)[0]))

    def test_shared_body_distinct_visits_and_gradients(self):
        model = self.model
        self.assertIs(model.embed.weight, model.head.weight)
        kv = []
        calls = dict(lexical=0, pkm=0)

        def count(name):
            def hook(*_):
                calls[name] += 1
            return hook

        handles = [
            model.core[0].attn.k.register_forward_hook(lambda _m, _x, y: kv.append(y)),
            model.lexical.register_forward_hook(count("lexical")),
            model.pkm.query.register_forward_hook(count("pkm")),
        ]
        try:
            logits, aux, terms = model(self.tokens, self.resets)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, dict(lexical=1, pkm=1))
        self.assertEqual(len(kv), 2)
        self.assertFalse(torch.allclose(*kv))
        self.assertEqual(terms.shape, (8,))
        torch.testing.assert_close(aux, terms.mean())
        (logits.square().mean() + .01 * aux).backward()
        params = [
            model.pass_vectors, model.entry_gate.weight, model.lexical.bi_values.weight,
            model.lexical.tri_values.weight, model.pkm.keys, model.pkm.values.weight,
            model.pkm.query.weight, model.pkm.gate.weight,
        ]
        params.extend(router.weight for block in model.core for router in block.routers)
        for param in params:
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
