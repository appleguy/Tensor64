"""Tiny synthetic checks for the offline recurrent MoE reference."""
import unittest

import torch

from experiments.recurrent_moe import Config, RecurrentMoE


class RecurrentMoETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        cfg = Config(vocab=16, width=16, q_heads=4, kv_heads=2, head_dim=4,
                     dense_width=24, expert_width=12, experts=4, top=2,
                     lexical_rank=3, bigrams=3, trigrams=2, hash_rows=37, hash_rank=4,
                     pkm_heads=2, half_keys=5, half_dim=3, picks=3, value_width=7)
        keys = ([[4, 5], [2, 3], [3, 4]], [[2, 3, 4], [3, 4, 5]])
        self.model = RecurrentMoE(cfg, lexical_keys=keys, pkm=True)
        self.hashed = RecurrentMoE(cfg, lexical_hash=True, pkm=True)
        self.tokens = torch.tensor([[2, 3, 4, 5, 8, 2, 3, 4]])
        self.resets = torch.tensor([[False, False, False, False, True, False, False, False]])

    def test_full_geometry_on_meta(self):
        cfg = Config()
        with torch.device("meta"):
            model = RecurrentMoE(cfg, lexical_hash=True, pkm=True)
        pkm = sum(p.numel() for p in model.pkm.parameters())
        hashed = sum(p.numel() for p in model.lexical.parameters())
        total = sum(p.numel() for p in model.parameters())
        lexical = cfg.lexical_rank * (cfg.bigrams + cfg.trigrams + 2 * cfg.width) + cfg.width
        self.assertEqual(total - pkm - hashed, 66_134_016)
        self.assertEqual(hashed, 8_651_264)
        self.assertEqual(pkm, 134_740_992)
        self.assertEqual(total - hashed + lexical, 203_529_728)
        self.assertEqual(total, 209_526_272)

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
