"""CPU full-forward check for the D640 SFT control-token/padding contract."""
from dataclasses import replace
import unittest

import torch
import torch.nn.functional as F

from experiments.g2b_sft_design.sft_open import validate_sft_pad_abi
from experiments.g2b_sft_design.templates import EOS, IGNORE, PAD
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def tiny_cfg(**overrides):
    cfg = T64CSConfig(
        vocab_size=64, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=16,
        n_physical_layers=1, loops=2, shared_ffn_hidden=64, num_experts=4,
        expert_ffn_hidden=64, top_k=1, capacity_factor=1.0, route_mode="per_layer",
        kv_share_loops=True, moe_route_source="prev_token_early", moe_top1_raw_gate=True,
        mask_padding_in_routing=True, routing_pad_id=PAD, head_rank=16, use_engram=False,
        engram_v2=dict(d_head=16, heads=2, orders=[2, 3], rows=[32, 32], seed=0, table_bits=4),
    )
    return replace(cfg, **overrides)


class RightPadContractTests(unittest.TestCase):
    def test_checkpoint_mask_must_explicitly_select_sft_abi(self):
        self.assertEqual((EOS, PAD), (1, 3))
        legacy = tiny_cfg(routing_pad_id=1)
        with self.assertRaisesRegex(ValueError, "PAD ID 3"):
            validate_sft_pad_abi(legacy)
        validate_sft_pad_abi(replace(legacy, mask_padding_in_routing=False))
        validate_sft_pad_abi(tiny_cfg())
        with self.assertRaisesRegex(ValueError, "in-vocabulary"):
            T64CSHybrid(tiny_cfg(routing_pad_id=64))

    @torch.no_grad()
    def test_right_pad_preserves_eval_logits_aux_and_target_ce_but_not_capacity(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            model = T64CSHybrid(tiny_cfg())
        pool = model.blocks[0].experts
        pool.dispatch_mode = "static"
        model.routers[0].weight.zero_()  # deterministic single-expert pressure
        observed = []

        def observe(_module, args, kwargs):
            observed.append((args[3], kwargs["valid"].reshape(2, -1).clone()))

        short = torch.tensor([[9, 10, EOS, 11], [12, EOS, 13, 14]])
        padded = F.pad(short, (0, 4), value=PAD)
        labels = torch.tensor([[IGNORE, 15, IGNORE, EOS], [IGNORE, IGNORE, 16, EOS]])
        padded_labels = F.pad(labels, (0, 4), value=IGNORE)

        def ce(logits, y):
            return F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                                   ignore_index=IGNORE, reduction="sum")

        with pool.register_forward_pre_hook(observe, with_kwargs=True):
            model.eval()
            a, aux_a = model(short)
            b, aux_b = model(padded)
            torch.testing.assert_close(b[:, :short.shape[1]], a)
            torch.testing.assert_close(aux_a, aux_b)
            torch.testing.assert_close(ce(a, labels), ce(b, padded_labels))
            for _, mask in observed[:2]:
                self.assertTrue(mask.all())  # EOS inside x is still a routed input
            for _, mask in observed[2:4]:
                self.assertTrue(mask[:, :4].all() and not mask[:, 4:].any())

            model.train()
            model(short)
            self.assertEqual(model.last_stats["expert_drop_frac"].item(), 0.75)
            model(padded)
            self.assertEqual(model.last_stats["expert_drop_frac"].item(), 0.50)
            self.assertEqual([cap for cap, _ in observed[4:]], [2, 2, 4, 4])
