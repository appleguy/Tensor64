"""Small model/ledger integration test, not the trainer's G2-B canary."""
import copy
import hashlib
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.templates import IGNORE, chat, load_tokenizer
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

TOKENIZER = Path("/Volumes/NVM/Tensor64-Private/working/g2b_tokenizer_t50/legacy-prefix-10k-v1/tokenizer.json")
TOKENIZER_SHA = "8db1fa4ad2fbf213c84909d55fe36e0815b121234a1e21380de56bd5959fee13"


class MaskedModelTest(unittest.TestCase):
    def test_masked_loss_gradient_and_resume(self):
        if not TOKENIZER.exists():
            self.skipTest("provisional private tokenizer unavailable")
        self.assertEqual(hashlib.sha256(TOKENIZER.read_bytes()).hexdigest(), TOKENIZER_SHA)
        tokenizer = load_tokenizer(TOKENIZER)
        examples = [chat(tokenizer, [("user", f"Question {i}?"), ("assistant", f"Answer {i}.")])
                    for i in range(3)]
        self.assertTrue(all(IGNORE in y and 1 in y for _, y in examples))
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            torch.manual_seed(7)
            cfg = T64CSConfig(vocab_size=16384, max_seq_len=64, d_model=16, n_heads=2, n_kv_heads=1,
                              head_dim=8, n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                              num_experts=2, expert_ffn_hidden=8, top_k=1, use_moe=False, use_engram=False)
            model = T64CSHybrid(cfg)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            ledger = ReplayLedger(TOKENIZER_SHA)
            ledger.bind_phase("stable", TOKENIZER_SHA)

            def update(i, net, optimizer, counts):
                x, y = examples[i]
                counts.consume_chat(phase="stable", record_id=f"r{i}", source_id="synthetic",
                                    role="TRAIN", inputs=x, labels=y)
                optimizer.zero_grad(set_to_none=True)
                logits, aux = net(torch.tensor([x]))
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), torch.tensor(y)) + 0.01 * aux
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                self.assertTrue(torch.isfinite(norm).item())
                optimizer.step()
                return loss.detach().item()

            update(0, model, opt, ledger)
            snapshot = copy.deepcopy({"model": model.state_dict(), "optimizer": opt.state_dict(),
                                      "ledger": ledger.state(), "rng": torch.get_rng_state()})
            original_losses = [update(i, model, opt, ledger) for i in (1, 2)]
            original = copy.deepcopy(model.state_dict())
            restored = T64CSHybrid(cfg)
            restored.load_state_dict(snapshot["model"])
            restored_opt = torch.optim.AdamW(restored.parameters(), lr=0.001)
            restored_opt.load_state_dict(snapshot["optimizer"])
            restored_ledger = ReplayLedger.from_state(snapshot["ledger"], TOKENIZER_SHA)
            torch.set_rng_state(snapshot["rng"])
            resumed_losses = [update(i, restored, restored_opt, restored_ledger) for i in (1, 2)]
            self.assertEqual(original_losses, resumed_losses)
            self.assertTrue(all(torch.equal(original[k], restored.state_dict()[k]) for k in original))
            self.assertEqual(ledger.state(), restored_ledger.state())
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
