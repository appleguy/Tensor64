"""An invented prefill with two documents, tested against a streaming buffer."""
import unittest
import torch
import torch.nn.functional as F

from haidass_canon import attach, bypass_ngram


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("canon", torch.tensor([[.075, .27, .55], [-.42, .63, .045]]))

    def forward(self, raw, m1, m2):
        w = self.canon
        one = F.pad(raw, (0, 0, 1, 0))[:, :-1] * m1
        two = F.pad(raw, (0, 0, 2, 0))[:, :-2] * m2
        return raw + raw*w[:,0] + one*w[:,1] + two*w[:,2]


class History(unittest.TestCase):
    def test_only_lexical_insert_disabled(self):
        from types import SimpleNamespace
        body = torch.nn.Module()
        body.config = SimpleNamespace(ngram_insert_after=2)
        body.ngram = torch.nn.Module()
        body.ngram.table = torch.nn.Parameter(torch.empty(234376, 64, device="meta"))
        body.ngram.proj = torch.nn.Parameter(torch.empty(512, 64, device="meta"))
        body.attention = Attention()
        canon = body.attention.canon
        bypass_ngram(body)
        self.assertIsNone(body.ngram)
        self.assertIs(body.attention.canon, canon)
        self.assertEqual(list(body.state_dict()), ["attention.canon"])
        with self.assertRaises(ValueError):
            bypass_ngram(body)

    def test_both_prior_rows_only(self):
        x = torch.tensor([[[.3334,2.567], [.4021,-.7859], [.00352,4.4567],
                           [.12345,7.655], [1.02025,.68022], [-.887,8.455]]])
        first = torch.tensor([0,1,1,0,1,1]).reshape(1,-1,1)
        second = torch.tensor([0,0,1,0,0,1]).reshape(1,-1,1)
        attn = Attention()
        default = attn(x, first, second)
        stream = []
        for i, raw in enumerate(x[0]):
            if i in (0,3):
                recent = older = torch.zeros_like(raw).half()
            a, b, c = attn.canon.unbind(1)
            stream.append(raw + raw*a + recent.float()*b + older.float()*c)
            older, recent = recent, raw.half()
        state = attach(attn)
        y = attn(x, first, second)
        self.assertTrue(torch.equal(y[0], torch.stack(stream)))
        self.assertTrue(torch.equal(y[:,[0,3]], default[:,[0,3]]))
        self.assertFalse(torch.equal(default, y))
        self.assertEqual(state.calls, [1,1])
        self.assertTrue(torch.equal(default, Attention()(x, first, second)))
        with self.assertRaises(ValueError):
            attach(attn)

    def test_other_padding_rejected(self):
        proxy = attach(Attention())
        with self.assertRaises(ValueError):
            proxy.pad(torch.ones(1,3,2), (1,0))


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
