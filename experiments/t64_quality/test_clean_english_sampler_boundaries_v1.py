"""CPU-only clean assistant dataset sampler boundary and masking invariants."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.t64_quality.document_masked_sampler_v2 import (
    DocumentMaskedSamplerV2,masked_next_token_nll,
)


def make_fixture(root: Path, *, bad_mask: bool = False, bad_spans: bool = False) -> None:
    # Two distinct complete documents with special EOS=0; non-assistant user
    # tokens are explicitly not supervised in the label stream.
    items = [
        ([10,11,12,13,14,15,16,17,18,0],[0,0,0,0,1,1,1,1,1,1]),
        ([21,22,23,24,25,26,27,28,29,30,31,0],[0,0,1,1,1,1,1,1,1,1,1,1]),
    ]
    tokens = np.array([x for ids,_ in items for x in ids],dtype=np.uint16)
    masks = np.array([v for _,flags in items for v in flags],dtype=np.uint8)
    if bad_mask:
        masks[5] = 0
    (root/"train_dialogue.bin").write_bytes(tokens.tobytes())
    (root/"train_dialogue.assistant_mask.bin").write_bytes(masks.tobytes())
    spans=[]
    cursor=0
    for index,(ids,flags) in enumerate(items):
        end=cursor+len(ids)
        spans.append(dict(start=cursor,end=end,sha256=f"sha{index}",
                          assistant_target_tokens=sum(flags)))
        cursor=end
    if bad_spans:
        spans[1]["start"]+=1
    (root/"train_dialogue.doc_spans.jsonl").write_text(
        "".join(json.dumps(z)+"\n" for z in spans)
    )


class EnglishMaskedSamplerInvariants(unittest.TestCase):
    def test_sampled_windows_never_cross_source_docs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            make_fixture(root)
            sampler=DocumentMaskedSamplerV2(root,"train",8,{"dialogue":1.0},seed=1996,
                                             eos_token_id=0,vocab_size=8192)
            supervised=0
            for _ in range(30):
                x,y,left,n=sampler.batch(32,torch.device("cpu"))
                self.assertEqual(tuple(x.shape),(32,8))
                self.assertEqual(tuple(y.shape),(32,8))
                self.assertEqual(tuple(left.shape),(32,2))
                self.assertGreater(n,0)
                self.assertEqual(n,int((y!=-100).sum()))
                supervised+=n
                for i in range(32):
                    observed=[int(t) for t in x[i].tolist()]
                    valid=[t for t in observed if t not in (0,)]
                    self.assertTrue(valid)
                    fam0=all(10<=t<=18 for t in valid)
                    fam1=all(21<=t<=31 for t in valid)
                    self.assertTrue(fam0 or fam1,(observed,y[i].tolist()))
                    # Predictions cannot target user-only prefix tokens, nor
                    # any token after document EOS. Padding labels stay -100.
                    label=[int(t) for t in y[i].tolist() if t!=-100]
                    self.assertGreater(len(label),0)
                    if fam0:self.assertTrue(all(t==0 or 14<=t<=18 for t in label))
                    if fam1:self.assertTrue(all(t==0 or 23<=t<=31 for t in label))
                    self.assertTrue(all(t<8192 or t==-100 for t in y[i].tolist()))
            self.assertGreater(supervised,2000)

    def test_same_seed_produces_reproducible_masks(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);make_fixture(root)
            a=DocumentMaskedSamplerV2(root,"train",8,{"dialogue":1.0},seed=42)
            b=DocumentMaskedSamplerV2(root,"train",8,{"dialogue":1.0},seed=42)
            for _ in range(4):
                for aa,bb in zip(a.batch(10,torch.device("cpu")),b.batch(10,torch.device("cpu"))):
                    if torch.is_tensor(aa):self.assertTrue(torch.equal(aa,bb))
                    else:self.assertEqual(aa,bb)

    def test_corrupt_mask_or_doc_index_fail_before_sampling(self):
        for mode in ("mask","spans"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
                root=Path(d)
                make_fixture(root,bad_mask=mode=="mask",bad_spans=mode=="spans")
                with self.assertRaisesRegex(ValueError,"mask count|document boundaries"):
                    DocumentMaskedSamplerV2(root,"train",8,{"dialogue":1.0})

    def test_masked_loss_ignores_user_padding_and_backpropagates(self):
        torch.manual_seed(7)
        logits=torch.randn(2,8,256,requires_grad=True)
        y=torch.full((2,8),-100,dtype=torch.long)
        y[0,2]=44;y[0,3]=10;y[1,5]=88
        loss=masked_next_token_nll(logits,y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(int(torch.count_nonzero(logits.grad[0,:2])),0)
        self.assertEqual(int(torch.count_nonzero(logits.grad[0,2])),256)
        self.assertEqual(int(torch.count_nonzero(logits.grad[1,4])),0)
        with self.assertRaisesRegex(ValueError,"no assistant"):
            masked_next_token_nll(logits,torch.full_like(y,-100))


if __name__=="__main__":
    unittest.main()
