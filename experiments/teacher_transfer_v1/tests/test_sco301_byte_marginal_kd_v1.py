"""CPU-only byte-marginal grouping and gradient fixtures, no models or GPU."""
from __future__ import annotations
import json, math, unittest
from experiments.teacher_transfer_v1 import sco301_byte_marginal_kd_v1 as b
class ByteMarginalKD(unittest.TestCase):
    @staticmethod
    def fixture():
        add=[{"id":i+3,"content":f"<S{i}>"} for i in range(124)]
        return {"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2}},"added_tokens":add}
    def test_bytelevel_decoder_bijection_and_space(self):
        d=b.bytelevel_decoder()
        self.assertEqual(len(d),256)
        self.assertEqual(d["Ġ"],32)
        self.assertEqual(d["¯"],175)
        self.assertNotIn(chr(173),d)
        self.assertEqual(set(d.values()),set(range(256)))
    def test_native_specials_relocate_by_identity_not_index(self):
        src=self.fixture()
        tgt=self.fixture()
        tgt["added_tokens"]=[dict(x,id=x["id"]+1000) for x in tgt["added_tokens"]]
        self.assertEqual(len(b.event_labels(src,tgt)),381)
        self.assertNotEqual(src["added_tokens"][0]["id"],tgt["added_tokens"][0]["id"])
    def test_unmapped_source_id_is_never_renormalized_silently(self):
        x=self.fixture();y=b.event_labels(x,x)
        result=b.map_ids(x,130,y)
        self.assertEqual(result["unmapped_output_ids"],3)
        self.assertEqual(result["native_added_token_ids"],124)
        self.assertEqual(result["byte_tokens"],3)
        self.assertEqual(result["event_index_per_token"][0],ord("a"))
        self.assertEqual(result["event_index_per_token"][1],ord("b"))
        self.assertEqual(result["event_index_per_token"][2],ord("a"))
    def test_first_byte_probability_marginal_from_longer_source_piece(self):
        p=b.group_next_token_probabilities([math.log(.2),math.log(.1),math.log(.7)],[0,1,0],3)
        self.assertAlmostEqual(p[0],.9)
        self.assertAlmostEqual(p[1],.1)
        self.assertEqual(p[2],0)
        self.assertGreater(abs(p[0]-.2),.5)
    def test_grouped_kl_and_explicit_orphan_refusal(self):
        q=b.first_byte_kl([.9,.1,0],[.8,.2,0],2)
        self.assertGreater(q["kl_nats"],0)
        with self.assertRaisesRegex(ValueError,"unmapped"):
            b.first_byte_kl([.7,.1,.2],[.8,.2,0],2)
        with self.assertRaisesRegex(ValueError,"unnormalized"):
            b.first_byte_kl([.2,.2,0],[.8,.2,0],2)
    def test_bad_rows_fail_closed(self):
        x=self.fixture()
        x["model"]["vocab"]["ab"]=1
        with self.assertRaises(ValueError):
            b.map_ids(x,130,b.event_labels(self.fixture(),self.fixture()))
    def test_torch_cpu_gradient_conveys_signal_if_available(self):
        try:import torch
        except ImportError:self.skipTest("torch not installed on Mac host")
        q=torch.zeros(1,381,dtype=torch.float32)
        q[0,ord("a")]=.9;q[0,ord("b")]=.1
        z=torch.zeros(1,3,requires_grad=True)
        idx=torch.tensor([ord("a"),ord("b"),ord("a")],dtype=torch.long)
        loss=b.torch_student_first_byte_kl(q,z,idx)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreater(loss.item(),0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(z.grad).all()))
        self.assertGreater(z.grad.abs().sum().item(),1e-6)
        bad=q.clone();bad[0,-1]=.1;bad[0,ord("a")]=.8
        with self.assertRaises(ValueError):
            b.torch_student_first_byte_kl(bad,z,idx)
if __name__=="__main__":unittest.main()
