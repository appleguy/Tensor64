import unittest
import torch
from codesign.numerics_v1 import qat_fake_quant as qat, qat_reference as ref


class FakeQuantTest(unittest.TestCase):
    def test_router_forward_and_surrogate_gradient(self):
        x = torch.tensor([[1., -1., 0.], [0., 0., -1.]], requires_grad=True)
        ids, gate = qat.router_gate(x)
        expected = [ref.router_gate(torch.round(row.detach()*256).to(torch.int64)) for row in x]
        self.assertEqual(ids.tolist(), [v[0] for v in expected])
        self.assertEqual(gate.tolist(), [v[1]/65536 for v in expected])
        gate.sum().backward(); grad=x.grad.clone(); x.grad=None
        x.softmax(-1).gather(1, ids[:,None]).sum().backward()
        torch.testing.assert_close(grad,x.grad)

    def test_attention_mask_and_gradient(self):
        x=torch.tensor([[0., 2., -5.], [1., 0., -1.]],requires_grad=True)
        mask=torch.tensor([[True,True,False],[True,True,True]])
        y=qat.attention_softmax(x,mask)
        for i in range(2):
            expected=ref.attention_softmax(torch.round(x.detach()[i,mask[i]]*256).to(torch.int64)).float()/65536
            self.assertTrue(torch.equal(y[i,mask[i]],expected))
        self.assertEqual(y[0,2],0)
        weights=torch.tensor([[1.,2.,7.],[2.,3.,4.]])
        (y*weights).sum().backward(); grad=x.grad.clone(); x.grad=None
        (x.masked_fill(~mask,float('-inf')).softmax(-1)*weights).sum().backward()
        torch.testing.assert_close(grad,x.grad)

    def test_rms_forward_and_gradient(self):
        x=torch.linspace(-1,1,512).reshape(1,512).requires_grad_()
        scale=torch.tensor([1/1024]); eps=torch.tensor([512],dtype=torch.int64)
        weight=torch.linspace(0.5,1.5,512,requires_grad=True)
        y=qat.rms512(x,scale,eps,weight)
        q=torch.round(x.detach()[0]/scale[0]).to(torch.int64)
        expected=ref.rms512(q,512).float()/65536*weight.detach()
        torch.testing.assert_close(y[0].detach(),expected,rtol=0,atol=0)
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all()); self.assertTrue(torch.isfinite(weight.grad).all())
        grad=x.grad.clone()
        torch.testing.assert_close(weight.grad,ref.rms512(q,512).float()/65536)
        x.grad=None
        variance=x.square().mean(-1,keepdim=True)+(eps.float()*scale.square()/512)[:,None]
        (x*variance.rsqrt()*weight.detach()).sum().backward()
        torch.testing.assert_close(grad,x.grad)

    def test_zero_rms_has_zero_gradient(self):
        x=torch.zeros(1,512,requires_grad=True)
        y=qat.rms512(x,torch.tensor([1.]),torch.tensor([0]),torch.ones(512))
        self.assertEqual(y.count_nonzero().item(),0)
        y.sum().backward()
        self.assertEqual(x.grad.count_nonzero().item(),0)

    def test_reject_clipping_and_invalid_masks(self):
        with self.assertRaises(ValueError): qat.router_gate(torch.tensor([[128.]]))
        with self.assertRaises(ValueError): qat.attention_softmax(torch.zeros(1,2),torch.zeros(1,2,dtype=torch.bool))
        with self.assertRaises(ValueError): qat.rms512(torch.ones(1,512),torch.tensor([0.3]),torch.tensor([0]),torch.ones(512))
        with self.assertRaises(ValueError): qat.rms512(torch.ones(1,512),torch.tensor([1/4096]),torch.tensor([0]),torch.ones(512))

if __name__ == '__main__': unittest.main()
