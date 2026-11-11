"""Compare each QAT intermediate on CPU/GPU (run only via GPU0 queue).

This reproduces the original scalar-division discrepancy; it deliberately
uses the original native f32 scalar division rather than the new candidate.
"""
import torch,json

torch.manual_seed(1996); x=torch.randn(32,64);w=torch.randn(64,64)*0.1

def steps(x,w):
 tiles=w.reshape(8,8,1,64).permute(0,2,1,3); peak=tiles.abs().amax((-1,-2),keepdim=True); src=(peak/7.0).clamp_min(1e-8)
 codes=torch.round(tiles/src).clamp(-8,7).permute(0,2,1,3).reshape(64,64); ws=torch.round(src.squeeze(-1).squeeze(-1)*32768).clamp(1,32767).to(torch.int64)
 p=x.abs().amax(-1).clamp_min(1e-8);scale=p/8191.0; inv=1.0/scale; pre=x*inv[:,None];act=torch.round(pre).clamp(-8191,8191)
 dot=(act.double()@codes.double().T).to(torch.int64); total=torch.div(dot*ws[:,0].repeat_interleave(8),512,rounding_mode='floor'); factor=scale[:,None]/64.0; output=total.float()*factor
 return locals()
cpu=steps(x,w); gpu=steps(x.cuda(),w.cuda()); result={}
for key in ('peak','src','codes','ws','p','scale','inv','pre','act','dot','total','factor','output'):
 a=cpu[key];b=gpu[key].cpu(); d=a!=b
 result[key]={'unequal':int(d.sum()),'max_abs':float((a.double()-b.double()).abs().max()),'sample': [(float(u),float(v)) for u,v in zip(a[d].flatten()[:3],b[d].flatten()[:3])]}
print(json.dumps(result),flush=True)
