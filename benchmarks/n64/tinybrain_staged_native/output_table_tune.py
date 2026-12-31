"""Tunes the output layer's first pass so that the winning word ranks high (GPU). The table's
size, format and speed stay as they are.

    output_table_tune.py < STREAM > TUNED.npy        env: ALLFIT=1 AUG=.4 STEPS=16000

preview_head.fit_twice() gives the start: codes and row scales by least squares. This moves
only the input rotation (4-bit), the offsets and the row bias, on a loss of the ranks of
the four best words. True scores come from the full table, so any state is a labeled
sample; AUG mixes pairs of states for more of them. Result: output_table_v6.npz.

Words lost at 1,536 rows, then 96 (integer model of the guest, PC, Dec 31, 2026):
    WikiText-2 test, not fitted        0 of 28,800    (least squares, chat only: 37)
    stories, not fitted                0 of 28,800    (7)
    fresh web and questions, once      1 of 25,440    its lead 0.31
    web, half, fitted                  1 of 28,800    in the last step, lead 0.06
    chat, half, fitted                 0 of 21,206
With the fitted web and chat halves held out, the method lost 3 of 107,606.
Card file: preview_head.pack_preview() of the start with these arrays (TB28P5.BIN).
"""
import sys,os,time,torch,numpy as np
def put(o,a):
    import io; a=np.array(a,order='C'); b=io.BytesIO(); np.lib.format.write_array_header_1_0(b,np.lib.format.header_data_from_array_1_0(a)); o.write(b.getvalue()); o.write(a.tobytes())
def print_(*a,**k): print(*a,file=sys.stderr,flush=True)
dev='cuda'; torch.manual_seed(0); I=sys.stdin.buffer
class R:                                        # np.load wants no seek on a pipe
    def read(self,n=-1): return I.read(n)
def load():
    v=np.lib.format.read_magic(I); shape,fo,dt=np.lib.format.read_array_header_1_0(I) if v==(1,0) else np.lib.format.read_array_header_2_0(I)
    n=int(np.prod(shape)); return np.frombuffer(I.read(n*dt.itemsize),dt).reshape(shape,order='F' if fo else 'C')
W,F,M,WB,ST,CB=[load() for _ in range(6)]; p={k:load() for k in ('code','scale','m','bias','turn','turn_scale','middle','gain','beta')}
if os.environ.get('ALLFIT'): F=np.concatenate([F,WB,CB])   # wiki test and stories stay out
print_('ALL loaded',F.shape,M.shape,WB.shape,ST.shape,CB.shape); KEEP=(512,1024,1536,2048,3072)
t=lambda a:torch.tensor(np.asarray(a,dtype=np.float32),device=dev)
sets=[(n,t(S)) for n,S in (('wiki test',M),('web, other half',WB),('stories',ST),('chat, other half',CB))]
Wt=t(W); code=t(p['code']-1.53125); sc=t(p['scale']*p['m'][:,None]*(float(p['gain'])*2.0**-30)); s=t(p['turn_scale']); r=t(p['turn'].reshape(256,3,256)); beta=float(p['beta'])*.9986
rows=torch.nn.Parameter(torch.ones(32000,16,device=dev))
def V_(): 
    z=sc*rows if os.environ.get('ROWS') else sc
    m=z.detach().abs().amax(1,keepdim=True)/127; z=z+(torch.round(z/m)*m-z).detach() if os.environ.get('ROWS') else z
    return code*z.repeat_interleave(16,1)
Q=torch.nn.Parameter(r.clone()); mid=torch.nn.Parameter(t(p['middle'])); bi=torch.nn.Parameter(t(p['bias'])); r_0,m_0,b_0=r.clone(),mid.detach().clone(),bi.detach().clone()
ste=lambda x,lo,hi:x+(x.clamp(lo,hi).round()-x).detach()
def K_(x):
    P=(ste(Q,-8,7)*s[...,None]).reshape(256,768); y=x@P.T-mid; u=y.abs().amax(1,keepdim=True)/80; y=y+(torch.round(y/u)*u-y).detach()
    return y@V_().T+ste(bi,-127,127)*beta
def count(note):
    with torch.no_grad():
        for name,S in sets:
            R=[]
            for a in range(0,len(S),2000):
                w=(S[a:a+2000]@Wt.T).argmax(1,keepdim=True); k=K_(S[a:a+2000]); R.append((k>k.gather(1,w)).sum(1))
            R=torch.cat(R).float(); print_('ALL',note,'|',name,len(S),{q:int((R>=q).sum()) for q in KEEP},'99.9%',int(torch.quantile(R,.999)),'largest',int(R.max()))
count('least squares')
with torch.no_grad():
    x=t(F[:2000]); k=K_(x); T=x@Wt.T; f=((k-k.mean())*(T-T.mean())).mean()/((T-T.mean())**2).mean(); print_('ALL score units per point',float(f),'error',float(((k/f-T)-(k/f-T).mean()).std()),flush=True)
err=float(((K_(x)/f-T)-(K_(x)/f-T).mean()).std())
if err>1.5: print_('ALL start is wrong',err); sys.exit(3)
AUG=float(os.environ.get('AUG',0)); POW=float(os.environ.get('POW',2)); STEPS=int(os.environ.get('STEPS',20000)); B=1024
opt=torch.optim.Adam([dict(params=[Q],lr=2e-2),dict(params=[mid],lr=float(mid.abs().mean())*2e-3),dict(params=[bi],lr=5e-2),dict(params=[rows],lr=1e-3)]); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS); Ft=t(F); t0=time.time(); Fm=Ft.mean(0); tau=.4*f
for step in range(STEPS):
    x=Ft[torch.randint(len(Ft),(B,),device=dev)]
    if AUG:                                     # mixed states; their true scores are exact all the same
        d=Ft[torch.randint(len(Ft),(B,),device=dev)]-Fm; h=torch.rand(B,1,device=dev)*AUG; h[:B//2]=0; x=Fm+(x-Fm)*(1-h*h).sqrt()+d*h
    with torch.no_grad(): T=x@Wt.T; tv,ti=T.topk(4,1); wgt=torch.softmax((tv-tv[:,:1])/1.0,1)
    k=K_(x); loss=0
    for j in range(4):
        rk=torch.sigmoid((k-k.gather(1,ti[:,j:j+1]))/tau).sum(1); loss=loss+(wgt[:,j]*((rk/200)**POW+rk/200)).mean()
    mse=((k/f-T)-(k/f-T).mean(1,keepdim=True)).pow(2).mean()
    (loss+.02*mse).backward(); opt.step(); opt.zero_grad(set_to_none=True); sch.step()
    if step%2000==1999 or step==0: print_('step',step+1,'rank loss',round(float(loss),3),'error',round(float(mse)**.5,3),round(time.time()-t0),'s',flush=True)
    if step+1 in (STEPS//4,STEPS//2,STEPS):
        count(f'tuned, {step+1} steps')
with torch.no_grad():
    for a in (Q.clamp(-8,7).round(),mid,bi.clamp(-127,127).round(),rows): put(sys.stdout.buffer,a.cpu().numpy())
sys.stdout.buffer.flush()
# Author · t64-kernels · Claude Opus 5.6 · 0adf7647-0c74-42ef-8b6b-1d5158d90c6c
