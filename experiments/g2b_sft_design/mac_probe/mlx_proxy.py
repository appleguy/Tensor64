# MLX proxy: 10 effective dense steps (5 groups x2 loops), d512 GQA attn(8h/2kv) + FFN448 + 10-expert top1 run as dense 384 FFN, head rank128, V16384
import time, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
D,V,L,B,T=512,16384,10,64,256
class Blk(nn.Module):
    def __init__(s):
        super().__init__(); s.n1=nn.RMSNorm(D); s.n2=nn.RMSNorm(D)
        s.q=nn.Linear(D,512,bias=False); s.k=nn.Linear(D,128,bias=False); s.v=nn.Linear(D,128,bias=False); s.o=nn.Linear(512,D,bias=False)
        s.f1=nn.Linear(D,448*2,bias=False); s.f2=nn.Linear(448,D,bias=False); s.e1=nn.Linear(D,384*2,bias=False); s.e2=nn.Linear(384,D,bias=False); s.rope=nn.RoPE(64)
    def __call__(s,x):
        b,t,_=x.shape; h=s.n1(x)
        q=s.rope(s.q(h).reshape(b,t,8,64).transpose(0,2,1,3)); k=s.rope(s.k(h).reshape(b,t,2,64).transpose(0,2,1,3)); v=s.v(h).reshape(b,t,2,64).transpose(0,2,1,3)
        a=mx.fast.scaled_dot_product_attention(q,k,v,scale=0.125,mask="causal").transpose(0,2,1,3).reshape(b,t,512); x=x+s.o(a); h=s.n2(x)
        g,u=mx.split(s.f1(h),2,axis=-1); y=s.f2(nn.silu(g)*u); g,u=mx.split(s.e1(h),2,axis=-1); return x+y+s.e2(nn.silu(g)*u)
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.emb=nn.Embedding(V,D); s.blocks=[Blk() for _ in range(L)]; s.ha=nn.Linear(D,128,bias=False); s.hb=nn.Linear(128,V,bias=False)
    def __call__(s,x):
        h=s.emb(x)
        for b in s.blocks: h=b(h)
        return s.hb(s.ha(h))
m=M(); opt=optim.AdamW(2e-4)
def loss(m,x,y): return nn.losses.cross_entropy(m(x).astype(mx.float32),y).mean()
lg=nn.value_and_grad(m,loss)
x=mx.random.randint(0,V,(B,T)); y=mx.roll(x,-1,1)
def step():
    l,g=lg(m,x,y); opt.update(m,g); mx.eval(m.parameters(),opt.state,l)
for _ in range(3): step()
t=time.time(); n=0
while time.time()-t<40: step(); n+=1
print("mlx proxy tok/s", n*B*T/(time.time()-t))
