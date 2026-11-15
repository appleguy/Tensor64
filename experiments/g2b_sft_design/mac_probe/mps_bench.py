import json, sys, time, torch
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
cfg = json.load(open(sys.argv[1])); bs=int(sys.argv[2]); secs=float(sys.argv[3]); seq=int(sys.argv[4]) if len(sys.argv)>4 else 256
engram = len(sys.argv)>5 and sys.argv[5]=="engram"
cfg = {k:v for k,v in cfg.items() if k in T64CSConfig.__dataclass_fields__}
cfg["use_engram"]=engram
if cfg.get("engram_v2") is not None: cfg["engram_v2"]=None
m = T64CSHybrid(T64CSConfig(**cfg)).to("mps"); m.enable_qat(True); m.train()
print("params M", sum(p.numel() for p in m.parameters())/1e6, flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.1)
x = torch.randint(0, cfg["vocab_size"], (bs, seq), device="mps"); y = torch.roll(x,-1,1)
def step():
    out = m(x); lg = out[0] if isinstance(out,(tuple,list)) else out
    lg = lg.get("logits") if isinstance(lg,dict) else lg
    loss = torch.nn.functional.cross_entropy(lg.float().view(-1,lg.shape[-1]), y.view(-1))
    opt.zero_grad(); loss.backward(); opt.step()
for _ in range(3): step()
torch.mps.synchronize(); t0=time.time(); n=0; last=t0
while time.time()-t0 < secs:
    step(); n+=1
    if n%20==0:
        torch.mps.synchronize(); now=time.time()
        print(f"t={now-t0:.0f}s tok/s={20*bs*seq/(now-last):.0f} mem_GB={torch.mps.current_allocated_memory()/1e9:.2f}", flush=True); last=now
torch.mps.synchronize(); print("avg tok/s", n*bs*seq/(time.time()-t0))
