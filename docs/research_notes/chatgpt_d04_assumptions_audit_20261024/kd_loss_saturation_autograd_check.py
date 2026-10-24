import sys, importlib.util, torch
def load(name, p):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
old = load("old", sys.argv[1] + "/kd_loss_old.py"); new = load("new", sys.argv[1] + "/kd_loss_new.py")
def run(mod, logits, topi, q, tail):
    lg = logits.clone().requires_grad_(True)
    y = torch.zeros(lg.shape[:-1], dtype=torch.long)
    valid = torch.ones(lg.shape[:-1], dtype=torch.bool)
    loss = mod.kd_term(lg, y, topi, q, tail, valid); loss.backward(); return loss.item(), lg.grad
# case 1: saturated student
lg = torch.tensor([[[16.0, 0.0]]]); topi = torch.tensor([[[0]]]); q = torch.tensor([[[0.8]]]); tail = torch.tensor([[[0.2]]])
for n, m in (("old", old), ("new", new)):
    l, g = run(m, lg, topi, q, tail); print("saturated", n, "loss", l, "grad", g.flatten().tolist())
# case 2: random unsaturated, many positions, V=64 K=8 -> must agree
torch.manual_seed(0)
lg = torch.randn(4, 16, 64) * 2
topi = torch.stack([torch.randperm(64)[:8] for _ in range(64)]).view(4, 16, 8)
q = torch.softmax(torch.randn(4, 16, 8), -1) * 0.9; tail = 1 - q.sum(-1)
(lo, go), (ln, gn) = run(old, lg, topi, q, tail), run(new, lg, topi, q, tail)
print("random loss old/new", lo, ln, "max|grad diff|", (go - gn).abs().max().item())
# case 3: tail == 0 and q sums to 1 (no residual mass in teacher)
q3 = torch.softmax(torch.randn(4, 16, 8), -1); t3 = torch.zeros(4, 16)
(lo, go), (ln, gn) = run(old, lg, topi, q3, t3), run(new, lg, topi, q3, t3)
print("tail=0 loss old/new", lo, ln, "max|grad diff|", (go - gn).abs().max().item(), "nan new", bool(torch.isnan(gn).any()))
