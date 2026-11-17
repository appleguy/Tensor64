"""Read-only D640 checkpoint checks (RECIPE items 3 and 5): routing, shared KV, QAT, length. CPU, no training."""
import argparse, hashlib, json, math, sys
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.t64cs_hybrid import build_model
from experiments.g2b_sft_design import templates

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--ckpt", required=True, help="D640 checkpoint .pt (any copy; model-only or full)")
ap.add_argument("--step", type=int, default=None, help="expected step; abort if the checkpoint disagrees (default: take it from the checkpoint)")
ap.add_argument("--out", default=None, help="output stem; writes <stem>.json and <stem>.md (default: CHECKPOINT_EVALS_<step> next to this script)")
ap.add_argument("--baseline", default=str(HERE / "checkpoint_evals.json"), help="baseline json for the delta column")
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()
CKPT = args.ckpt
TOK = "/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json"
P2 = Path("/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1")
W, BS = 512, 8
torch.set_num_threads(args.threads)
torch.manual_seed(0)

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
STEP = int(ck["step"])
if args.step is not None and args.step != STEP:
    sys.exit(f"checkpoint step {STEP} != --step {args.step}")
OUT = Path(args.out) if args.out else HERE / f"CHECKPOINT_EVALS_{STEP}"
model = build_model(ck["arch_config"])
model.load_state_dict(ck["model_state_dict"], strict=True)
model.eval()
model.set_qat_scale(ck["qat_scale"]) if hasattr(model, "set_qat_scale") else None
cfg = model.cfg
P, G = cfg.n_physical_layers, cfg.n_groups

# fixed held-out set: P2 DEV, BOS+text+EOS per doc, packed, non-overlapping 513-token chunks
tok = templates.load_tokenizer(Path(TOK))
raw = (P2 / "DEV.utf8.bin").read_bytes()
stream, ndocs = [], 0
for line in (P2 / "DEV.jsonl").read_text().splitlines():
    row = json.loads(line)
    sp = row["original_utf8"]
    b = raw[sp["offset"]: sp["offset"] + sp["length"]]
    assert hashlib.sha256(b).hexdigest() == row["sha256"], row["doc_id"]
    ids, tgt = templates.document(tok, b.decode("utf-8"))
    stream += ids + tgt[-1:]
    ndocs += 1
nwin = len(stream) // (W + 1)
t = torch.tensor(stream[: nwin * (W + 1)]).view(nwin, W + 1)
X, Y = t[:, :-1].contiguous(), t[:, 1:].contiguous()
N = nwin * W
print(f"step={ck['step']} docs={ndocs} windows={nwin} n_tokens={N}", flush=True)

# --- hooks: per step, record live top-1 and same-token top-1 (router on early_norm(x_post_attn + shared_ffn))
rec = {}
def install_hooks():
    hs = []
    for i, blk in enumerate(model.blocks):
        st = {"x": None, "ffn": None}
        hs.append(blk.ffn_norm.register_forward_pre_hook(lambda m, a, st=st: st.__setitem__("x", a[0].detach())))
        hs.append(blk.shared_ffn.register_forward_hook(lambda m, a, o, st=st: st.__setitem__("ffn", o.detach())))
        def pre(m, a, kw=None, i=i, st=st):
            z = model.lookahead.early_norm(st["x"] + st["ffn"]).reshape(-1, cfg.d_model)
            same = F.linear(z.float(), model.routers[i].weight.float()).argmax(-1)
            rec.setdefault(i, []).append((a[1][:, 0].clone(), same))
        hs.append(blk.experts.register_forward_pre_hook(pre))
    return hs

def run(ids, tgt):
    with torch.no_grad():
        logits = model(ids)[0]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1), reduction="none").view(tgt.shape)

def ce_all(label):
    out = []
    for i in range(0, nwin, BS):
        out.append(run(X[i:i + BS], Y[i:i + BS]))
    c = torch.cat(out)
    print(f"{label}: ce={c.mean():.5f}", flush=True)
    return c

res = {"step": ck["step"], "tokens_seen": ck["tokens_seen"], "docs": ndocs, "windows": nwin, "n_tokens": N}
def paired(a, b):  # mean(b-a) with window-level SE
    d = (b - a).mean(1)
    return {"delta": float(d.mean()), "se": float(d.std(unbiased=True) / math.sqrt(len(d)))}

# c + base: trained QAT path vs float
model.enable_qat(True)
hooks = install_hooks()
agree = {}
ce_qat = []
for i in range(0, nwin, BS):
    rec.clear()
    ce_qat.append(run(X[i:i + BS], Y[i:i + BS]))
    for bi, calls in rec.items():
        for r, (live, same) in enumerate(calls):
            a = agree.setdefault((bi, r), [0, 0]); a[0] += int((live == same).sum()); a[1] += live.numel()
for h in hooks: h.remove()
ce_qat = torch.cat(ce_qat)
print(f"qat ce={ce_qat.mean():.5f}", flush=True)
res["a_agreement"] = [{"group": bi // P, "layer": bi % P, "loop": r, "top1_agree": v[0] / v[1], "n": v[1]} for (bi, r), v in sorted(agree.items())]
res["qat_ce"] = float(ce_qat.mean())
# d: per position buckets under the trained path (512-token windows: positions 0-255 vs 256-511)
H = W // 2
res["d_buckets"] = {"0-255": float(ce_qat[:, :H].mean()), "256-511": float(ce_qat[:, H:].mean()),
                    "pos_64": [float(ce_qat[:, k:k + 64].mean()) for k in range(0, W, 64)]}
d = (ce_qat[:, H:].mean(1) - ce_qat[:, :H].mean(1))
res["d_buckets"]["late_minus_early"] = {"delta": float(d.mean()), "se": float(d.std(unbiased=True) / math.sqrt(nwin))}

# c: float
model.enable_qat(False)
ce_flt = ce_all("float")
res["c_qat_vs_float"] = {"qat_ce": float(ce_qat.mean()), "float_ce": float(ce_flt.mean()), **paired(ce_qat, ce_flt)}
res["d_buckets_float"] = {"0-255": float(ce_flt[:, :H].mean()), "256-511": float(ce_flt[:, H:].mean())}
model.enable_qat(True)

# a: same-token route executed instead of live (unshifted source)
la = model.lookahead
orig_set = la.set_source
def same_set(ctx, x):
    z = la.early_norm(x)
    ctx.source = z.reshape(-1, z.shape[-1])
la.set_source = same_set
ce_same = ce_all("same-token route")
la.set_source = orig_set
res["a_same_token_ce"] = {"live_ce": float(ce_qat.mean()), "same_token_ce": float(ce_same.mean()), **paired(ce_qat, ce_same)}

# b: shared KV (trained) vs full per-loop KV, teacher-forced
cfg.kv_share_loops = False
ce_full = ce_all("full per-loop KV")
cfg.kv_share_loops = True
res["b_tf"] = {"shared_ce": float(ce_qat.mean()), "full_kv_ce": float(ce_full.mean()), **paired(ce_qat, ce_full)}

# b: autoregressive decode form. No incremental API exists; decode = per-step recompute on the prefix, last-position
# logits only (causal, so equals cached decode in exact arithmetic). First K windows, positions 0..L-1.
K, L = 8, 64
dec = {}
for name, share in (("shared", True), ("full", False)):
    cfg.kv_share_loops = share
    ces, maxdiff = [], 0.0
    with torch.no_grad():
        ref = model(X[:K, :L])[0]
        for p in range(L):
            lg = model(X[:K, : p + 1])[0][:, -1]
            maxdiff = max(maxdiff, float((lg - ref[:, p]).abs().max()))
            ces.append(F.cross_entropy(lg.float(), Y[:K, p], reduction="none"))
    dec[name] = {"ce": float(torch.stack(ces).mean()), "max_logit_diff_vs_tf": maxdiff}
cfg.kv_share_loops = True
dec["n_tokens"] = K * L
res["b_decode"] = dec
Path(f"{OUT}.json").write_text(json.dumps(res, indent=1))

# --- report with delta vs baseline (delta = this step - baseline; negative = better)
bp = Path(args.baseline)
base = json.loads(bp.read_text()) if bp.exists() else None
def B(*k):
    if base is None:
        return None
    d = base
    for x in k:
        d = d[x]
    return d
def f4(x): return "n/a" if x is None else f"{x:.4f}"
def dl(new, old): return "n/a" if old is None else f"{new - old:+.3f}"
def row(label, new, old): return f"| {label} | {new:.4f} | {f4(old)} | {dl(new, old)} |"
bd, bt = B("b_decode"), B("b_tf")
gap = lambda d: d["full"]["ce"] - d["shared"]["ce"]
dd = res["b_decode"]; lm = res["d_buckets"]["late_minus_early"]; blm = B("d_buckets", "late_minus_early")
L = [f"# D640 checkpoint checks, step {STEP}", "",
     f"Checkpoint `{Path(CKPT).name}` step {STEP} (tokens_seen {res['tokens_seen']}), CPU, eval mode, no training. Baseline = step {B('step')} (`{bp.name}`); delta = this step - baseline (negative = better).",
     f"Held-out: P2 DEV, {ndocs} docs, {nwin} non-overlapping {W}-token windows, n = {N} target tokens. Script `checkpoint_evals.py`; raw `{Path(OUT).name}.json`.", "",
     "## a. MoE routing", "", "| route executed | CE | baseline CE | delta vs baseline |", "|---|---|---|---|",
     row("live prev_token_early", res["qat_ce"], B("qat_ce")),
     row("same-token", res["a_same_token_ce"]["same_token_ce"], B("a_same_token_ce", "same_token_ce")), "",
     f"Same-token minus live: {res['a_same_token_ce']['delta']:+.3f} (SE {res['a_same_token_ce']['se']:.3f}); baseline {f4(B('a_same_token_ce', 'delta'))}.", "",
     "| group | layer | loop | top-1 agree | baseline | delta |", "|---|---|---|---|---|---|"]
bag = {(r["group"], r["layer"], r["loop"]): r["top1_agree"] for r in base["a_agreement"]} if base else {}
for r in res["a_agreement"]:
    o = bag.get((r["group"], r["layer"], r["loop"]))
    L.append(f"| {r['group']} | {r['layer']} | {r['loop']} | {r['top1_agree']:.3f} | {'n/a' if o is None else format(o, '.3f')} | {dl(r['top1_agree'], o)} |")
L += ["", "## b. Shared KV", "", "| form | shared CE | full per-loop KV CE | full - shared (SE) | baseline gap | shift |", "|---|---|---|---|---|---|",
      f"| teacher-forced | {res['b_tf']['shared_ce']:.4f} | {res['b_tf']['full_kv_ce']:.4f} | {res['b_tf']['delta']:+.3f} ({res['b_tf']['se']:.3f}) | {f4(bt and bt['delta'])} | {dl(res['b_tf']['delta'], bt and bt['delta'])} |",
      f"| decode (prefix recompute, pos 0-63, {dd['n_tokens']} tok) | {dd['shared']['ce']:.4f} | {dd['full']['ce']:.4f} | {gap(dd):+.3f} | {f4(bd and gap(bd))} | {dl(gap(dd), bd and gap(bd))} |", "",
      f"Decode max |logit diff| vs teacher-forced: {dd['shared']['max_logit_diff_vs_tf']:.1e} (shared), {dd['full']['max_logit_diff_vs_tf']:.1e} (full).", "",
      "## c. QAT", "", "| forward | CE | baseline CE | delta vs baseline |", "|---|---|---|---|",
      row("fake-QAT (trained)", res["qat_ce"], B("qat_ce")), row("float", res["c_qat_vs_float"]["float_ce"], B("c_qat_vs_float", "float_ce")), "",
      f"Float minus QAT: {res['c_qat_vs_float']['delta']:+.3f} (SE {res['c_qat_vs_float']['se']:.3f}); baseline {f4(B('c_qat_vs_float', 'delta'))}.", "",
      f"## d. Length ({W}-token windows, positions 0-{H-1} vs {H}-{W-1}, trained path)", "",
      "| positions | CE (QAT) | baseline | delta | CE (float) |", "|---|---|---|---|---|"]
for k in ("0-255", "256-511"):
    L.append(row(k, res["d_buckets"][k], B("d_buckets", k))[:-1] + f"| {res['d_buckets_float'][k]:.4f} |")
L.append(f"| late - early | {lm['delta']:+.3f} (SE {lm['se']:.3f}) | {f4(blm and blm['delta'])} | {dl(lm['delta'], blm and blm['delta'])} | |")
L += ["", "Per 64-position bucket (QAT): " + ", ".join(f"{x:.3f}" for x in res["d_buckets"]["pos_64"]) +
      ("; baseline: " + ", ".join(f"{x:.3f}" for x in B("d_buckets", "pos_64")) if base else "")]
Path(f"{OUT}.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
