"""Coverage vs per-item own answer NLL. python3 -I analyze.py -> results.json"""
import json, sys
import numpy as np
O = "/Volumes/NVM/Tensor64-Private/results/b-913l3-know-cover/"
R = "/Volumes/NVM/Tensor64-Private/results/b-913l3-cond-gap/"
rng = np.random.default_rng(0)

def rank(x):
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):  # average ties
        m = x == v; r[m] = r[m].mean()
    return r
def sp(x, y):
    if len(x) < 5 or np.std(x) == 0: return float("nan")
    return float(np.corrcoef(rank(x), rank(y))[0, 1])
def boot(x, y, n=2000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x)); v.append(sp(x[i], y[i]))
    v = [a for a in v if a == a]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def nll(model, s):
    d = {}
    for l in open(f"{R}{model}/{s}_rows.jsonl"):
        r = json.loads(l); d[r["id"]] = r["own"]["ans_nats"] / r["own"]["n"]
    return d
def buckets(cov, y):
    out = {}
    for name, m in (("0", cov == 0), ("1-9", (cov >= 1) & (cov <= 9)), ("10+", cov >= 10)):
        out[name] = {"n": int(m.sum()), "nll": float(y[m].mean()) if m.any() else None}
    return out

res = {}
for corp, nf in [(c, n) for c in ("pretrain", "chat1m") for n in ("0.5", "1.0")]:
    j = json.load(open(f"{O}cover_{corp}_n{nf}.json")); items = j["items"]
    for i in items: i["Excess"] = i["CovUni"] - i["CovNull"]
    cname = f"{corp}/need{nf}"
    res[cname] = {"ndocs": j["ndocs"]}
    for setname, rows in (("heldout200", "heldout"), ("train200", "train")):
        its = [i for i in items if i["Set"] == setname and i["NKeyEff"] > 0]
        for model in ("base81", "chat1m"):
            nl = nll(model, rows)
            for metric in ("CovUni", "CovNg", "Excess"):
                sel = its if metric != "CovNg" else [i for i in its if i["NKeyN"] > 0]
                cov = np.array([i[metric] for i in sel], float)
                y = np.array([nl[i["ID"]] for i in sel])
                key = f"{setname}/{model}/{metric}"
                res[cname][key] = {"n": len(sel), "frac_cov>0": float((cov > 0).mean()), "median_cov": float(np.median(cov)),
                    "spearman": sp(cov, y), "ci95": boot(cov, y), "buckets": buckets(cov, y)}
                if setname == "heldout200":
                    for src in sorted({i["Src"] for i in sel}):
                        m = np.array([i["Src"] == src for i in sel])
                        res[cname][key].setdefault("by_src", {})[src] = {"n": int(m.sum()), "frac_cov>0": float((cov[m] > 0).mean()),
                            "spearman": sp(cov[m], y[m]), "nll_mean": float(y[m].mean()), "buckets": buckets(cov[m], y[m])}
json.dump(res, open("results.json", "w"), indent=1)
for corp in res:
    for k, v in res[corp].items():
        if "Excess" in k and "heldout" not in k: continue
        if k == "ndocs": continue
        print(corp, k, v["n"], "cov>0 %.2f" % v["frac_cov>0"], "med", v["median_cov"], "rho %.3f" % v["spearman"], "ci", [round(c, 3) for c in v["ci95"]], {b: (x["n"], round(x["nll"], 2) if x["nll"] else None) for b, x in v["buckets"].items()})
