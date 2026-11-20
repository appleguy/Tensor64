#!/usr/bin/env python3
"""Likelihood-based factual/commonsense eval (factual_likelihood_v1): signal even when sampled generations are poor.

For each MC item: length-normalised (mean per-token) and summed log-prob of every choice continuation given the prompt, in
  chat  : "User: {question}\\nAssistant:" + " {choice}"     (the SFT / 48x128 framing)
  plain : "{question}" + " {choice}"
Reports accuracy (argmax of normalised logp; also summed), mean margin (correct minus best distractor, per-token logp) and the exact
chance level (mean 1/n_choices), per category. Free-form subset: reference-answer NLL/token, and the fraction of times the true
reference beats 3 deterministic answers borrowed from other questions (chance ~0.5).
Works on any T64CSHybrid checkpoint via the same loader as the locked eval (strict_checkpoint_model; apply_qat_bits(ck.qat_bits);
arch_config carries head_rank/loops/etc). Batch size 1 (no MoE capacity coupling). CPU-friendly; no training, read-only.
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
DATA = Path(__file__).resolve().parent / "factual_likelihood_v1"
TOK_DEFAULT = r"E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json"
SCHEMA = "t64-factual-likelihood-v1"
MAXLEN = 512


def fmt_prefix(question: str, style: str) -> str:
    return f"User: {question}\nAssistant:" if style == "chat" else question


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class Scorer:
    def __init__(self, model, tokenizer, device="cpu"):
        import torch
        self.torch, self.model, self.tok, self.device = torch, model, tokenizer, device

    def _ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def cont_logp(self, prefix: str, cont: str):
        """(sum logp, n_tokens) of ' '+cont given prefix."""
        torch = self.torch
        p, c = self._ids(prefix), self._ids(" " + cont)
        ids = (p + c)[-MAXLEN:]
        nc = min(len(c), len(ids) - 1)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            r = self.model(x)
            logits = (r[0] if isinstance(r, tuple) else r)[0].float()
        lp = torch.log_softmax(logits[:-1], dim=-1)
        tgt = x[0, 1:]
        tok_lp = lp.gather(1, tgt[:, None])[:, 0]
        return float(tok_lp[-nc:].sum()), nc

    def cont_logp_normalized(self, prefix: str, cont: str, unit: str):
        """Return summed logp and a token/char/UTF-8-byte continuation denominator."""
        torch = self.torch
        p, ctext = self._ids(prefix), " " + cont
        enc = self.tok.encode(ctext, add_special_tokens=False)
        c = enc.ids
        ids = (p + c)[-MAXLEN:]
        nc = min(len(c), len(ids) - 1)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            r = self.model(x)
            logits = (r[0] if isinstance(r, tuple) else r)[0].float()
        lp = torch.log_softmax(logits[:-1], dim=-1)
        tgt = x[0, 1:]
        tok_lp = lp.gather(1, tgt[:, None])[:, 0]
        score = float(tok_lp[-nc:].sum()) if nc else 0.0
        if unit == "tokens":
            denominator = nc
        else:
            offsets = getattr(enc, "offsets", None)
            if offsets is not None and nc:
                start = min(int(a) for a, _ in offsets[-nc:])
                end = max(int(b) for _, b in offsets[-nc:])
                scored_text = ctext[start:end]
            else:
                scored_text = ctext
            denominator = (len(scored_text.encode("utf-8")) if unit == "bytes"
                           else len(scored_text))
        return score, max(int(denominator), 1)


def mc_metrics(records):
    """records: list of dicts with 'cat','n','norm':[..],'sum':[..],'ans':int -> accuracy etc."""
    out = {}
    groups = {"all": records}
    for r in records:
        groups.setdefault(r["cat"], []).append(r)
    for g, rs in groups.items():
        n = len(rs)
        acc_n = sum(max(range(r["n"]), key=lambda i: r["norm"][i]) == r["ans"] for r in rs) / n
        acc_s = sum(max(range(r["n"]), key=lambda i: r["sum"][i]) == r["ans"] for r in rs) / n
        margins = [r["norm"][r["ans"]] - max(v for i, v in enumerate(r["norm"]) if i != r["ans"]) for r in rs]
        chance = sum(1 / r["n"] for r in rs) / n
        out[g] = {"n": n, "acc_norm": acc_n, "acc_sum": acc_s, "chance": chance,
                  "acc_norm_minus_chance": acc_n - chance, "se": math.sqrt(max(acc_n * (1 - acc_n), 1e-9) / n),
                  "mean_margin": sum(margins) / n}
    return out


def eval_mc(sc, items, style, log, normalization_unit="tokens"):
    recs = []
    for k, it in enumerate(items):
        pre = fmt_prefix(it["question"], style)
        norm, tot = [], []
        for c in it["choices"]:
            if normalization_unit == "tokens":
                s, n = sc.cont_logp(pre, c)
                denominator = n
            else:
                s, denominator = sc.cont_logp_normalized(pre, c, normalization_unit)
            tot.append(s); norm.append(s / max(denominator, 1))
        recs.append({"id": it["id"], "cat": it["category"], "n": len(it["choices"]), "norm": norm, "sum": tot, "ans": it["answer_index"]})
        if k % 100 == 0:
            log(f"  {style} {k}/{len(items)}")
    return recs


def eval_free(sc, ff, style, log):
    n = len(ff)
    nll, wins, pairs, nlls_sum = [], 0, 0, []
    for k, it in enumerate(ff):
        pre = fmt_prefix(it["question"], style)
        s, t = sc.cont_logp(pre, it["reference"])
        ref = -s / max(t, 1)
        nll.append(ref); nlls_sum.append(-s)
        for d in (1, 2, 3):
            ws, wt = sc.cont_logp(pre, ff[(k + d) % n]["reference"])
            wins += ref < (-ws / max(wt, 1)); pairs += 1
    return {"n": n, "ref_nll_per_token": sum(nll) / n, "ref_nll_sum": sum(nlls_sum) / n,
            "ref_beats_borrowed_answer": wins / pairs, "chance": 0.5, "pairs": pairs}


def load_model(checkpoint, device, loops=None, *, engram_mute=False, head_fp16=False,
               expected_vocab_size=None):
    import torch
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    apply_qat_bits(int(ck.get("qat_bits", 4)))
    config = ck.get("arch_config")
    if expected_vocab_size is not None and (not isinstance(config, dict)
                                             or config.get("vocab_size") != expected_vocab_size):
        raise ValueError("checkpoint output vocabulary does not match tokenizer")
    if isinstance(config, dict) and config.get("vocab_size") != 8192:
        if ck.get("arch") != "t64cs_hybrid" or "model_state_dict" not in ck:
            raise RuntimeError("Custom-vocabulary scoring requires a Tensor64 CS Hybrid checkpoint")
        from experiments.t64_quality.t64cs_hybrid import build_model
        model = build_model(config)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        qat_enabled = bool(ck.get("qat_enabled", False))
        model.enable_qat(qat_enabled)
        model = model.to(device).eval()
        if engram_mute:
            if model.engram is None:
                raise RuntimeError("--engram-mute requested for a checkpoint without an Engram branch")
            model.engram_muted = True
        if head_fp16:
            model.set_eval_head_fp16(True)
        meta = {"step": ck.get("step"), "sft_steps": ck.get("steps"),
                "qat_enabled": qat_enabled, "num_parameters": sum(p.numel() for p in model.parameters()),
                "checkpoint_class": "t64cs_hybrid_custom_vocabulary", "architecture": config,
                "engram_muted": bool(engram_mute),
                "output_head_mode": "fp16" if head_fp16 else
                                    (f"fake_int{int(ck.get('qat_bits', 4))}" if qat_enabled else "checkpoint_precision")}
    else:
        del ck
        from experiments.t64_quality.eval_english_facts_checkpoint_v2 import strict_checkpoint_model
        model, meta = strict_checkpoint_model(
            Path(checkpoint), device, engram_mute=engram_mute, head_fp16=head_fp16,
        )
    if loops is not None:
        from experiments.t64_quality.depth_override_v1 import set_depth
        meta["depth_override"] = str(set_depth(model, loops))
    return model, meta


def load_eval_tokenizer(path: Path):
    """Load the pinned frozen tokenizer or a SHA-manifested tokenizer-cmp arm."""
    from experiments.t64_quality.eval_english_facts_checkpoint_v1 import EXPECTED_TOK_SHA, sha256
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError(path)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(path))
    vocab = tokenizer.get_vocab_size(with_added_tokens=True)
    if (tokenizer.token_to_id("<|t64_bos|>") == 0 and tokenizer.token_to_id("<|t64_eos|>") == 1
            and vocab == 8192):
        return tokenizer   # D640 8K tokenizer (fresh run, 2026-11-19); this eval adds no special tokens
    if tokenizer.token_to_id("<|endoftext|>") != 0 or tokenizer.token_to_id("<|pad|>") != 1:
        raise RuntimeError("Tokenizer special token IDs differ from the frozen contract")
    digest = sha256(path)
    if digest == EXPECTED_TOK_SHA:
        if vocab != 8192:
            raise RuntimeError("Frozen tokenizer vocabulary changed")
    else:
        manifest_path = path.parent / "build_manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise RuntimeError("Custom tokenizer lacks its build manifest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("schema") != "t64-tokenizer-cmp-tokenizer-v1"
                or manifest.get("tokenizer_sha256") != digest
                or manifest.get("vocab_size") != vocab
                or vocab not in (8192, 12288, 16384)):
            raise RuntimeError("Custom tokenizer build manifest does not match")
    return tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=TOK_DEFAULT); ap.add_argument("--items", default=str(DATA / "items_v1.jsonl"))
    ap.add_argument("--freeform", default=str(DATA / "freeform_v1.jsonl")); ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--loops", type=int, default=None, help="optional recurrence depth override")
    ap.add_argument("--label", default="")
    ap.add_argument("--normalization-unit", choices=("tokens", "bytes", "chars"), default="tokens",
                    help="MC choice-score denominator; default preserves historical token normalization")
    ap.add_argument("--engram-mute", action="store_true",
                    help="bypass the checkpoint's Engram branch for this evaluation only")
    ap.add_argument("--head-fp16", action="store_true",
                    help="use an FP16 output-head copy while retaining fake-quant input embeddings")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)
    tok = load_eval_tokenizer(Path(a.tokenizer))
    model, meta = load_model(
        a.checkpoint, a.device, a.loops,
        engram_mute=a.engram_mute, head_fp16=a.head_fp16,
        expected_vocab_size=tok.get_vocab_size(with_added_tokens=True),
    )
    items = [json.loads(l) for l in open(a.items)]
    ff = [json.loads(l) for l in open(a.freeform)]
    if a.limit:
        items, ff = items[:a.limit], ff[:a.limit]
    sc = Scorer(model, tok, a.device)
    t0 = time.time()
    res = {"schema": SCHEMA, "label": a.label, "normalization_unit": a.normalization_unit,
           "checkpoint": str(a.checkpoint), "checkpoint_sha256": sha256(a.checkpoint),
           "items_sha256": sha256(a.items), "freeform_sha256": sha256(a.freeform), "model": {k: meta[k] for k in
           ("step", "sft_steps", "qat_enabled", "num_parameters", "checkpoint_class") if k in meta}, "mc": {}, "freeform": {}}
    res["model"]["engram_muted"] = meta.get("engram_muted", False)
    res["model"]["output_head_mode"] = meta.get("output_head_mode")
    res["model"]["arch"] = meta.get("architecture")
    per_item = {}
    for style in ("chat", "plain"):
        recs = eval_mc(sc, items, style, log, a.normalization_unit)
        res["mc"][style] = mc_metrics(recs)
        per_item[style] = recs
        res["freeform"][style] = eval_free(sc, ff, style, log)
    res["seconds"] = time.time() - t0
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out).with_suffix(".items.json").write_text(json.dumps(per_item))
    for style in ("chat", "plain"):
        m = res["mc"][style]["all"]; f = res["freeform"][style]
        log(f"{style}: acc_norm={m['acc_norm']:.4f} chance={m['chance']:.4f} margin={m['mean_margin']:.4f} | free-form refNLL/tok={f['ref_nll_per_token']:.3f} beats-borrowed={f['ref_beats_borrowed_answer']:.3f}")


if __name__ == "__main__":
    main()
