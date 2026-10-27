"""Pure-PyTorch reference of NVIDIA Nemotron-Labs Dory 1.0 4B (MXFP8 checkpoint).

Ported from the math in vLLM's merged Dory model (vllm/model_executor/models/dory.py,
Apache-2.0, PR 60149); there is no transformers implementation yet. The MXFP8 weights
(F8_E4M3 values, one E8M0 scale per 32 input columns) are dequantized exactly to BF16 at
load, so compute is BF16 weight-dequantized, NOT native FP8. Route label for every number:
"torch <device> BF16 compute, weights exact-dequantized from MXFP8".

Commands:
  sanity  --loops 1,2,4 --text-file F      mean NLL / bits per byte per loop count, greedy sample
  speed   --loops 1,2,4 --prompt-len N --gen M   prefill and decode tokens/s per loop count
  score   --panel JSONL --loops 2         per-document NLL and bytes (field "text")
"""
import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

EPS = 1e-6
MODEL_DIR = Path("/Volumes/NVM/AI_Agent_Runtime/models/nvidia-dory1.0-4b-mxfp8")


def justnorm(x):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + EPS)).to(x.dtype)


def slerp(a, b, alpha, alpha_scale):
    lr = (alpha.float() * alpha_scale).abs()
    ya, yb = justnorm(a).float(), justnorm(b).float()
    return justnorm(ya + lr * (yb - ya)).to(a.dtype)


def dequant_mxfp8(w_fp8, scale_u8):
    rows, cols = w_fp8.shape
    w = w_fp8.to(torch.float32).view(rows, cols // 32, 32)
    s = torch.exp2(scale_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    return (w * s).view(rows, cols).to(torch.bfloat16)


def rope_tables(head_dim, theta, max_pos, device):
    inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    t = torch.arange(max_pos, dtype=torch.float32)
    f = torch.outer(t, inv)
    emb = torch.cat([f, f], dim=-1)
    return emb.cos().to(device), emb.sin().to(device)


def apply_rope(x, cos, sin):  # x [T, heads, hd]; neox style, full rotary
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return (x.float() * cos[:, None, :] + rot.float() * sin[:, None, :]).to(x.dtype)


class Dory:
    def __init__(self, device="cpu", model_dir=MODEL_DIR, max_pos=8192):
        self.dev = torch.device(device)
        self.cfg = c = json.load(open(model_dir / "config.json"))
        self.n_in, self.n_rec = c["n_input_layers"], c["n_recurrent_layers"]
        self.nl = c["num_hidden_layers"]
        self.hd, self.nh, self.nkv = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        self.std = c["initializer_range"]
        self.alpha_scale = c["ngpt_alpha_init"] / self.std
        g0 = c["attention_output_gate_logit_scale_init"] or c["hidden_size"] ** 0.5
        self.sqk_factor = self.hd ** 0.5 / self.std
        self.sgate_factor = g0 ** 0.5 / self.std
        self.suv_factor = c["hidden_size"] ** 0.5
        self.window = c["sliding_window"]
        self.types = c["layer_types"]
        self.loops = c["n_recurrent_loops"]
        self.rope = {
            t: rope_tables(self.hd, c["rope_parameters"][t]["rope_theta"], max_pos, self.dev)
            for t in ("sliding_attention", "full_attention")
        }
        st = safe_open(str(model_dir / "model.safetensors"), "pt")
        keys = set(st.keys())
        dev = self.dev

        def get(name):
            if name + ".weight_scale" in keys:
                return dequant_mxfp8(st.get_tensor(name + ".weight"), st.get_tensor(name + ".weight_scale")).to(dev)
            return st.get_tensor(name + ".weight").to(dev)

        def vec(name):
            return st.get_tensor(name).to(dev)

        self.emb = st.get_tensor("backbone.embeddings.weight").to(dev)
        self.head = st.get_tensor("lm_head.weight").to(dev)
        self.logit_scale = vec("lm_head.logit_scale").float() / self.std
        self.layers = []
        for i in range(self.nl):
            p = f"backbone.layers.{i}."
            if self.types[i] == "mlp":
                m = p + "mixer."
                self.layers.append(dict(
                    kind="mlp", alpha=vec(p + "mlp_alpha"),
                    gate_up=torch.cat([get(m + "gate_proj"), get(m + "up_proj")], 0),
                    down=get(m + "down_proj"), suv_gate=vec(m + "suv_gate"), suv_up=vec(m + "suv_up")))
            else:
                m = p + "mixer."
                self.layers.append(dict(
                    kind=self.types[i], alpha=vec(p + "attn_alpha"),
                    qkv=torch.cat([get(m + "q_proj"), get(m + "k_proj"), get(m + "v_proj")], 0),
                    g=get(m + "g_proj"), o=get(m + "o_proj"), sqk=vec(m + "sqk"), s_gate=vec(m + "s_gate")))

    # one physical sublayer; cache entry is (K, V, kpos) or None
    def layer(self, i, x, pos, cache):
        L = self.layers[i]
        if L["kind"] == "mlp":
            m = F.linear(x, L["gate_up"])
            g, u = m.chunk(2, dim=-1)
            g = (g.float() * (L["suv_gate"].float() * self.suv_factor)).to(m.dtype)
            u = (u.float() * (L["suv_up"].float() * self.suv_factor)).to(m.dtype)
            m = justnorm((F.silu(g.float()) * u.float()).to(m.dtype))
            return slerp(x, F.linear(m, L["down"]), L["alpha"], self.alpha_scale), cache
        T = x.shape[0]
        qs, ks = self.nh * self.hd, self.nkv * self.hd
        q, k, v = F.linear(x, L["qkv"]).split([qs, ks, ks], dim=-1)
        gate = F.linear(x, L["g"])
        cos, sin = self.rope[L["kind"]]
        cs, sn = cos[pos], sin[pos]
        q = apply_rope(q.view(T, self.nh, self.hd), cs, sn)
        k = apply_rope(k.view(T, self.nkv, self.hd), cs, sn)
        sqk = (L["sqk"].float() * self.sqk_factor).view(1, self.nh, self.hd)
        q = (sqk.square() * justnorm(q).float()).to(x.dtype)
        k = justnorm(k)
        v = v.view(T, self.nkv, self.hd)
        kt, vt = k.transpose(0, 1), v.transpose(0, 1)  # [nkv, T, hd]
        if cache is not None:
            kt = torch.cat([cache[0], kt], 1)
            vt = torch.cat([cache[1], vt], 1)
            kpos = torch.cat([cache[2], pos])
        else:
            kpos = pos
        sliding = L["kind"] == "sliding_attention"
        allowed = kpos[None, :] <= pos[:, None]
        if sliding:
            allowed &= kpos[None, :] > pos[:, None] - self.window
        rep = self.nh // self.nkv
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], kt.repeat_interleave(rep, 0)[None], vt.repeat_interleave(rep, 0)[None],
            attn_mask=allowed[None, None])[0].transpose(0, 1).reshape(T, qs)
        sg = (L["s_gate"].float() * self.sgate_factor).square()
        out = justnorm((out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype))
        new = slerp(x, F.linear(out, L["o"]), L["alpha"], self.alpha_scale)
        if cache is not None or True:
            keep = self.window - 1 if sliding else None
            nk, nv, npos = (kt, vt, kpos) if keep is None else (kt[:, -keep:], vt[:, -keep:], kpos[-keep:])
            return new, (nk, nv, npos)
        return new, None

    def forward(self, ids, pos, caches=None, loops=None, want_cache=False):
        """ids [T] long, pos [T] long. caches: dict (loop,layer)->entry. Returns hidden [T,H]."""
        loops = loops or self.loops
        caches = caches if caches is not None else ({} if want_cache else None)
        use = caches is not None
        h = self.emb[ids]

        def run(i, h, key):
            old = caches.get(key) if use else None
            h, ent = self.layer(i, h, pos, old)
            if use:
                caches[key] = ent
            return h

        for i in range(self.n_in):
            h = run(i, h, (-1, i))
        inp = h
        state = inp
        for lp in range(loops):
            h = justnorm(state + inp)
            for i in range(self.n_in, self.n_in + self.n_rec):
                h = run(i, h, (lp, i))
            state = justnorm(h)
        h = state
        for i in range(self.n_in + self.n_rec, self.nl):
            h = run(i, h, (-2, i))
        return h, caches

    def logits(self, h):
        return F.linear(h, self.head).float() * self.logit_scale

    @torch.no_grad()
    def nll(self, ids, loops, chunk=512):
        """Teacher-forced total NLL (nats) over ids[1:], full-sequence, no cache reuse."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.dev)
        T = ids.numel()
        h, _ = self.forward(ids[:-1], torch.arange(T - 1, device=self.dev), loops=loops)
        tot = 0.0
        for s in range(0, T - 1, chunk):
            lg = self.logits(h[s:s + chunk])
            tot += F.cross_entropy(lg, ids[1 + s:1 + s + chunk], reduction="sum").item()
        return tot, T - 1

    @torch.no_grad()
    def generate(self, ids, n, loops):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.dev)
        T = ids.numel()
        h, caches = self.forward(ids, torch.arange(T, device=self.dev), loops=loops, want_cache=True)
        out = [int(self.logits(h[-1:]).argmax(-1))]
        for t in range(n - 1):
            tok = torch.tensor([out[-1]], device=self.dev)
            h, caches = self.forward(tok, torch.tensor([T + t], device=self.dev), caches=caches, loops=loops)
            out.append(int(self.logits(h[-1:]).argmax(-1)))
        return out


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sanity", "speed", "score", "t0"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--loops", default="2")
    ap.add_argument("--text-file")
    ap.add_argument("--panel", help="docs.jsonl with doc_id and text")
    ap.add_argument("--doc-ids", help="JSON list of doc ids (or objects with doc_id); default all")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument("--student-tokenizer", help="16K student tokenizer.json for the t0 transplant")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    t0 = time.time()
    m = Dory(a.device)
    sync(m.dev)
    print(f"load {time.time()-t0:.1f}s device={a.device} threads={a.threads}", flush=True)
    loops = [int(x) for x in a.loops.split(",")]
    if a.cmd == "sanity":
        text = open(a.text_file).read()
        ids = tok.encode(text).ids[: a.max_tokens]
        nbytes = len(tok.decode(ids).encode())
        for lp in loops:
            t0 = time.time(); tot, n = m.nll(ids, lp); sync(m.dev)
            print(f"loops={lp} tokens={n} nll/token={tot/n:.4f} bits/byte={tot/math.log(2)/nbytes:.4f} {time.time()-t0:.1f}s", flush=True)
        prompt = tok.encode("The capital of France is").ids
        for lp in loops:
            g = m.generate(prompt, 24, lp)
            print(f"loops={lp} greedy: {tok.decode(prompt + g)!r}", flush=True)
    elif a.cmd == "speed":
        base = tok.encode(open(a.text_file).read()).ids if a.text_file else list(range(1000, 1000 + a.prompt_len))
        prompt = base[: a.prompt_len]
        for lp in loops:
            ids = torch.tensor(prompt, device=m.dev)
            m.forward(ids[:8], torch.arange(8, device=m.dev), loops=lp); sync(m.dev)  # warmup
            sync(m.dev); t0 = time.time()
            h, caches = m.forward(ids, torch.arange(len(prompt), device=m.dev), loops=lp, want_cache=True); sync(m.dev)
            tp = time.time() - t0
            nxt = int(m.logits(h[-1:]).argmax(-1)); sync(m.dev); t0 = time.time()
            for t in range(a.gen):
                h, caches = m.forward(torch.tensor([nxt], device=m.dev), torch.tensor([len(prompt) + t], device=m.dev), caches=caches, loops=lp)
                nxt = int(m.logits(h[-1:]).argmax(-1))
            sync(m.dev); td = time.time() - t0
            print(json.dumps(dict(loops=lp, device=a.device, threads=a.threads, prompt=len(prompt), prefill_s=round(tp, 3),
                                  prefill_tok_s=round(len(prompt) / tp, 1), gen=a.gen, decode_s=round(td, 3),
                                  decode_tok_s=round(a.gen / td, 2))), flush=True)
    elif a.cmd == "t0":
        # Stage T0 transplant: the 16K student vocabulary is a subset of the teacher vocabulary, so
        # embedding and head rows are copied exactly (no training); the model reads student tokens.
        sys.path.insert(0, str(Path(__file__).parent))
        from transplant_map import build
        sv, pieces, tv = build(a.student_tokenizer, str(MODEL_DIR / "tokenizer.json"))
        n = len(sv)
        tid = torch.zeros(n, dtype=torch.long)
        for s_, i_ in sv.items():
            tid[i_] = pieces[i_][0]  # exact for all but the two specials (unused in text)
        bos_row = m.emb[1:2].clone()
        m.emb = torch.cat([m.emb[tid.to(m.dev)], bos_row], 0)
        m.head = m.head[tid.to(m.dev)]
        m.logit_scale = m.logit_scale[tid.to(m.dev)]
        bos = n
        stok = Tokenizer.from_file(a.student_tokenizer)
        docs = {}
        for l in open(a.panel):
            r = json.loads(l); docs[r["doc_id"]] = r["text"]
        want = json.load(open(a.doc_ids))
        out = open(a.out, "a") if a.out else sys.stdout
        for lp in loops:
            for di, doc_id in enumerate(want):
                nll = 0.0; ntok = 0
                for w in byte_windows(docs[doc_id], 1024):
                    ids = [bos] + stok.encode(w, add_special_tokens=False).ids
                    t, k = m.nll(ids, lp); nll += t; ntok += k
                nb = len(docs[doc_id].encode())
                out.write(json.dumps(dict(doc_id=doc_id, loops=lp, mode="t0_exact_subset_16k", device=a.device, bytes=nb,
                                          scored_tokens=ntok, nll_nats=nll, bits_per_byte=nll / math.log(2) / nb)) + "\n")
                out.flush()
                if di % 4 == 0:
                    print(f"t0 loops={lp} doc {di+1}/{len(want)}", file=sys.stderr, flush=True)
    else:
        # Same windows as the WRX teacher scoring packet: <=1024 UTF-8-byte windows of each
        # document, each scored independently as [BOS] + tokens (prepare_score.py).
        docs = {}
        for l in open(a.panel):
            r = json.loads(l)
            docs[r["doc_id"]] = r["text"]
        want = json.load(open(a.doc_ids)) if a.doc_ids else list(docs)
        want = [w["doc_id"] if isinstance(w, dict) else w for w in want]
        bos = tok.token_to_id("<s>")
        out = open(a.out, "a") if a.out else sys.stdout
        for lp in loops:
            for di, doc_id in enumerate(want):
                nll = 0.0; ntok = 0
                for w in byte_windows(docs[doc_id], 1024):
                    ids = [bos] + tok.encode(w, add_special_tokens=False).ids
                    t, n = m.nll(ids, lp); nll += t; ntok += n
                out.write(json.dumps(dict(doc_id=doc_id, loops=lp, device=a.device, bytes=len(docs[doc_id].encode()),
                                          scored_tokens=ntok, nll_nats=nll,
                                          bits_per_byte=nll / math.log(2) / len(docs[doc_id].encode()))) + "\n")
                out.flush()
                if di % 8 == 0:
                    print(f"loops={lp} doc {di+1}/{len(want)}", file=sys.stderr, flush=True)


def byte_windows(text, max_bytes=1024):
    out, cur, used = [], [], 0
    for ch in text:
        n = len(ch.encode("utf-8"))
        if used + n > max_bytes and cur:
            out.append("".join(cur)); cur, used = [], 0
        cur.append(ch); used += n
    if cur:
        out.append("".join(cur))
    return out


if __name__ == "__main__":
    main()
