#!/usr/bin/env python3
"""UNCLEAN G2-A decoding-lever generation, batched CPU runner (v3).

Extended from sco339/student_generate_v1.py (SHA-256 163e62d9aa090dbc26c86597a1e81bd157288db83ddd27d3a01e2d5cfa01c5c5,
unmodified) via g2a_generate_v2.py. Differences vs the single-sample v2 path:
  - all 20 prompts of one (checkpoint, arm, format) are generated in one padded batch
    (right padding with token 0; each row reads its own last-position logits, so padded
    positions are never attended to under causal attention)
  - sampling arms use per-row seeded CDF-inverse sampling:
    u ~ Uniform(0,1) from torch.Generator(seed); token = first i with cdf[i] >= u (clamped)
    after temperature scaling and top-p nucleus masking (keep cumulative mass <= p plus the crossing token)
  - deterministic arms use argmax
Frozen decoding arms (8) x formats raw/chat x 20 prompts, <=128 new tokens, stop at EOS (id 0).
Chat template (documented assumption, never used in training): "User: {text}\\nAssistant: "
All outputs UNCLEAN: exploratory panel, not held-out; no clean-data claim.
"""
import argparse, hashlib, json
from pathlib import Path

ARMS = [
    {"name": "greedy",        "do_sample": False, "temperature": None, "top_p": None, "rep": None, "norep": None},
    {"name": "rep1.1",        "do_sample": False, "temperature": None, "top_p": None, "rep": 1.1,  "norep": None},
    {"name": "rep1.3",        "do_sample": False, "temperature": None, "top_p": None, "rep": 1.3,  "norep": None},
    {"name": "norep3",        "do_sample": False, "temperature": None, "top_p": None, "rep": None, "norep": 3},
    {"name": "norep4",        "do_sample": False, "temperature": None, "top_p": None, "rep": None, "norep": 4},
    {"name": "t0.7_p0.9",     "do_sample": True,  "temperature": 0.7,  "top_p": 0.9,  "rep": None, "norep": None},
    {"name": "t0.9_p0.9",     "do_sample": True,  "temperature": 0.9,  "top_p": 0.9,  "rep": None, "norep": None},
    {"name": "rep1.1_norep3", "do_sample": False, "temperature": None, "top_p": None, "rep": 1.1,  "norep": 3},
]
FORMATS = ["raw", "chat"]
CHAT_TEMPLATE = "User: {text}\nAssistant: "
MAX_NEW = 128
SAMPLING_DOC = ("do_sample arms: logits/temperature -> top-p nucleus mask (keep cum mass<=p plus crossing token) "
                "-> softmax -> cdf -> u~Uniform(0,1) from per-sample torch.Generator(seed) -> first i with cdf[i]>=u, clamped")

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def sample_seed(ckpt_tag: str, arm: str, fmt: str, prompt_id: str) -> int:
    h = hashlib.sha256(f"g2a|{ckpt_tag}|{arm}|{fmt}|{prompt_id}".encode("utf8")).hexdigest()
    return int(h[:8], 16)

def nucleus_mask(logits, top_p):
    import torch
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    keep_sorted = (cum - probs) <= top_p
    keep_sorted[0] = True
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep[sorted_idx] = keep_sorted
    return keep

def main():
    import torch
    from tokenizers import Tokenizer
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    from experiments.t64_quality.t64cs_hybrid import build_model, bf16_autocast

    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha', required=True)
    p.add_argument('--ckpt-tag', required=True, choices=['CE', 'KD', 'A2'])
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--tokenizer-sha', required=True)
    p.add_argument('--prompts', type=Path, required=True)
    p.add_argument('--prompts-sha', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)

    pins = ((a.checkpoint, a.checkpoint_sha), (a.tokenizer, a.tokenizer_sha), (a.prompts, a.prompts_sha))
    if any(digest(path) != sha for path, sha in pins):
        raise ValueError('pin mismatch')
    pdata = json.loads(a.prompts.read_text(encoding='utf8'))
    prompts = pdata['prompts']
    residuals = pdata.get('residuals', [])
    if len(prompts) != 20 or len({r['id'] for r in prompts}) != 20:
        raise ValueError('prompt count/identity')

    tok = Tokenizer.from_file(str(a.tokenizer))
    vocab = tok.get_vocab_size(with_added_tokens=True)
    if tok.token_to_id('\n') != 0:
        raise ValueError('EOS mismatch')
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    if ck.get('arch') != 't64cs_hybrid' or ck['arch_config']['vocab_size'] != vocab:
        raise ValueError('model/tokenizer mismatch')
    qat_bits_eff = int(ck.get('qat_bits', 4))
    apply_qat_bits(qat_bits_eff)
    model = build_model(ck['arch_config'])
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.enable_qat(bool(ck.get('qat_enabled', False)))
    maxctx = int(ck['arch_config'].get('max_seq_len', 512))
    arch_info = {k: ck['arch_config'].get(k) for k in ('vocab_size', 'max_seq_len', 'd_model', 'n_layers', 'n_heads')}
    del ck
    device = torch.device(a.device)
    model.to(device).eval()
    results = []
    with torch.inference_mode():
        for arm in ARMS:
            for fmt in FORMATS:
                rows = []
                for row in prompts:
                    text = row['text'] if fmt == 'raw' else CHAT_TEMPLATE.format(text=row['text'])
                    ids = list(tok.encode(text, add_special_tokens=False).ids)
                    if not ids or len(ids) + MAX_NEW > maxctx:
                        raise ValueError('prompt/context overflow')
                    rows.append({'id': row['id'], 'text': row['text'], 'ids': ids,
                                 'seed': sample_seed(a.ckpt_tag, arm['name'], fmt, row['id']),
                                 'done': False, 'gen': [], 'norep': {}, 'nmasked': 0})
                gens = [torch.Generator().manual_seed(r['seed']) for r in rows]
                for _ in range(MAX_NEW):
                    active = [i for i, r in enumerate(rows) if not r['done']]
                    if not active:
                        break
                    lens = [len(rows[i]['ids']) for i in range(len(rows))]
                    maxlen = max(lens[i] for i in active)
                    x = torch.zeros(len(rows), maxlen, dtype=torch.long, device=device)
                    for i in active:
                        x[i, :len(rows[i]['ids'])] = torch.tensor(rows[i]['ids'], dtype=torch.long, device=device)
                    left = torch.full((len(rows), 2), vocab, dtype=torch.long, device=device)
                    with bf16_autocast(device):
                        out = model(x, left_ctx=left)
                    logits_all = (out[0] if isinstance(out, tuple) else out)
                    for i in active:
                        r = rows[i]
                        logits = logits_all[i, len(r['ids'])-1].float().clone()
                        if not torch.isfinite(logits).all():
                            raise ValueError('nonfinite logits')
                        if arm['rep'] is not None:
                            pen = arm['rep']
                            for t in set(r['ids']):
                                v = logits[t].item()
                                logits[t] = v / pen if v > 0 else v * pen
                        if arm['norep'] is not None:
                            k = arm['norep'] - 1
                            if len(r['ids']) >= k:
                                forb = r['norep'].get(tuple(r['ids'][-k:]), None)
                                if forb:
                                    idx = torch.tensor(sorted(forb), dtype=torch.long, device=device)
                                    logits[idx] = torch.full_like(logits[idx], -1e9)
                                    r['nmasked'] += 1
                        if arm['do_sample']:
                            logits = logits / arm['temperature']
                            logits[~nucleus_mask(logits, arm['top_p']).to(device)] = float('-inf')
                            probs = torch.softmax(logits, dim=-1)
                            cdf = torch.cumsum(probs, dim=-1)
                            u = torch.rand((), generator=gens[i], device=device).item()
                            nxt = int(torch.clamp(cdf.searchsorted(torch.tensor(u, device=device)), max=vocab-1).item())
                        else:
                            nxt = int(torch.argmax(logits).item())
                        r['ids'].append(nxt)
                        r['gen'].append(nxt)
                        if arm['norep'] is not None:
                            k = arm['norep'] - 1
                            if len(r['ids']) >= k + 1:
                                r['norep'].setdefault(tuple(r['ids'][-(k+1):-1]), set()).add(nxt)
                        if nxt == 0:
                            r['done'] = True
                for r in rows:
                    results.append({
                        'prompt_id': r['id'], 'prompt': r['text'], 'format': fmt, 'arm': arm['name'],
                        'seed': r['seed'], 'n_new': len(r['gen']), 'ended_eos': r['done'],
                        'n_ngram_masks': r['nmasked'],
                        'token_ids': r['gen'],
                        'text': tok.decode(r['gen'], skip_special_tokens=True),
                        'rubric': 'unscored',
                    })
    if any(digest(path) != sha for path, sha in pins):
        raise ValueError('input changed')
    script_sha = digest(Path(__file__).resolve())
    result = {
        'label': 'UNCLEAN', 'residuals': residuals, 'ckpt_tag': a.ckpt_tag,
        'checkpoint_sha256': a.checkpoint_sha, 'tokenizer_sha256': a.tokenizer_sha,
        'prompt_rubric_sha256': a.prompts_sha, 'script_sha256': script_sha,
        'generator_parent_sha256': '163e62d9aa090dbc26c86597a1e81bd157288db83ddd27d3a01e2d5cfa01c5c5',
        'max_new_tokens': MAX_NEW, 'arms': ARMS, 'formats': FORMATS,
        'chat_template': CHAT_TEMPLATE, 'sampling': SAMPLING_DOC,
        'device': a.device, 'arch_info': arch_info, 'qat_bits_effective': qat_bits_eff,
        'results': results,
    }
    with a.out.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print(f"wrote {a.out} with {len(results)} samples")

if __name__ == '__main__':
    main()
