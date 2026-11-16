#!/usr/bin/env python3
"""Two-phase Nemotron short-thinking generation for the student (t-train.5/t-train.10).

Phase 1 asks the teacher for a short thinking span (thinking ON), capped at ~36 teacher tokens. Phase 2 asks for the
answer with the kept span closed, so the answer is conditioned on exactly the prefix the student will emit. Both phases
record the teacher's token ids and top-k logprobs; build_records.py turns them into records.jsonl (THINK_START ...
THINK_END spans) and the KD cache (soft KD on aligned thinking/answer positions, CE elsewhere).

  nemotron_short_think.py --model GGUF --runtime llama-server --prompts prompts.jsonl --out DIR \
      --teacher-tokenizer nemotron/tokenizer.json [--block block.jsonl] [--topk 32] [--parallel 4] \
      [--think-max 36] [--answer-max 384] [--temp 0.7] [--limit N] [--extra ...] [--server-args "FLAGS"]

prompts.jsonl rows: {"id", "prompt"}. Output rows: {"id", "prompt", "think": {"text", "ids", "top": [ids, logprobs],
"natural", "close": {"top": [ids, logprobs]}}, "answer", "ids", "top", "n", "finish"}.
Spans are dropped by short_think when no complete sentence/clause boundary survives the cap; build_records.py then
enforces 5..40 student tokens and a complete answer.

Nothing here needs a GPU until it is run on a leased one: llama-server is started locally on the model file.
"""
import argparse, json, math, os, re, secrets, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

PORT = 19692
THINK_OPEN, THINK_CLOSE = '<think>', '</think>'
EOT_NAMES = ('<|role_end|>', '<|im_end|>', '<|eot_id|>', '</s>', '<|endoftext|>', '<|end_of_text|>')
MARKUP_TOKEN = re.compile(r'<[^<>]{1,64}>')


def norm(s):
    return re.sub(r'[^a-z0-9 ]+', ' ', s.lower()).split()


def shingles(w, n=5):
    return {' '.join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))} or {' '.join(w)}


def tokens_fit(pieces, cut):
    """Number of whole tokens that end at or before character offset `cut`."""
    n, at = 0, 0
    for piece in pieces:
        if at + len(piece) > cut:
            break
        at += len(piece); n += 1
    return n


def close_think(pieces, max_tokens=36, min_sentence=12, min_comma=15):
    """Truncate a capped, unclosed span back to the LAST complete sentence/clause boundary.

    The plan's first tier is `.`/`;`/newline at >= 12 tokens (the latest of the three wins); a comma at >= 15 is used
    only when no first-tier boundary qualifies, else the item is dropped. Returns {"text", "tokens"} or None (never
    keep a mid-word fragment).
    """
    pieces = pieces[:max_tokens]
    text = ''.join(pieces)
    for pattern, floor in ((r'[.;](?=\s)|\n', min_sentence), (r',(?=\s)', min_comma)):
        best = None
        for m in re.finditer(pattern, text):
            cut = m.start() if m.group() == '\n' else m.end()
            n = tokens_fit(pieces, cut)
            if n >= floor and (best is None or n > best):  # latest boundary in the tier, not the first one found
                best = n
        if best:
            kept = ''.join(pieces[:best]).strip()
            return {'text': kept, 'tokens': best} if kept else None
    return None


def strip_opener(ids, tops, decode):
    """Drop leading template/markup tokens (a generated `<think>` opener) so a thinking span starts at text bytes.

    Phase 1 can emit the template's own thinking opener as the first completion token; kept as-is it either decodes
    into the span text or hits build_records' special-token filter and drops the whole item.
    """
    k = 0
    while k < len(ids):
        piece = decode(ids[k]).strip()
        if piece and not MARKUP_TOKEN.fullmatch(piece):
            break
        k += 1
    return ids[k:], (tops[0][k:], tops[1][k:])


def short_think(ids, tops, decode, close_id, max_tokens=36):
    """Keep a naturally closed span, or truncate the capped one; `tops` is the [ids, logprobs] pair per position."""
    j = ids.index(close_id) if close_id is not None and close_id in ids else None
    if j is not None and j <= max_tokens:
        return {'ids': ids[:j], 'top': (tops[0][:j], tops[1][:j]), 'natural': True,
                'close': {'top': [tops[0][j], tops[1][j]]}}
    cut = close_think([decode(i) for i in ids[:max_tokens]], max_tokens)
    if cut is None:
        return None
    n = cut['tokens']
    return {'ids': ids[:n], 'top': (tops[0][:n], tops[1][:n]), 'natural': False}


def answer_prompt(base, think_text):
    """The exact assistant prefix the student will render: thinking tokens closed, then the answer.

    Nemotron's `enable_thinking=False` template still renders an empty `<think></think>`; drop that pair before adding
    the kept span, or the model sees two thinking blocks and continues the first one instead of answering."""
    empty = f'{THINK_OPEN}{THINK_CLOSE}'
    if base.endswith(empty):
        base = base[:-len(empty)]
    return f'{base}{THINK_OPEN}{think_text}{THINK_CLOSE}\n'


def api(key, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = Request(f'http://127.0.0.1:{PORT}{path}', data=data,
                  headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start(a, key):
    kf = a.out / 'key.txt'; kf.write_text(key + '\n'); os.chmod(kf, 0o600)
    ctx = a.parallel * (a.think_max + a.answer_max + 1024)
    cmd = [a.runtime, '--model', str(a.model), '--host', '127.0.0.1', '--port', str(PORT), '--api-key-file', str(kf),
           '--no-webui', '--n-gpu-layers', '99', '--ctx-size', str(ctx), '--parallel', str(a.parallel),
           '--batch-size', '512', '--ubatch-size', '256', '--jinja'] + a.extra
    # Owner 11-16: teacher servers run at high CPU priority (W680 shares its CPU with other tenants).
    prio = {'creationflags': subprocess.HIGH_PRIORITY_CLASS} if os.name == 'nt' else {}
    p = subprocess.Popen(cmd, stdout=(a.out / 'server.out').open('ab'), stderr=(a.out / 'server.err').open('ab'),
                         stdin=subprocess.DEVNULL, **prio)
    t0 = time.monotonic()
    while True:
        if p.poll() is not None:
            raise RuntimeError('server exited %s' % p.returncode)
        if time.monotonic() - t0 > 900:
            raise TimeoutError('server startup')
        try:
            if api(key, '/health', timeout=3).get('status') == 'ok':
                return p
        except (URLError, TimeoutError, ConnectionError, OSError):
            pass
        time.sleep(1)


def load_ids(path):
    tj = json.loads(Path(path).read_text())
    added = {t['content']: t['id'] for t in tj.get('added_tokens', [])}
    vocab = {s: i for s, i in tj.get('model', {}).get('vocab', {}).items()}
    eot = next((added[n] for n in EOT_NAMES if n in added), None)
    close = added.get(THINK_CLOSE) or vocab.get(THINK_CLOSE)
    return eot, close


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, type=Path); ap.add_argument('--runtime', default='llama-server')
    ap.add_argument('--prompts', required=True, type=Path); ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--teacher-tokenizer', required=True, type=Path)
    ap.add_argument('--block', type=Path, default=None)
    ap.add_argument('--topk', type=int, default=32); ap.add_argument('--parallel', type=int, default=4)
    ap.add_argument('--think-max', type=int, default=36); ap.add_argument('--answer-max', type=int, default=384)
    ap.add_argument('--temp', type=float, default=0.7); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--answer-mode', choices=('span', 'direct'), default='span')
    ap.add_argument('--extra', nargs='*', default=[])
    ap.add_argument('--server-args', default='', help='extra llama-server flags as one string (later flags win), e.g. "--batch-size 2048 -fa on"')
    a = ap.parse_args()
    a.extra = a.extra + a.server_args.split()
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from tokenizers import Tokenizer
    ttok = Tokenizer.from_file(str(a.teacher_tokenizer))
    eot_id, close_id = load_ids(a.teacher_tokenizer)
    a.out.mkdir(parents=True, exist_ok=True)
    banned, bq, bans = [], [], []
    if a.block:
        for l in a.block.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            for k in ('question', 'prompt'):
                if r.get(k):
                    bq.append(norm(r[k]))
            for k in ('answer', 'neutral_reference'):
                if r.get(k) and len(norm(r[k])) >= 8:
                    bans.append(' '.join(norm(r[k])))
        banned = [shingles(w) for w in bq]; best = {' '.join(w) for w in bq}
    else:
        best = set()
    done = set()
    for f in ('items.jsonl', 'dropped.jsonl'):
        if (a.out / f).exists():
            done |= {json.loads(l)['id'] for l in (a.out / f).read_text().splitlines() if l.strip()}
    drop = (a.out / 'dropped.jsonl').open('a')
    todo = []
    for l in a.prompts.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r['id'] in done:
            continue
        w = norm(r['prompt']); s = shingles(w)
        why = 'exact' if ' '.join(w) in best else ('shingle' if any(len(s & b) >= 0.5 * len(s) for b in banned) else None)
        if why:
            drop.write(json.dumps({'id': r['id'], 'why': why}) + '\n'); drop.flush(); continue
        todo.append(r)
    if a.limit:
        todo = todo[:a.limit]
    print('todo', len(todo), flush=True)
    key = secrets.token_urlsafe(24)
    p = start(a, key)
    lock = threading.Lock(); st = {'n': 0, 'drop': 0, 'think': 0, 'tok': 0, 't0': time.monotonic()}
    out = (a.out / 'items.jsonl').open('a')

    def generate(prompt, n_predict):
        res = api(key, '/completion', {'prompt': prompt, 'n_predict': n_predict, 'temperature': a.temp, 'top_p': 0.95,
                                       'n_probs': a.topk, 'post_sampling_probs': False, 'cache_prompt': True,
                                       'stream': False})
        ids, tid, tlp = [], [], []
        for c in res.get('completion_probabilities') or []:
            top = c.get('top_logprobs') or c.get('top_probs') or []
            ids.append(c['id'])
            tid.append([t['id'] for t in top]); tlp.append([round(t['logprob'], 4) for t in top])
        return res.get('content', ''), ids, (tid, tlp)

    def work(r):
        base = api(key, '/apply-template', {'messages': [{'role': 'user', 'content': r['prompt']}],
                                            'chat_template_kwargs': {'enable_thinking': True}})['prompt']
        _, ids, tops = generate(base, a.think_max + 1)
        ids, tops = strip_opener(ids, tops, lambda i: ttok.decode([i], skip_special_tokens=False))
        th = short_think(ids, tops, lambda i: ttok.decode([i], skip_special_tokens=False), close_id, a.think_max)
        if th is None or not th['ids']:
            with lock:
                drop.write(json.dumps({'id': r['id'], 'why': 'think_no_boundary'}) + '\n'); drop.flush()
                st['n'] += 1; st['drop'] += 1
            return
        think_text = ''.join(ttok.decode([i], skip_special_tokens=False) for i in th['ids']).strip()
        th['text'] = think_text
        base2 = api(key, '/apply-template', {'messages': [{'role': 'user', 'content': r['prompt']}],
                                             'chat_template_kwargs': {'enable_thinking': False}})['prompt']
        # span: answer conditioned on the kept span (Nemotron often restarts its reasoning after a forced close);
        # direct: the teacher's own thinking-off answer, the span is still stored for the student's think slot.
        prompt2 = base2 if a.answer_mode == 'direct' else answer_prompt(base2, think_text)
        ans, aids, atops = generate(prompt2, a.answer_max + 1)
        eos = eot_id is not None and eot_id in aids
        if eos:
            k = aids.index(eot_id) + 1
            aids, atops = aids[:k], (atops[0][:k], atops[1][:k])
        na = ' '.join(norm(ans))
        bad = any(b in na for b in bans)
        row = {'id': r['id'], 'prompt': r['prompt'], 'think': th, 'answer': ans, 'ids': aids, 'top': atops,
               'answer_mode': a.answer_mode,
               'n': len(aids), 'finish': 'eos' if eos else 'limit'}
        with lock:
            if bad:
                drop.write(json.dumps({'id': r['id'], 'why': 'answer_contains_reference'}) + '\n'); drop.flush()
                st['drop'] += 1
            else:
                out.write(json.dumps(row, ensure_ascii=False) + '\n'); out.flush(); st['think'] += 1
            st['n'] += 1; st['tok'] += len(aids) + len(th['ids'])
            if st['n'] % 20 == 0:
                dt = time.monotonic() - st['t0']
                (a.out / 'progress.json').write_text(json.dumps(
                    {'done': st['n'], 'of': len(todo), 'kept': st['think'], 'dropped': st['drop'], 'tokens': st['tok'],
                     'sec': round(dt), 'items_per_min': round(60 * st['n'] / dt, 2), 'tok_per_s': round(st['tok'] / dt, 1)}))

    try:
        with ThreadPoolExecutor(a.parallel) as ex:
            list(ex.map(work, todo))
    finally:
        p.terminate(); p.wait()
    (a.out / 'DONE').write_text('done\n')


if __name__ == '__main__':
    sys.exit(main())
