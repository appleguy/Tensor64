#!/usr/bin/env python3
"""t-train.5.2 (sequential: one heavy model at a time per host): logit drift of the 4-bit teacher (IQ4_XS) from a higher-precision reference (Q8_0), full 131072-token heads.

Two llama-servers (reference, quant) score the same answer-prefix contexts (token ids rendered once by the quant server, thinking off).
Per head: top-1 agreement, top-5 set overlap, KL(ref||quant) over the full vocabulary, mass check. Output JSON summary + per-head jsonl.
  nemotron_quant_drift.py --ref-model Q8.gguf --quant-model IQ4.gguf --input convs.jsonl --student-tokenizer T --out DIR [--convs 40]
"""
import argparse, json, math, os, secrets, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemotron_fullhead_bench import WIDTH, EOT, token_boundary, answer_prefixes


def api(port, key, path, body=None, timeout=300):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = Request(f'http://127.0.0.1:{port}{path}', data=data, headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start(model, port, key, out, runtime):
    cmd = [runtime, '--model', str(model), '--host', '127.0.0.1', '--port', str(port), '--api-key-file', str(out / 'key.txt'), '--no-webui', '--n-gpu-layers', '99',
           '--ctx-size', '512', '--parallel', '1', '--batch-size', '128', '--ubatch-size', '128', '--jinja']
    p = subprocess.Popen(cmd, stdout=(out / f'server{port}.out').open('wb'), stderr=(out / f'server{port}.err').open('wb'), stdin=subprocess.DEVNULL)
    t = time.monotonic()
    while True:
        if p.poll() is not None:
            raise RuntimeError('server exited %s' % p.returncode)
        if time.monotonic() - t > 600:
            raise TimeoutError('startup')
        try:
            if api(port, key, '/health', timeout=3).get('status') == 'ok':
                return p
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)


def head(port, key, prefix):
    r = api(port, key, '/completion', {'prompt': prefix, 'n_predict': 1, 'n_probs': WIDTH, 'temperature': -1.0, 'samplers': ['temperature'], 'top_k': 0,
                                         'top_p': 1.0, 'min_p': 0.0, 'post_sampling_probs': False, 'cache_prompt': True, 'stream': False})
    top = (r.get('completion_probabilities') or r.get('probs'))[0].get('top_logprobs') or (r.get('probs'))[0].get('top_probs')
    return {i['id']: (i['logprob'] if i.get('logprob') is not None else -math.inf) for i in top}


def compare(a, b):
    ia = sorted(a, key=a.get, reverse=True); ib = sorted(b, key=b.get, reverse=True)
    kl = sum(math.exp(lp) * (lp - b.get(i, -math.inf)) for i, lp in a.items() if lp > -math.inf and b.get(i, -math.inf) > -math.inf)
    return {'top1': ia[0] == ib[0], 'top5_overlap': len(set(ia[:5]) & set(ib[:5])) / 5, 'kl_ref_quant': kl,
            'mass_ref': math.fsum(math.exp(v) for v in a.values()), 'mass_quant': math.fsum(math.exp(v) for v in b.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref-model', required=True); p.add_argument('--quant-model', required=True)
    p.add_argument('--input', required=True, type=Path); p.add_argument('--student-tokenizer', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path); p.add_argument('--convs', type=int, default=40)
    p.add_argument('--runtime', default='llama-server')
    a = p.parse_args()
    from tokenizers import Tokenizer
    student = Tokenizer.from_file(str(a.student_tokenizer))
    a.out.mkdir(parents=True, exist_ok=False)
    key = secrets.token_urlsafe(24); procs = []
    kf = a.out / 'key.txt'; kf.write_text(key + '\n'); os.chmod(kf, 0o600)
    import numpy as np
    try:
        # phase 1: reference alone; render contexts once, save full heads to disk, stop it
        ref = start(a.ref_model, 19681, key, a.out, a.runtime); procs = [ref]
        ctx = []; n = 0
        with a.input.open() as inp:
            for line in inp:
                if n >= a.convs:
                    break
                row = json.loads(line); m = row['messages']
                if sum(len(student.encode(x['content'], add_special_tokens=False).ids) for x in m) + 4 > 256:
                    continue
                opts = {'chat_template_kwargs': {'enable_thinking': False}}
                full = api(19681, key, '/apply-template', dict(opts, messages=m))['prompt']
                ac = full.rfind(m[1]['content'])
                if ac < 0:
                    continue
                tok = lambda s_: api(19681, key, '/tokenize', {'content': s_, 'parse_special': True, 'add_special': False})['tokens']
                ids = tok(full); pre = tok(full[:ac])
                if not ids or ids[-1] != EOT:
                    ids.append(EOT)
                try:
                    pf = answer_prefixes(ids, token_boundary(pre, ids))
                except ValueError:
                    continue
                n += 1
                ctx += [(n, k, k == len(pf) - 1, prefix) for k, prefix in enumerate(pf)]
        refs = np.full((len(ctx), WIDTH), -np.inf, dtype=np.float16)
        for j, (_, _, _, prefix) in enumerate(ctx):
            for i, lp in head(19681, key, prefix).items():
                refs[j, i] = lp
            if j % 200 == 0:
                print('ref', j, len(ctx), flush=True)
        np.save(a.out / 'ref_heads.npy', refs)
        ref.terminate(); ref.wait(); procs = []
        # phase 2: quant alone, compare against the saved reference
        procs = [start(a.quant_model, 19682, key, a.out, a.runtime)]
        rows = []
        with (a.out / 'heads.jsonl').open('w') as hf:
            for j, (conv, k, eos, prefix) in enumerate(ctx):
                r = compare({i: float(v) for i, v in enumerate(refs[j]) if v > -np.inf}, head(19682, key, prefix))
                r.update(conv=conv, pos=k, eos=eos); rows.append(r); hf.write(json.dumps(r) + '\n')
        n = len(set(c[0] for c in ctx))
        def avg(k, sel=lambda r: True):
            v = [float(r[k]) for r in rows if sel(r)]; return sum(v) / len(v) if v else None
        s = {'heads': len(rows), 'convs': n, 'top1_agree': avg('top1'), 'top5_overlap_mean': avg('top5_overlap'), 'kl_mean_nats': avg('kl_ref_quant'),
             'kl_max_nats': max(r['kl_ref_quant'] for r in rows), 'eos_top1_agree': avg('top1', lambda r: r['eos']), 'mass_quant_min': min(r['mass_quant'] for r in rows),
             'ref': Path(a.ref_model).name, 'quant': Path(a.quant_model).name}
        (a.out / 'summary.json').write_text(json.dumps(s, indent=2)); print(json.dumps(s))
    finally:
        for q in procs:
            q.terminate()


if __name__ == '__main__':
    main()
