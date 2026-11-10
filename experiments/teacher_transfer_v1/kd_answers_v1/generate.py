#!/usr/bin/env python3
"""Generate unreviewed answer-only teacher shards; never launches a server."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

from answer_tokens import extract, InvalidCompletion
from candidates import candidates
from storage import _atomic, _json_bytes, commit, committed

ROOT = '/Volumes/NVM/Tensor64-Private/working/qa-pilot'
OUT = '/Volumes/NVM/Tensor64-Private/working/kd-teacher-answers-v1'
URL = 'http://127.0.0.1:19361'
MODEL_SHA = 'c7be5d2ca9700a0e02de1a6707bbcdda3b38b7721caef7ac05bf9dda158aa270'
PARAMS = {'n_predict': 2048, 'n_probs': 32, 'post_sampling_probs': False,
          'return_tokens': True, 'temperature': 0.6, 'top_p': 0.95,
          'top_k': 40, 'min_p': 0.0, 'seed': 42, 'stream': False}
SYSTEM = ('Use the reference quotes only as context for answering the question. Think privately first, '
          'then give a short final answer in plain language, 1–3 sentences, without mentioning sources. '
          'Do not invent facts when the quotes do not support an answer.')


def sha(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data=data, headers={'Content-Type': 'application/json'})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 30))


def job(candidate, spool):
    key = sha(candidate['candidate_id'])
    path = spool / (key + '.json')
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8')), False
    evidence = candidate.get('evidence', [])
    conditioning = '\n'.join(str(item['quote']) for item in evidence)
    question = candidate['messages'][0]['content']
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content':
                 'Reference quotes:\n' + conditioning + '\n\nQuestion: ' + question}]
    prompt = request('/apply-template', {'messages': messages, 'chat_template_kwargs': {'enable_thinking': True}})['prompt']
    if '<think>' not in prompt:
        raise RuntimeError('template did not enable thinking')
    started = time.monotonic()
    result = request('/completion', dict(PARAMS, prompt=prompt))
    record = {'candidate': candidate, 'conditioning_sha256': sha(conditioning),
              'rendered_prompt_sha256': sha(prompt), 'response': result,
              'elapsed_s': time.monotonic() - started}
    _atomic(path, lambda f: f.write(_json_bytes(record)))
    return record, True


def refresh(path, data):
    # Archive old text metadata before replacement.
    if path.exists():
        old = path.read_bytes()
        backup = path.with_name(path.name + '.archive-' + hashlib.sha256(old).hexdigest()[:12])
        if not backup.exists():
            _atomic(backup, lambda f: f.write(old))
    temp = path.with_name('.' + path.name + '.new')
    with temp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=OUT)
    p.add_argument('--root', default=ROOT)
    p.add_argument('--limit', type=int, default=0, help='limit newly attempted questions, e.g. 20 for smoke')
    args = p.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    spool = root / 'finished-responses'
    spool.mkdir(exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        props = request('/props')
        if 'b12086' not in props.get('build_info', '') or 'IQ4_XS' not in props.get('model_path', ''):
            raise RuntimeError('unexpected teacher server identity')
        all_candidates = list(candidates(args.root))
        done = committed(root)
        drops = {}
        for path in root.glob('drop-*.json'):
            x = json.loads(path.read_text(encoding='utf-8'))
            drops[x['candidate_id']] = x['reason']
        pending = [c for c in all_candidates if c['candidate_id'] not in done and c['candidate_id'] not in drops]
        if args.limit:
            pending = pending[:args.limit]
        indices = [int(m.group(1)) for f in root.iterdir() if (m := re.fullmatch(r'(?:rows|topk|thinking)-(\d+)\.(?:jsonl|npz)', f.name))]
        index = max(indices, default=-1) + 1
        started = time.monotonic()
        generated = 0
        new_requests = 0
        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(job, c, spool): c for c in pending}
            for future in concurrent.futures.as_completed(futures):
                c = futures[future]
                try:
                    item, fresh = future.result()
                    new_requests += int(fresh)
                    r = item['response']
                    try:
                        parsed = extract(r)
                    except InvalidCompletion as exc:
                        if r.get('stop_type') != 'limit' or '</think>' in r.get('content', ''):
                            raise
                        reason = 'length_cap_without_final_answer'
                        _atomic(root / ('drop-' + sha(c['candidate_id']) + '.json'), lambda f: f.write(_json_bytes({'candidate_id': c['candidate_id'], 'reason': reason})))
                        drops[c['candidate_id']] = reason
                        continue
                    row = {'candidate_id': c['candidate_id'], 'source_ids': c.get('source_ids', []),
                           'question': c['messages'][0]['content'], 'teacher_answer': parsed['answer'],
                           'thinking_tokens': parsed['thinking_tokens'], 'thinking_sha256': sha(parsed['thinking']),
                           'finish_reason': r.get('stop_type'), 'answer_token_ids': parsed['answer_token_ids'],
                           'conditioning_sha256': item['conditioning_sha256'], 'rendered_prompt_sha256': item['rendered_prompt_sha256'],
                           'sampling': PARAMS, 'model_sha256_expected': MODEL_SHA, 'server_build': props['build_info'],
                           'timings': r.get('timings', {}), 'elapsed_s': item['elapsed_s']}
                    commit(root, index, row, parsed['thinking'], parsed['topk'])
                    done[c['candidate_id']] = row
                    index += 1
                    generated += 1
                except Exception as exc:
                    errors.append(f'{c["candidate_id"]}: {exc}')
        elapsed = time.monotonic() - started
        reasons = {r: list(drops.values()).count(r) for r in set(drops.values())}
        tokens = sum(row.get('timings', {}).get('predicted_n', 0) for row in done.values())
        server_s = sum(row.get('timings', {}).get('predicted_ms', 0) for row in done.values()) / 1000
        rate = new_requests * 3600 / elapsed if new_requests and elapsed else None
        manifest = {'accepted_for_training': False, 'review_status': 'unreviewed', 'candidate_count': len(all_candidates),
                    'rows': len(done), 'dropped': reasons, 'model_sha256_expected_unverified': MODEL_SHA,
                    'server_props': props, 'latest_run_seconds': elapsed, 'latest_run_rows': generated, 'latest_run_new_requests': new_requests,
                    'rows_per_hour': rate, 'server_generation_tokens_per_s': tokens / server_s if server_s else None,
                    'projected_remaining_hours': max(0, len(all_candidates) - len(done) - len(drops)) / rate if rate else None,
                    'errors': errors}
        refresh(root / 'MANIFEST.json', _json_bytes(manifest))
        note = ('Unreviewed teacher-answer KD; accepted_for_training=false. Do not train on this data.\n'
                'Resume: run.sh; use run.sh --limit 20 for a bounded smoke. Finished raw responses are retained separately.\n'
                f'Rows/hour: {rate}; server generation tokens/s: {manifest["server_generation_tokens_per_s"]}; '
                f'projected remaining hours: {manifest["projected_remaining_hours"]}.\n')
        refresh(root / 'NOTE.md', note.encode())
        if errors:
            raise RuntimeError('\n'.join(errors[:10]))


if __name__ == '__main__':
    main()
