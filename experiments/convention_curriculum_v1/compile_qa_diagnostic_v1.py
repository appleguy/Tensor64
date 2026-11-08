"""Compile T-39 pending pairs for token accounting only, never for training.

Input is the existing pending-cross-family-review packet. No review or admission
is inferred; output deliberately cannot be mistaken for a training manifest.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from experiments.g2b_sft_design.templates import EOS, IGNORE, chat, load_tokenizer, text_ids

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / 'experiments/g2b_tokenizer/p1_v1/tokenizer.json'
REGISTRY = ROOT / 'experiments/convention_curriculum_v1/contract_v1/SOURCE_FAMILY_REGISTRY_v1.json'
TOKENIZER_SHA = '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c'
PRIVATE = Path('/Volumes/NVM/Tensor64-Private').resolve()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compile_pairs(items, registry, tok):
    families = {}
    for family in registry['families']:
        for sid in family['source_ids']:
            families.setdefault(sid, []).append(family)
    result, seen = [], set()
    for item in items:
        source, pair = item['source'], item['pair']
        sid = source['source_id']
        if item['id'] in seen:
            raise ValueError('duplicate pair id')
        seen.add(item['id'])
        matches = [f for f in families.get(sid, []) if f['role'] == 'train' and
                   f['credit_state'] == 'credited' and f['rights_class'] == source['rights_class']]
        if (len(matches) != 1 or source['role'] != 'train' or
                source['approved_for_training'] is not True or source['fixture_only'] is not False or
                sha(source['text'].encode()) != source['source_sha256'] or pair['source_id'] != sid):
            raise ValueError('source is not a credited, rights-matched TRAIN source')
        # Go's encoding/json hashes the ordered pair with HTML escaping.
        encoded = json.dumps(pair, ensure_ascii=False, separators=(',', ':')).replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e').encode()
        if sha(encoded) != item['answer_sha256']:
            raise ValueError('pair hash mismatch')
        question = item['question']
        if not isinstance(question, str) or not question.strip():
            raise ValueError('missing question')
        for voice in ('neutral', 'ultra'):
            answer = pair[voice]
            if not isinstance(answer, str) or not answer.endswith(' <EOS>') or '<EOS>' in answer[:-6]:
                raise ValueError('invalid provisional answer boundary')
            answer = answer[:-6]
            if not answer.strip():
                raise ValueError('empty answer')
            x, y = chat(tok, [('user', question), ('assistant', answer)], max_tokens=256)
            count = len(text_ids(tok, answer))
            if y[-1] != EOS or sum(v != IGNORE for v in y) != count + 1:
                raise ValueError('assistant mask alignment failed')
            result.append({'id': item['id'] + '-' + voice, 'pair_id': item['id'],
                           'voice': voice, 'source_id': sid, 'source_group': source['source_group'],
                           'fact_cluster': source['fact_cluster'], 'source_sha256': source['source_sha256'],
                           'family_id': matches[0]['family_id'], 'rights_class': source['rights_class'],
                           'answer_sha256': item['answer_sha256'], 'author': item['author'],
                           'input_ids': x, 'labels': y, 'assistant_tokens': count,
                           'supervised_tokens': count + 1, 'native_positions': len(x)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pending', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE:
        raise ValueError('output must be under Tensor64-Private')
    if sha(TOKENIZER.read_bytes()) != TOKENIZER_SHA:
        raise ValueError('student tokenizer SHA mismatch')
    pending = args.pending.read_bytes()
    rows = compile_pairs(json.loads(pending), json.loads(REGISTRY.read_bytes()), load_tokenizer(TOKENIZER))
    artifact = {'schema': 't64-qa-native-diagnostic-v1', 'status': 'UNREVIEWED_NOT_FOR_TRAINING',
                'accepted_for_training': False, 'tokenizer_sha256': TOKENIZER_SHA,
                'pending_sha256': sha(pending), 'registry_sha256': sha(REGISTRY.read_bytes()),
                'pairs': len(rows) // 2, 'records': len(rows),
                'supervised_tokens': sum(r['supervised_tokens'] for r in rows), 'rows': rows}
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w', encoding='utf-8') as f:
        json.dump(artifact, f, ensure_ascii=False, separators=(',', ':'))
        f.write('\n')
    print(json.dumps({k: artifact[k] for k in ('status', 'pairs', 'records', 'supervised_tokens')}))


if __name__ == '__main__':
    main()
