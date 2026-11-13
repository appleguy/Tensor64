#!/usr/bin/env python3
"""Read private JSONL locally; emit only aggregate counts and SHA-256, never text/IDs."""
import collections, hashlib, json, re, sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def rows(path, key):
    result = {}
    with path.open(encoding='utf8') as f:
        for line in f:
            r = json.loads(line); k = r[key]
            if not isinstance(k, str) or not k or k in result:
                raise ValueError('missing or duplicate identity in ' + path.name)
            result[k] = r
    return result


def require(ok, msg):
    if not ok: raise ValueError(msg)


def audit(root, tokenizer, mix_path=None):
    from tokenizers import Tokenizer
    names = {'admitted':'admitted.jsonl','request':'seqkd_inputs.jsonl', 'qwen':'seqkd-qwen.jsonl', 'nemo':'seqkd-nemo.jsonl', 'train_qwen':'sq-qwen.jsonl', 'train_nemo':'sq-nemo.jsonl', 'train_ce':'sq-ce.jsonl', 'replay':'s4_replay3k.jsonl'}
    d = {k:rows(root / p, 'id' if k in ('request','qwen','nemo') else 'record_id') for k,p in names.items()}
    require(set(d['request']) == set(d['admitted']), 'request/admitted mismatch')
    for arm in ('qwen','nemo'):
        require(set(d[arm]) == set(d['request']), arm + ' output coverage mismatch')
    for i,r in d['request'].items():
        a = d['admitted'][i]
        require(r['question'] == a['turns'][0][1] and r['reviewed_answer'] == a['turns'][-1][1], 'request source mismatch')
        require([m['role'] for m in r['messages']] == ['system','user'] and r['messages'][1]['content'] == r['question'], 'request role mismatch')
    tok = Tokenizer.from_file(str(tokenizer))
    def valid(g):
        t = g['answer'].strip()
        return bool(g['finish'] == 'stop' and t and t.isascii() and len(t.split()) <= 75 and len(tok.encode(t).ids) <= 96 and '<think' not in t and not re.search(r'(^|\n)\s*([-*#]|\d+\.)\s',t) and '**' not in t)
    common = {i for i in d['admitted'] if all(valid(d[a][i]) for a in ('qwen','nemo'))}
    for arm in ('qwen','nemo','ce'):
        data=d['train_'+arm]; require(set(data)==common, arm+' training identity/filter mismatch')
        for i,r in data.items():
            expect = json.loads(json.dumps(d['admitted'][i]))
            if arm != 'ce': expect['turns'][-1][1] = d[arm][i]['answer'].strip()
            require(r == expect, arm+' training content mismatch')
    require(not (common & set(d['replay'])), 'replay/training ID overlap')
    result={'schema':'teacher-lineage-audit-v1','sources':{k:{'file':v,'sha256':sha(root/v),'rows':len(d[k])} for k,v in names.items()},'student_tokenizer_sha256':sha(tokenizer),'common_valid':len(common),'replay_id_overlap':0,'arms':{}}
    for arm in ('qwen','nemo'):
        result['arms'][arm]={'valid':sum(valid(x) for x in d[arm].values()),'finish':dict(sorted(collections.Counter(x['finish'] for x in d[arm].values()).items())), 'output_tokens_total':sum(x['n_tokens'] for x in d[arm].values()),'selected_output_tokens_total':sum(d[arm][i]['n_tokens'] for i in common)}
    if mix_path is not None:
        mix = rows(mix_path, 'record_id')
        require(set(mix) == common, 'mix identity mismatch')
        counts = collections.Counter()
        for i, r in mix.items():
            matches = [arm for arm in ('qwen','nemo','ce') if r == d['train_'+arm][i]]
            require(matches, 'mix target/source mismatch')
            counts['+'.join(matches)] += 1
        result['mix'] = {'sha256':sha(mix_path), 'rows':len(mix), 'full_record_matches':dict(sorted(counts.items()))}
    result['unknown']=['teacher_model_revision_and_weight_sha256','teacher_template_bytes_and_eos_ids','request_generator_execution_pin_and_retry_history','semantic_and_pretraining_exposure']
    return result

if __name__ == '__main__':
    if len(sys.argv) not in (3,4): raise SystemExit('usage: audit.py PRIVATE_ROOT TOKENIZER [SQ_MIX]')
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)==4 else None),indent=2,sort_keys=True))
