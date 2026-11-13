#!/usr/bin/env python3
"""Conditional CPU reconstruction; private records never leave the input host."""
import ast, collections, hashlib, json, random, sys
from pathlib import Path

PINS = {
 'sft_open.py':'2748eae51f746df6cee0c7ba53bdc1db0907ad9c2e4a0751f082bc8e82ed10ac',
 'templates.py':'b1ad98cccf0972f399057b4b620d845ed8eef843bccceb44fb0e38358d7bd3ae',
 'tokenizer.json':'21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c',
 'sq-ce.jsonl':'a8a08319bc0d9daa1b9d3fd83764a482d5abf07ceeefac3afa28cc0eff8cd9be',
 'sq-qwen.jsonl':'4c8ccd6f489f05945737861af3a8539f858678f7c5a180f6af7ae8fbe64cf798',
 'sq-nemo.jsonl':'5bad14756bcac7729bf20e14b436f337e8e4af587122daa367300035cedbaed8',
 'sq-mix.jsonl':'5d7bcc9585eb08fd5f916e75452646f9d006d73fafe1a7713bfb87a70202ebf2',
 's4_replay3k.jsonl':'539fec9d1388dc571a841cb845a5b1d63b651516de9e73fcd1ed21d65ae4d5b9',
 'runitem.sh':'3684a2c8bae0dca8890af2b5f27dd82cb5b35426da12b11aaa914f32ef6e503a',
}
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def check_pin(path):
    if digest(path) != PINS[path.name]: raise ValueError('wrong pin: '+path.name)
def extract(path, names, env):
    check_pin(path)
    tree=ast.parse(path.read_text()); nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names): raise ValueError('missing pure function')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return env

def read(path):
    check_pin(path); rows=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    ids=[r['record_id'] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('duplicate record IDs')
    return rows

def classify(row, alternatives):
    matches=[name for name in ('ce','qwen','nemo') if alternatives[name].get(row['record_id']) == row]
    if not matches: raise ValueError('unmatched full record')
    return '+'.join(matches)

def order_hash(rows):
    return hashlib.sha256(json.dumps([r['id'] for r in rows],ensure_ascii=True,separators=(',',':')).encode()).hexdigest()

def summary(rows):
    ids=collections.Counter(r['id'] for r in rows); groups=collections.defaultdict(list)
    for r in rows: groups[r['source']].append(r)
    return {'records':len(rows),'unique_ids':len(ids),'multiplicity':dict(sorted(collections.Counter(ids.values()).items())),
            'labels':sum(r['labels'] for r in rows),'input_tokens_unpadded':sum(r['tokens'] for r in rows),
            'sources':{k:{'records':len(v),'labels':sum(x['labels'] for x in v),'input_tokens_unpadded':sum(x['tokens'] for x in v)} for k,v in sorted(groups.items())}}

def run(root, tokpath, mixpath, runner):
    import tokenizers
    from tokenizers import Tokenizer
    if sys.version.split()[0] != '3.12.3' or tokenizers.__version__ != '0.20.3': raise ValueError('wrong reconstruction runtime')
    source=root/'code/experiments/g2b_sft_design'; paths=[source/'sft_open.py',source/'templates.py',tokpath,runner]
    for p in paths: check_pin(p)
    env={'__builtins__':__builtins__,'hashlib':hashlib,'json':json,'Path':Path,'SEQ':256,'PAD':3,'IGNORE':-100}
    env.update(dict(zip(('BOS','EOS','EOT','PAD','SYSTEM','USER','ASSISTANT','THINK_START','THINK_END'),range(9))))
    env['NAMES']=('bos','eos','eot','pad','system','user','assistant','think_start','think_end'); env['Tokenizer']=Tokenizer
    extract(source/'templates.py',('load_tokenizer','text_ids','chat'),env)
    extract(source/'sft_open.py',('sha16','load_windows','split','batches'),env)
    tok=env['load_tokenizer'](tokpath)
    records={name:read(root/('sq-'+name+'.jsonl')) for name in ('ce','qwen','nemo')}
    mix=read(mixpath); replay=read(root/'s4_replay3k.jsonl')
    alternatives={k:{x['record_id']:x for x in v} for k,v in records.items()}
    if any(set(alternatives[k])!=set(alternatives['ce']) for k in ('qwen','nemo')) or set(x['record_id'] for x in mix)!=set(alternatives['ce']): raise ValueError('identity mismatch')
    if set(x['record_id'] for x in replay)&set(alternatives['ce']): raise ValueError('replay overlap')
    result={'schema':'conditional-exposure-v1','pins':PINS,'python':sys.version.split()[0], 'tokenizers':tokenizers.__version__, 'arms':{},'paired':{},'execution_authentication':'none: hypothetical seed, current pinned files and current runtime, not a run receipt'}
    for arm,path,raw in [('sqce',root/'sq-ce.jsonl',records['ce']),('sqmix',mixpath,mix)]:
        ws=env['load_windows'](path,tok); extra=env['load_windows'](root/'s4_replay3k.jsonl',tok)
        categories={r['record_id']:('ce' if arm=='sqce' else classify(r,alternatives)) for r in raw}
        for w in ws: w['source']=categories[w['id']]
        for w in extra: w['source']='replay'
        train,val=env['split'](ws,.05); train+=extra
        if set(w['group'] for w in val)&set(w['group'] for w in train): raise ValueError('holdout group overlaps training, including replay')
        if len(ws)!=1593 or len(val)!=99 or len(train)!=4494: raise ValueError('unexpected split')
        entry={'nominal':summary(train),'holdout':summary(val),'holdout_training_group_overlap':0,'holdout_training_id_overlap':len(set(w['id'] for w in val)&set(w['id'] for w in train)), 'seeds':{}}
        if entry['holdout_training_id_overlap']: raise ValueError('holdout ID overlaps training')
        if entry['nominal']['labels'] != {'sqce':383879,'sqmix':381828}[arm]: raise ValueError('log labels mismatch')
        for seed in (15,16,17,18):
            rng=random.Random(seed); batches=list(env['batches'](train,32,rng)); presented=[x for b in batches for x in b]
            # Reproduce the complete shuffle to recover its tail, and independently compare trainer batches.
            order=list(train); random.Random(seed).shuffle(order)
            if order[:len(presented)]!=presented: raise ValueError('batch order mismatch')
            tail=order[len(presented):]
            entry['seeds'][str(seed)]={'presented':summary(presented),'omitted':summary(tail),'presented_order_sha256':order_hash(presented),'omitted_order_sha256':order_hash(tail)}
        result['arms'][arm]=entry
    for seed in ('15','16','17','18'):
        a=result['arms']['sqce']['seeds'][seed]; b=result['arms']['sqmix']['seeds'][seed]
        result['paired'][seed]={'same_presented_order':a['presented_order_sha256']==b['presented_order_sha256'],'same_omitted_order':a['omitted_order_sha256']==b['omitted_order_sha256']}
    return result

if __name__=='__main__':
    if len(sys.argv)!=5: raise SystemExit('usage: audit.py ROOT TOKENIZER MIX RUNITEM')
    print(json.dumps(run(*(Path(x) for x in sys.argv[1:])),indent=2,sort_keys=True))
