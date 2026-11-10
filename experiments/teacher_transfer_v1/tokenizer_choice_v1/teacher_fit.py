#!/usr/bin/env python3
"""Fit and compare teacher-specific English subsets on the same private texts (CPU)."""
import bisect, hashlib, json, random, sys
from pathlib import Path
from tokenizers import Tokenizer
from choice import build, byte_alphabet

P=Path('/Volumes/NVM/Tensor64-Private/working')
D=P/'training_panel/distillation_tokenizer_20261022'
H=D/'teacher_landscape_20261023/downloads'
PATHS={'Nemotron':P/'teacher_instruction_transfer_20261101/nemotron-post/tokenizer.json',
       'Qwen3.6':H/'qwen3.6-35B-A3B/tokenizer.json',
       'LFM2.5':P/'teacher_instruction_transfer_20261101/lfm-post/tokenizer.json',
       'Granite':H/'granite-4.1-8b-base/tokenizer.json'}
EXPECTED={'Nemotron':'623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7','Qwen3.6':'5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42','LFM2.5':'695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41'}
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else P/'tokenizer_teacher_fit_v1'
INV={v:k for k,v in byte_alphabet().items()}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pieces(tok,text):
    e=tok.encode(text,add_special_tokens=False)
    raw=[bytes(INV[c] for c in t) for t in e.tokens]
    if b''.join(raw)!=text.encode(): raise ValueError('teacher/student altered text')
    ends=[]; n=0
    for x in raw: n+=len(x); ends.append(n)
    return ends

def main():
    corpus=D/'common_train.jsonl'; kept=P/'tokenizer_control_v1/ce-kept-v2/kept.jsonl'
    ascii_texts=[x['text'] for l in corpus.open() if (x:=json.loads(l))['text'].isascii()]
    answers=[json.loads(l)['messages'][-1]['content'] for l in kept.open()]
    assert len(ascii_texts)==713 and len(answers)==2133
    texts=ascii_texts+answers
    OUT.mkdir(exist_ok=False)
    result={'corpus_sha256':sha(corpus),'kept_sha256':sha(kept),'counts':[713,2133],'fit_and_eval_same_text':True,'teachers':{}}
    for name,path in PATHS.items():
        if not path.exists(): continue
        digest=sha(path)
        if name in EXPECTED: assert digest==EXPECTED[name],(name,digest)
        teacher=Tokenizer.from_file(str(path)); teacher.encode_special_tokens=True
        stats={}; doc=build(path,texts,16384,stats)
        student=Tokenizer.from_str(json.dumps(doc,ensure_ascii=False));student.encode_special_tokens=True
        records=[]
        for text in texts:
            te=pieces(teacher,text);se=pieces(student,text)
            ends=set(te); starts={0,*te[:-1]}
            records.append([sum(x in ends for x in se),len(se),sum(start in starts and end <= te[bisect.bisect_right(te,start)] for start,end in zip([0,*se[:-1]],se)),len(text.encode())])
        data={'source_sha256':digest,'selection':stats,'records':records}
        result['teachers'][name]=data
        print(name,stats,flush=True)
        (OUT/(name+'.tokenizer.json')).write_text(json.dumps(doc,ensure_ascii=False))
    random.seed(42)
    ref=result['teachers']['Nemotron']['records']
    groups={'combined':(0,len(texts)), 'ascii':(0,713), 'answers':(713,len(texts))}
    for group,(lo,hi) in groups.items():
        indices=[[random.randrange(lo,hi) for _ in range(hi-lo)] for _ in range(2000)]
        for name,d in result['teachers'].items():
            r=d['records']; totals=[sum(x[i] for x in r[lo:hi]) for i in range(4)]
            diffs=[]
            for idx in indices:
                a=sum(r[i][0] for i in idx)/sum(r[i][1] for i in idx)
                b=sum(ref[i][0] for i in idx)/sum(ref[i][1] for i in idx)
                diffs.append(a-b)
            diffs.sort();d.setdefault('summary',{})[group]={'coverage':totals[0]/totals[1], 'conditional':totals[2]/totals[1], 'bytes_per_token':totals[3]/totals[1], 'delta_vs_nemotron_ci95':[diffs[50],diffs[1949]]}
    for d in result['teachers'].values(): del d['records']
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
