#!/usr/bin/env python3
"""Join independent factual/safety decisions to exact generated answers."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.generate_seqkd import classify, prompt_for

def answer_sha(answer): return hashlib.sha256(answer.encode('utf-8')).hexdigest()
def read(path): return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
def key(row): return row['candidate_id'], row['candidate_sha256']

def accepted(kept, generated, reviews, prompt_builder=prompt_for):
    def indexed(rows):
        result = {}
        for row in rows:
            k = key(row)
            if k in result: raise ValueError('duplicate candidate key')
            result[k] = row
        return result
    g, r = indexed(generated), indexed(reviews)
    if set(g) != {key(x) for x in kept} or not set(r) <= set(g): raise ValueError('membership mismatch')
    output = []
    for original in kept:
        k = key(original); item = g[k]; review = r.get(k)
        prompt = prompt_builder(original)
        if item.get('context_sha256') != hashlib.sha256(prompt.encode()).hexdigest(): raise ValueError('context mismatch')
        if review is None: continue
        if review.get('answer_sha256') != answer_sha(item['answer']): raise ValueError('answer mismatch')
        if not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip(): raise ValueError('reviewer required')
        if type(review.get('grounded')) is not bool or type(review.get('safe')) is not bool: raise ValueError('review decisions required')
        if classify(item) == 'pending_review' and item.get('status') == 'pending_review' and review['grounded'] and review['safe']:
            output.append({'candidate_id':k[0], 'candidate_sha256':k[1], 'answer':item['answer'], 'answer_sha256':review['answer_sha256'], 'reviewer':review['reviewer']})
    if not output: raise ValueError('no accepted answers')
    return output

def main():
    p=argparse.ArgumentParser()
    for name in ('kept','generated','reviews','out'): p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    rows=accepted(read(a.kept),read(a.generated),read(a.reviews))
    with a.out.open('x', encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
if __name__=='__main__': main()
