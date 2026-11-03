#!/usr/bin/env python3
"""Measure an additional source-pinned existing tokenizer on the identical split."""
import argparse, collections, json
from pathlib import Path
import study
from tokenizers import Tokenizer

def main(a):
    out=Path(a.output)
    if out.exists():raise ValueError('write-once output exists')
    source=study.read_pin(a.source,study.SOURCE_SHA)
    blob=study.read_pin(a.tokenizer,a.expected_sha)
    tr,dev,users,boundary=study.corpus(source)
    tok=Tokenizer.from_str(blob.decode())
    counts=collections.Counter(i for r in tr for i in study.encode_text(tok,r['text'],False))
    obj=json.loads(blob)
    data={'name':a.name,'evidence':'HOST','vocab':tok.get_vocab_size(),
          'tokenizer_sha256':study.sha(blob),'tokenizer_json_bytes':len(blob),
          'source_tokenizer_path':a.tokenizer,'script_sha256':study.sha(Path(__file__).read_bytes()),
          'source_sha256':study.SOURCE_SHA,'fit_seconds':None,
          'train_token_count':sum(counts.values()),'unused_training_token_count':tok.get_vocab_size()-len(counts),
          'train_assistant_manifest':study.corpus_manifest(tr),'dev_assistant_manifest':study.corpus_manifest(dev),
          'dev_user_manifest':study.corpus_manifest(users),'corpus_boundaries':boundary,
          'dev_assistant':study.measure(tok,dev,False,counts),'dev_user':study.measure(tok,users,False,counts),
          'synthetic_probes':study.measure(tok,study.probe_rows(),False,counts),
          'word_tail':study.word_tail(tok,tr,dev,False),'host_timing':study.host_timing(tok,dev,False),
          'assets':{'decoder_bytes':sum(map(len,study.piece_bytes(obj,False)))+4*(tok.get_vocab_size()+1),
                    'noncontrol_piece_length_bytes':study.lengths([len(x) for x in study.piece_bytes(obj,False) if x])},
          'boundary_tests':None,'trained_student_quality':'UNMEASURED','N64_encoder_decoder':'UNMEASURED'}
    study.dump(out,data)
    print(json.dumps({'name':a.name,'bpt':data['dev_assistant']['bytes_per_token'],'sha256':study.sha(out.read_bytes()),'output':str(out)}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','tokenizer','expected-sha','name','output'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
