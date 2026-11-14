#!/usr/bin/env python3
"""Read GGUF metadata only; never emit templates, tokens, tensors, or text."""
import hashlib, json, struct, sys
from pathlib import Path

FMT = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
WANTED = {'general.architecture','general.name','general.file_type', 'tokenizer.ggml.model', 'tokenizer.ggml.pre', 'tokenizer.ggml.bos_token_id', 'tokenizer.ggml.eos_token_id', 'tokenizer.ggml.eot_token_id', 'tokenizer.ggml.padding_token_id', 'tokenizer.ggml.unknown_token_id', 'tokenizer.ggml.add_bos_token', 'tokenizer.ggml.add_eos_token'}

def read(f, n):
    b=f.read(n)
    if len(b)!=n: raise ValueError('truncated GGUF')
    return b

def number(f, fmt): return struct.unpack('<'+fmt,read(f,struct.calcsize(fmt)))[0]
def string(f, retain=True):
    n=number(f,'Q')
    if n > 64*1024*1024: raise ValueError('oversized string')
    if retain: return read(f,n)
    # Read rather than seek: detect truncation even for skipped data.
    while n:
        k=min(n,1024*1024); read(f,k); n-=k

def value(f, typ, keep):
    if typ in FMT: return number(f,FMT[typ])
    if typ==8: return string(f,keep)
    if typ==9:
        sub=number(f,'I'); count=number(f,'Q')
        if count>10000000 or sub==9: raise ValueError('unsupported array')
        for _ in range(count): value(f,sub,False)
        return None
    raise ValueError('unsupported GGUF type')

def extract(f):
    if read(f,4)!=b'GGUF': raise ValueError('not GGUF')
    version=number(f,'I')
    if version not in (2,3): raise ValueError('unsupported GGUF version')
    tensors=number(f,'Q'); n=number(f,'Q')
    if n>100000: raise ValueError('oversized metadata count')
    metadata={}; seen=set()
    for _ in range(n):
        key=string(f).decode('utf-8'); typ=number(f,'I')
        if key in seen: raise ValueError('duplicate metadata key')
        seen.add(key); keep=key in WANTED or key=='tokenizer.chat_template'
        v=value(f,typ,keep)
        if key=='tokenizer.chat_template':
            if not isinstance(v,bytes): raise ValueError('template not string')
            metadata['tokenizer.chat_template']={'bytes':len(v),'sha256':hashlib.sha256(v).hexdigest()}
        elif key in WANTED:
            if isinstance(v,bytes): v=v.decode('utf-8')
            if v is None: raise ValueError('unexpected array for selected field')
            metadata[key]=v
    return {'schema':'gguf-header-metadata-v1','version':version,'tensor_count':tensors,'metadata_count':n,'metadata':metadata}

if __name__=='__main__':
    if len(sys.argv)!=2: raise SystemExit('usage: gguf_metadata.py MODEL_GGUF')
    with Path(sys.argv[1]).open('rb') as f: print(json.dumps(extract(f),indent=2,sort_keys=True))
