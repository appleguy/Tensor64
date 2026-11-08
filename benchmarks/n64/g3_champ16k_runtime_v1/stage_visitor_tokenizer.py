"""Stage the convention-shell byte-BPE implementation for a SHA-bound 16K tokenizer.

Controller text is ASCII only. The wrapper rejects other input rather than
claiming the historical shell's non-ASCII fallback matches BPE segmentation.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder


def stage(path, expected, out):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('tokenizer SHA-256 mismatch')
    doc = json.loads(data)
    model, pre = doc['model'], doc['pre_tokenizer']
    if (model['type'] != 'BPE' or len(model['vocab']) != 16384 or
        pre != {'type':'ByteLevel','add_prefix_space':False,'trim_offsets':True,'use_regex':True} or
        doc['decoder']['type'] != 'ByteLevel' or doc.get('normalizer') is not None or
        model.get('dropout') is not None or model.get('continuing_subword_prefix') is not None or
        model.get('end_of_word_suffix') is not None or model.get('ignore_merges') is not False):
        raise ValueError('unsupported tokenizer configuration')
    vocab = model['vocab']
    if set(vocab.values()) != set(range(16384)):
        raise ValueError('non-contiguous vocabulary')
    special = {v['content'] for v in doc['added_tokens'] if v['special']}
    decoder = bytelevel_decoder()
    by_id = sorted(vocab, key=vocab.get)
    pool, offsets = bytearray(), [0]
    for token in by_id:
        pool.extend(token.encode() if token in special else bytes(decoder[c] for c in token))
        offsets.append(len(pool))
    byte_ids = [vocab[next(c for c,v in decoder.items() if v==i)] for i in range(256)]
    merges=[]
    for rank, (a,b) in enumerate(model['merges']):
        if rank >= 65536: raise ValueError('merge rank too large')
        merges.append((vocab[a],vocab[b],vocab[a+b],rank))
    if len({(a,b) for a,b,_,_ in merges}) != len(merges):
        raise ValueError('duplicate merge')
    merges.sort()
    header = ['/* Generated from SHA-256 '+expected+'. */', '#include <stdint.h>',
              'static const uint8_t demo_token_pool[]={', ','.join(map(str,pool)), '};',
              'static const uint32_t demo_token_offsets[]={', ','.join(map(str,offsets)), '};',
              'static const uint16_t demo_byte_ids[]={', ','.join(map(str,byte_ids)), '};',
              'static const struct { uint16_t a,b,out,rank; } demo_merges[]={',
              ','.join('{%d,%d,%d,%d}' % x for x in merges), '};']
    out.mkdir(parents=True,exist_ok=True)
    (out/'tokenizer_data.h').write_text('\n'.join(header)+'\n')
    source=(ROOT/'benchmarks/n64/convention_demo_v1/tokenizer.c').read_text()
    if source.count('if(id>=8192) return 0;') != 1:
        raise ValueError('historical tokenizer source drift')
    source=source.replace('if(id>=8192) return 0;', 'if(id>=16384) return 0;')
    source+='''\nunsigned visitor_encode_ascii(const uint8_t *s,size_t n,unsigned *out,unsigned capacity) {
    for(size_t i=0;i<n;i++) if(s[i]>=128 || !s[i]) return 0;
    return demo_tokenize(s,n,out,capacity);
}\n'''
    (out/'visitor_tokenizer.c').write_text(source)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--sha256',required=True)
    a=p.parse_args(); stage(a.tokenizer,a.sha256,a.output)
if __name__=='__main__': main()
