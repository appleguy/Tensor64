"""Verify a traced physical visitor against the bound host tokenizer."""
import argparse
import json
import re
from pathlib import Path
from tokenizers import Tokenizer
from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    parser.add_argument('tokenizer',type=Path)
    parser.add_argument('prompt')
    args=parser.parse_args()
    text=args.log.read_text()
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    doc=json.loads(args.tokenizer.read_text())
    specials={x['id'] for x in doc['added_tokens'] if x['special']}
    encoded=re.findall(r'VISITOR,TOK_ENCODE_ID,index=(\d+),id=(\d+)',text)
    assert encoded and [int(i) for i,_ in encoded]==list(range(len(encoded)))
    assert [int(i) for _,i in encoded]==tokenizer.encode(args.prompt,add_special_tokens=False).ids
    encode=re.findall(r'VISITOR,TOK_ENCODE,bytes=(\d+),ids=(\d+),pi_ticks=(\d+),pi_reads=(\d+),pi_bytes=(\d+),wall_ticks=(\d+),ticks_per_sec=(\d+)',text)
    assert len(encode)==1
    b,n,ticks,reads,pi_bytes,wall,rate=map(int,encode[0])
    assert b==len(args.prompt.encode('ascii')) and n==len(encoded) and rate>0
    decodes=re.findall(r'VISITOR,TOK_DECODE,id=(\d+),bytes=(\d+),pi_ticks=(\d+),pi_reads=(\d+),pi_bytes=(\d+),wall_ticks=(\d+),ticks_per_sec=(\d+),hex=([0-9a-f]*)',text)
    outputs=re.findall(r'VISITOR,TOKEN,index=(\d+),id=(\d+),answer=',text)
    assert decodes and len(decodes)==len(outputs)
    decoder=bytelevel_decoder(); total_ticks=total_reads=total_bytes=0
    for row, (index, output) in zip(decodes,outputs):
        token_id,length,dt,nr,nb,elapsed,hz=map(int,row[:7]); raw=bytes.fromhex(row[7])
        token=tokenizer.id_to_token(token_id)
        assert token is not None and token_id==int(output) and int(index)>=0
        expected=token.encode('utf-8') if token_id in specials else bytes(decoder[x] for x in token)
        assert len(raw)==length and raw==expected and hz==rate
        total_ticks+=dt; total_reads+=nr; total_bytes+=nb
    print(json.dumps({'prompt_bytes':b,'prompt_ids':n,'encode_pi_ms_per_byte':ticks*1000/rate/b,
        'encode_pi_reads':reads,'encode_pi_bytes':pi_bytes,'encode_wall_ms':wall*1000/rate,
        'output_tokens':len(decodes),'decode_pi_ms_per_token':total_ticks*1000/rate/len(decodes),
        'decode_pi_reads':total_reads,'decode_pi_bytes':total_bytes},indent=2))


if __name__=='__main__': main()
