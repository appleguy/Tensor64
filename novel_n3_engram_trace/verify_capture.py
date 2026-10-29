#!/usr/bin/env python3
"""Strict playback telemetry validator. Evidence class comes from provenance, not log text."""
import argparse
import json
from pathlib import Path
import zlib

from replay import ARCH,CANONICAL,COUNT_HZ,HERE,Config,Layout,oracle_row,sha,token_records


def verify(text,layout_name,mode):
    cfg=Config(json.loads((CANONICAL/ARCH).read_text()))
    seqs=json.loads((HERE/'generated/fixtures.json').read_text())['sequences']
    recs=list(token_records(cfg,{k:v[:16] for k,v in seqs.items()},Layout(cfg,layout_name)))
    reads,consumers,rows,begin,done=[],{}, {},[],[]
    for line in text.splitlines():
        fields=line.split(',')
        if line.startswith('T64BENCH,N3_BEGIN,'):begin.append(dict(x.split('=',1) for x in fields[2:]))
        elif line.startswith('T64BENCH,N3_DONE,'):done.append(dict(x.split('=',1) for x in fields[2:]))
        elif fields[0]=='N3_READ':
            assert len(fields)==9,'read field count';reads.append([int(x) for x in fields[1:]])
        elif fields[0]=='N3_CONSUMER':
            assert len(fields)==5,'consumer fields';vals=[int(x) for x in fields[1:]]
            assert vals[0] not in consumers,'duplicate consumer';consumers[vals[0]]=vals[1:]
        elif fields[0]=='N3_ROWS':
            assert len(fields)==10,'row CRC count';i=int(fields[1]);assert i not in rows,'duplicate row CRC'
            rows[i]=[int(x,16) for x in fields[2:]]
    assert len(begin)==len(done)==1,'missing or duplicate framing'
    b,d=begin[0],done[0]
    assert b['layout']==layout_name and b['mode']==('serial_libcart' if mode=='serial' else 'short_bram_64K'),'mode mismatch'
    assert int(b['tokens'])==len(recs) and b['cache_sectors']=='0' and b['bram_used']=='1' and b['row_slots']=='1'
    assert d['correct']=='1' and d['wrong']==d['guards']==d['dom1_bad']=='0','on-device correctness failure'
    assert int(d['completed'])==len(recs),'incomplete playback'
    assert set(consumers)==set(rows)==set(range(len(recs))),'missing consumers/rows'
    expected=[(i,s[0]) for i,r in enumerate(recs) for row in r['rows'] for s in row['spans']]
    assert [(v[0],v[1]) for v in reads]==expected,'sector order/count mismatch'
    exposure=[0]*len(recs);last=[0]*len(recs)
    for i,lba,t0,issued,copied,end,weight,exposed in reads:
        assert last[i]<=t0<=issued<=copied<=end,'time ordering'
        assert exposed==copied-t0-weight and exposed>=0,'exposure accounting'
        if mode=='serial':assert weight==0,'serial unexpectedly has weight overlap'
        else:assert weight>0,'short BRAM has no observed PI interval'
        last[i]=end;exposure[i]+=exposed
    missed=0
    for i,r in enumerate(recs):
        ready,deadline,late=consumers[i]
        assert deadline==(375000 if mode=='serial' else 1875000),'deadline changed'
        assert ready>=last[i] and late==max(0,ready-deadline),'consumer deadline accounting'
        assert rows[i]==[zlib.crc32(oracle_row(row['table'],row['row'])) for row in r['rows']],'wrong row CRC'
        missed+=late>0
    assert missed==int(d['missed']),'miss count mismatch'
    assert int(d['policy_pass'])==int(missed==0),'policy summary mismatch'
    return dict(label='HOST validation of supplied telemetry; provenance required separately',
                correct=True,tokens=len(recs),sector_reads=len(reads),consumer_misses=missed,
                exposure_budget_ticks=COUNT_HZ//1000,exposure_budget_misses=sum(x>COUNT_HZ//1000 for x in exposure),
                fully_hidden_claim_rejected=missed>0 or any(x>COUNT_HZ//1000 for x in exposure),
                calibration_eligible=False,raw_sha256=sha(text.encode()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('capture',type=Path);ap.add_argument('--layout',choices=['naive34','packed15'],required=True)
    ap.add_argument('--mode',choices=['serial','short_bram'],required=True)
    args=ap.parse_args();print(json.dumps(verify(args.capture.read_text(),args.layout,args.mode),indent=2))


if __name__=='__main__':main()
