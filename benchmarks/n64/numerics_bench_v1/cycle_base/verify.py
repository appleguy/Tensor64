"""Verify Count/VI cross-check and fixed-add stream; no SI-traceable clock."""
import re
import statistics
import zlib


def verify(raw):
    lines=raw.splitlines(keepends=True)
    ids=[i for i,x in enumerate(lines) if x.startswith(b'T64CYCLE,')]
    if not ids or ids != list(range(ids[0],ids[-1]+1)): raise ValueError('missing or interleaved capture')
    lines=lines[ids[0]:ids[-1]+1]
    if len(lines)!=14: raise ValueError('bad capture length')
    m=re.fullmatch(rb'T64CYCLE,START,tv=(\d+),wraps=(\d+),vi_start=(\d+),vi_end=(\d+),vi_last=(\d+)\n',lines[0])
    done=re.fullmatch(rb'T64CYCLE,DONE,rows=11,crc32=([0-9a-f]{8})\n',lines[-1])
    if not m or not done or int(done[1],16)!=zlib.crc32(b''.join(lines[:-1])): raise ValueError('invalid header or crc')
    tv,wraps,start,end,last=map(int,m.groups())
    if tv not in (0,1) or wraps!=121 or max(start,end)>0xffffffff or last>1023: raise ValueError('bad VI sample')
    d=(end-start)&0xffffffff
    if not 1000000<d<160000000: raise ValueError('bad VI interval')
    lm=re.fullmatch(rb'T64CYCLE,LOOP,iterations=(\d+),sum=(\d+),start=(\d+),end=(\d+),wraps=(\d+)\n',lines[1])
    if not lm: raise ValueError('missing loop timing')
    iterations,total,ls,le,lw=map(int,lm.groups()); loop_ticks=(le-ls)&0xffffffff
    if iterations!=100000 or total!=512*iterations or max(ls,le)>0xffffffff or not 1000000<loop_ticks<100000000 or not 2<=lw<=200:
        raise ValueError('invalid loop timing')
    rates={0:50.0,1:59.94}; samples=[]; short=[]
    for i,line in enumerate(lines[2:-1]):
        m=re.fullmatch(rb'T64CYCLE,SAMPLE,seq=(\d+),start=(\d+),end=(\d+),value=(\d+),short_start=(\d+),short_end=(\d+),short_value=(\d+)\n',line)
        if not m: raise ValueError('bad sample')
        seq,a,b,v,c,e,w=map(int,m.groups()); delta=(b-a)&0xffffffff; ds=(e-c)&0xffffffff
        if seq!=i or max(a,b,c,e)>0xffffffff or v!=512 or w!=256 or not 1<=ds<delta<10000: raise ValueError('bad add stream')
        samples.append(delta); short.append(ds)
    return {'tv':tv,'vi_fields':120,'vi_count_ticks':d,'nominal_vi_field_hz':rates[tv],
            'count_hz_nominal_vi':d*rates[tv]/120,'fixed_loop_count_ticks':loop_ticks,
            'fixed_loop_vi_wraps':lw,'fixed_loop_vi_seconds_bounds':[(lw-1)/rates[tv],(lw+1)/rates[tv]],
            'fixed_loop_adds':total,'add_stream_count_ticks':samples,
            'short_stream_count_ticks':short,
            'cycles_per_count_assuming_one_cycle_per_add':[256/(a-b) for a,b in zip(samples,short)],
            'note':'paired stream difference assumes equal call and Count overhead; VI rate is nominal, not SI-traceable; add throughput is assumed'}
