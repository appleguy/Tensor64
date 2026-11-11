#!/usr/bin/env python3
"""Convert captured CPU-observed G3 edges to Perfetto instant events.

Loss is explicitly retained in metadata; this does not reconstruct missing
edges, RSP execution time, or true physical PI bus-idle intervals.
"""
import argparse
from collections import Counter
import json
import re
from pathlib import Path

LINE = re.compile(r'T64EDGE,EVENT,tick=(\d+),event=(\d+),id=(\d+),detail=(\d+),irq=(\d+)')
META = re.compile(r'T64EDGE,META,timer=(\d+),main=(\d+),irq=(\d+),lost_main=(\d+),lost_irq=(\d+)')
GROUP_META = re.compile(r'T64EDGE,GROUP_META,shapes=(\d+),lost=(\d+),coverage=tile_sync_expert_pair,event_filter=pi_rsp')
GROUP_ROW = re.compile(r'T64EDGE,GROUP_MATRIX,shape=(\d+),matrix=(\d+),layer=(\d+),path=(\d+),rows=(\d+),cols=(\d+),commands=(\d+),groups=(\d+)')
TOKEN = re.compile(r'T64EDGE,TOKEN,index=(\d+),start=(\d+),elapsed=(\d+)')
TOKEN_EVENT = re.compile(r'T64EDGE,TOKEN_EVENT,index=(\d+),src=(\d+),event=(\d+),first=(\d+),last=(\d+),count=(\d+)')
TOKEN_BOUNDARY = re.compile(r'T64EDGE,TOKEN_BOUNDARY,index=(\d+),start=(\d+),elapsed=(\d+),main=(\d+),irq=(\d+),lost_main=(\d+),lost_irq=(\d+)')
RING_GEOMETRY = re.compile(r'T64EDGE,RING_GEOMETRY,group=(\d+),layer=(\d+),shared_bytes=(\d+),expert_bytes=(\d+),descriptors=(\d+)')
NAMES = {1:'shared PI issue', 2:'logical PI complete', 3:'PI IRQ enter', 4:'PI IRQ exit',
         5:'SD read begin', 6:'SD read end', 9:'RSPQ submit', 10:'RSPQ wait begin',
         11:'RSPQ wait end', 12:'CPU phase begin', 13:'CPU phase end',
         14:'load fence begin', 15:'load fence end', 16:'cache begin', 17:'cache end',
         18:'slot state', 19:'layer pass begin', 20:'layer pass end',
         21:'SD PI wait begin', 22:'SD PI wait end', 23:'Engram begin', 24:'Engram end',
         25:'SD job begin', 26:'SD job end', 65:'shared issue observed',
         66:'expert issue observed', 67:'shared completion observed',
         68:'expert completion observed', 69:'no-issue decision',
         70:'phase-three enter', 71:'phase-three exit', 72:'shared eligible at decision',
         73:'expert eligible at decision', 81:'shared last consumer retired',
         82:'last consumer retired', 83:'token begin', 84:'token end',
         85:'shared DMA start refused', 86:'expert DMA start refused',
         120:'GEMV enqueue observed', 121:'GEMV sync completion observed'}

def parse_ring_probe(text):
    """Reject lost/truncated traces and decode observed ring issue bytes.

    Eligibility and completion are software observations; the trace can start
    with a DMA already in flight and can end with work still pending.
    """
    lines = text.splitlines()
    meta_lines = [line for line in lines if line.startswith('T64EDGE,META,')]
    if len(meta_lines) != 1 or not (meta := META.fullmatch(meta_lines[0])):
        raise ValueError('missing or invalid ring capture metadata')
    timer, main, irq, lost_main, lost_irq = map(int, meta.groups())
    if timer not in (0, 1) or lost_main or lost_irq or main > 640 or irq > 256:
        raise ValueError('invalid or lost ring capture')
    geometry = {}
    for line in lines:
        if not line.startswith('T64EDGE,RING_GEOMETRY,'): continue
        match = RING_GEOMETRY.fullmatch(line)
        if not match: raise ValueError('invalid ring geometry')
        group, layer, shared, expert, descriptors = map(int, match.groups())
        key = (group, layer)
        if group >= 5 or layer >= 2 or key in geometry or not shared or not expert or descriptors != 2:
            raise ValueError('invalid or duplicate layer geometry')
        geometry[key] = (shared, expert)
    if len(geometry) != 10: raise ValueError('incomplete ring geometry')
    events = []
    permitted = {14, 15, 19, 20, 21, 22, 25, 26, *range(65, 74), *range(81, 87)}
    for line in lines:
        if not line.startswith('T64EDGE,EVENT,'): continue
        match = LINE.fullmatch(line)
        if not match: raise ValueError('invalid edge row')
        tick, kind, ident, detail, source = map(int, match.groups())
        if tick > 0xffffffff or kind not in permitted or ident > 0xffff or source not in (0, 1) or detail > 255:
            raise ValueError('invalid edge fields')
        if kind == 69 and detail not in range(1, 9): raise ValueError('invalid no-issue reason')
        if kind in (85, 86) and detail not in (1, 2, 3): raise ValueError('invalid DMA refusal reason')
        if events and ((tick-events[-1]['tick']) & 0xffffffff) >= 0x80000000:
            raise ValueError('edge timestamps out of order')
        event = dict(tick=tick, event=kind, id=ident, detail=detail, irq=source)
        if kind in (65, 66):
            group, layer = (ident % 10) // 2, ident % 2
            event.update(step=ident // 10, group=group, layer=layer,
                         bytes=geometry[(group, layer)][kind-65], descriptors=1)
        elif kind in (19, 20):
            if ident >= 20: raise ValueError('invalid layer-pass index')
            event.update(group=ident // 4, visit=(ident % 4) // 2, layer=ident % 2)
        events.append(event)
    if len(events) != main + irq or sum(e['irq'] == 0 for e in events) != main or sum(e['irq'] == 1 for e in events) != irq:
        raise ValueError('edge producer counts do not match metadata')
    boundaries = [(e['event'], e['id']) for e in events if e['event'] in (83, 84)]
    if boundaries != [(83, 126), (84, 126), (83, 127), (84, 127)]:
        raise ValueError('missing or out-of-order token boundaries')
    return dict(timer=timer, main=main, irq=irq, events=events,
                geometry=[dict(group=g, layer=l, shared_bytes=s, expert_bytes=e, descriptors=2)
                          for (g,l),(s,e) in sorted(geometry.items())],
                warning='Software-observed scheduler edges; capture may start/end in flight. No continuous PI-idle or readiness claim.')

def parse_token_summary(text):
    """Return per-token CPU observations, rejecting missing or corrupt rows."""
    tokens = {}
    for line in text.splitlines():
        if line.startswith('T64EDGE,TOKEN,'):
            match = TOKEN.fullmatch(line)
            if not match: raise ValueError('invalid token row')
            index, start, elapsed = map(int, match.groups())
            if index >= 128 or index in tokens or not elapsed or start > 0xffffffff or elapsed > 0xffffffff:
                raise ValueError('invalid token index or duration')
            tokens[index] = {'index':index, 'start_tick':start, 'elapsed_ticks':elapsed, 'events':[]}
        elif line.startswith('T64EDGE,TOKEN_EVENT,'):
            match = TOKEN_EVENT.fullmatch(line)
            if not match: raise ValueError('invalid token event row')
            index, src, event, first, last, count = map(int, match.groups())
            if index not in tokens or src not in (0,1) or event not in (1,2,9,10,11,65,66,67,68) or not count or first > last or last > tokens[index]['elapsed_ticks']:
                raise ValueError('invalid token event')
            events = tokens[index]['events']
            if any(e['src']==src and e['event']==event for e in events):
                raise ValueError('duplicate token event')
            events.append({'src':src,'event':event,'first_offset_ticks':first,'last_offset_ticks':last,'count':count})
    if set(tokens) != set(range(128)): raise ValueError('expected 128 token rows')
    return [tokens[i] for i in range(128)]

def parse_token_events(text):
    """Validate all bounded token rings, command pairs, and matrix totals."""
    group_meta = GROUP_META.findall(text)
    if len(group_meta) != 1: raise ValueError('missing or ambiguous group metadata')
    shape_count, lost = map(int, group_meta[0])
    if lost or shape_count > 128: raise ValueError('lost group observations')
    shapes = {}
    for row in GROUP_ROW.findall(text):
        shape,matrix,layer,path,rows,cols,commands,groups = map(int,row)
        if shape in shapes or shape >= shape_count or matrix > 13 or layer > 255 or path > 3 or not rows or not cols or not commands:
            raise ValueError('invalid matrix identity or counts')
        shapes[shape] = dict(matrix=matrix,layer=layer,path=path,rows=rows,cols=cols,commands=commands,groups=groups)
    if len(shapes) != shape_count: raise ValueError('incomplete matrix counts')
    tokens=[]; seen_ids=set(); shape_commands=Counter()
    for line in text.splitlines():
        if line.startswith('T64EDGE,TOKEN_BOUNDARY,'):
            m=TOKEN_BOUNDARY.fullmatch(line)
            if not m: raise ValueError('invalid token boundary')
            index,start,elapsed,main,irq,lost_main,lost_irq=map(int,m.groups())
            if index != len(tokens) or index>=128 or not elapsed or lost_main or lost_irq or main>480 or irq>80:
                raise ValueError('invalid or lost token ring')
            tokens.append(dict(index=index,start_tick=start,elapsed_ticks=elapsed,main_count=main,irq_count=irq,events=[]))
        elif line.startswith('T64EDGE,EVENT,'):
            m=LINE.fullmatch(line)
            if not m or not tokens: raise ValueError('invalid token event')
            tick,kind,ident,detail,irq=map(int,m.groups()); token=tokens[-1]
            offset=(tick-token['start_tick'])&0xffffffff
            if irq not in (0,1) or offset>token['elapsed_ticks'] or (token['events'] and offset<token['events'][-1]['offset_ticks']):
                raise ValueError('event outside token or out of order')
            token['events'].append(dict(offset_ticks=offset,event=kind,id=ident,detail=detail,irq=irq))
    if len(tokens)!=128: raise ValueError('expected 128 token rings')
    for token in tokens:
        events=token['events']; pending={}
        if sum(e['irq']==0 for e in events)!=token['main_count'] or sum(e['irq']==1 for e in events)!=token['irq_count']:
            raise ValueError('token producer counts do not match')
        for e in events:
            ident,shape=e['id'],e['detail']
            if e['event']==120:
                if e['irq'] or ident in seen_ids or shape not in shapes or shapes[shape]['path'] not in (0,2,3):
                    raise ValueError('invalid GEMV enqueue')
                seen_ids.add(ident); pending[ident]=shape; shape_commands[shape]+=1
            elif e['event']==121:
                if e['irq'] or pending.pop(ident,None)!=shape: raise ValueError('unmatched GEMV completion')
        if pending: raise ValueError('missing GEMV completion')
    for shape,info in shapes.items():
        if info['path'] in (0,2,3) and shape_commands[shape]!=info['commands']:
            raise ValueError('matrix command count mismatch')
    return dict(tokens=tokens, matrices=shapes,
                warning='CPU enqueue, post-sync and PI interrupt observations; not RSP execution or physical DMA bus edges.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log',type=Path); ap.add_argument('output',type=Path)
    ap.add_argument('--token-summary',type=Path, help='write strict per-token CPU observation summaries as JSON')
    ap.add_argument('--all-token-events', action='store_true', help='write and validate full per-token event rings')
    ap.add_argument('--ring-probe', action='store_true', help='validate and decode filtered P1 ring capture')
    ap.add_argument('--require-complete', action='store_true',
                    help='reject loss or inconsistent producer counts; does not imply all event kinds are instrumented')
    a=ap.parse_args(); text=a.log.read_text(); metas=META.findall(text); rows=LINE.findall(text)
    if a.ring_probe:
        if a.all_token_events or a.token_summary: raise SystemExit('ring probe excludes other trace modes')
        a.output.write_text(json.dumps(parse_ring_probe(text),separators=(',',':'))+'\n')
        return
    if a.all_token_events:
        a.output.write_text(json.dumps(parse_token_events(text),separators=(',',':'))+'\n')
        return
    if a.token_summary:
        a.token_summary.write_text(json.dumps(parse_token_summary(text),indent=2)+'\n')
    if len(metas)!=1 or not rows: raise SystemExit('missing or ambiguous edge capture')
    mode,main_n,irq_n,lost_main,lost_irq=map(int,metas[0]); rows=[tuple(map(int,r)) for r in rows]
    if len(rows)!=main_n+irq_n: raise SystemExit('truncated edge output')
    if a.require_complete:
        if lost_main or lost_irq:
            raise SystemExit('edge capture lost records')
        if any(row[4] not in (0,1) for row in rows):
            raise SystemExit('invalid edge producer')
        if sum(row[4] == 0 for row in rows)!=main_n or sum(row[4] == 1 for row in rows)!=irq_n:
            raise SystemExit('edge producer counts do not match metadata')
        # The capture covers less than half the Count range; modular deltas
        # preserve order across wrap while rejecting backward timestamps.
        if any(((b[0]-a[0]) & 0xffffffff) >= 0x80000000 for a,b in zip(rows,rows[1:])):
            raise SystemExit('edge timestamps out of order')
    # Diagnostic GEMV events describe host enqueue and a later syncpoint.
    # Reject missing, duplicate, or mismatched pairs when strict mode is used.
    shape_info = {}
    if a.require_complete:
        group_meta_lines = [line for line in text.splitlines() if line.startswith('T64EDGE,GROUP_META,')]
        group_rows = [line for line in text.splitlines() if line.startswith('T64EDGE,GROUP_MATRIX,')]
        shapes = {}
        if group_meta_lines:
            if len(group_meta_lines) != 1 or not (match := GROUP_META.fullmatch(group_meta_lines[0])):
                raise SystemExit('invalid group metadata')
            shape_count, group_lost = map(int, match.groups())
            if group_lost or shape_count > 128 or len(group_rows) != shape_count:
                raise SystemExit('lost or incomplete matrix counts')
            for line in group_rows:
                match = GROUP_ROW.fullmatch(line)
                if not match:
                    raise SystemExit('invalid matrix count')
                shape, matrix, layer, path, nrows, cols, commands, groups = map(int, match.groups())
                if shape in shapes or shape >= shape_count or matrix > 13 or layer > 255 or path > 3 or not nrows or not cols or not commands:
                    raise SystemExit('invalid matrix identity or command count')
                shapes[shape] = (path, commands, groups)
                shape_info[shape] = {"matrix": matrix, "layer": layer, "path": path,
                                     "rows": nrows, "cols": cols, "commands": commands, "groups": groups}
        elif group_rows:
            raise SystemExit('matrix counts without metadata')
        pending = {}
        seen_ids = set()
        shape_commands = Counter()
        for _, kind, ident, detail, irq in rows:
            if kind == 120:
                if irq or detail >= 128 or ident in seen_ids:
                    raise SystemExit('invalid GEMV enqueue observation')
                if detail not in shapes or shapes[detail][0] not in (0, 2, 3):
                    raise SystemExit('GEMV observation has no matrix identity')
                seen_ids.add(ident)
                shape_commands[detail] += 1
                pending[ident] = detail
            elif kind == 121:
                if irq or pending.pop(ident, None) != detail:
                    raise SystemExit('unmatched GEMV sync observation')
        if pending:
            raise SystemExit('missing GEMV sync observation')
        for shape, (path, commands, _) in shapes.items():
            if path in (0, 2, 3) and shape_commands[shape] != commands:
                raise SystemExit('GEMV matrix count does not match observations')
    events=[]; tracks={1:'PI observations',2:'RSPQ observations',3:'CPU phase observations',4:'PI IRQ'}
    for tid,name in tracks.items():
        events.append({'name':'thread_name','ph':'M','pid':1,'tid':tid,'args':{'name':name}})
    origin=rows[0][0]
    for tick,kind,ident,detail,irq in rows:
        if kind in (3,4): tid=4
        elif kind in (9,10,11,120,121): tid=2
        elif kind in (1,2,14,15,18,21,22,65,66,67,68,69): tid=1
        else: tid=3
        events.append({'name':NAMES.get(kind,f'event {kind}'),'cat':'observed edges',
                       'ph':'i','s':'t','pid':1,'tid':tid,
                       'ts':((tick-origin)&0xffffffff)/46.875,
                       'args':{'count':tick,'event':kind,'id':ident,'detail':detail,'irq':irq,
                               **({'matrix_record':shape_info[detail]} if kind in (120,121) and detail in shape_info else {})}})
    a.output.write_text(json.dumps({'traceEvents':events,'displayTimeUnit':'ms',
        'metadata':{'timer':mode,'main_events':main_n,'irq_events':irq_n,
                    'group_matrices':shape_info,
                    'lost_main':lost_main,'lost_irq':lost_irq,
                    'warning':'Partial first-token CPU observations; inspect loss counts; not PI bus or RSP execution spans.'}},separators=(',',':'))+'\n')
if __name__=='__main__': main()
