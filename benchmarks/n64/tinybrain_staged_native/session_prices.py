"""Conditional service deltas on the measured TBRW ledger. Never emits a route or policy."""
import json,sys
from pathlib import Path
from codesign.tick_e2e.joint_precision import choose

HZ=46_875_000
MS=HZ/1000


def scopes(timed):
    raw=json.loads((timed/'fixed-slots/JOINT-RING-SCORE.json').read_text())
    phases=next(iter(raw['rolling']['captures'].values()))['result']['phases']
    labels=('bootstrap','prompt','first','second','stop')
    totals=[]
    for label,x in zip(labels,phases,strict=True):
        r=x.get('ring') or {}
        native=x['calls']-x['direct_calls']
        cold=x['sd_calls']-r.get('posted',0)-native
        assert cold>=0 and (not r or r['posted']==r['release']==r['ready']==r['pi'])
        totals.append(dict(name=label,native=native,cold=cold,rolling=r.get('posted',0),
                           sessions=r.get('sessions',0),joins=x['calls'],
                           control=r.get('setup',0)+r.get('close',0),
                           singleton_bytes=x['sd_bytes']-r.get('bytes',0)))
    return totals


def columns(totals):
    # The retained session pays one mean setup/close from the applicable window.
    rows=[dict(name='batch',native=0,cold=0,gross=0,boundaries=0)]
    for i,key in enumerate(('bootstrap','post_init','decode')):
        data=totals[i:]
        def count(k):
            return sum(x[k] for x in data)
        ticks=count('control')
        rows.append(dict(name=key,native=count('native'),cold=count('cold'),
                         gross=ticks-ticks/count('sessions'),
                         boundaries=count('joins')-count('rolling')))
    return rows


def rank(options,native_us,cold_us,boundary_us=0,refresh_us=0,refreshes=None):
    # Nonrolling calls are boundary opportunities. Incremental terms only.
    if refresh_us and refreshes is None:
        raise ValueError('need refresh counts under each controller option')
    rows=[]
    for opt in options:
        extra=(opt['native']*native_us+opt['cold']*cold_us+opt['boundaries']*boundary_us
               +refresh_us*(refreshes[opt['name']] if refreshes else 0))
        rows.append(dict(early=False,windows=(),wall=round(extra*HZ-opt['gross']*1_000_000),
                         metrics={},label=opt['name']))
    pick,status=choose(rows,{'wall':1},0.5)
    return rows[pick]['label'],[-x['wall']/1e6/MS for x in rows],status


def host(reader):
    data=[]
    for name in ('control','active'):
        root=reader/('session-host-'+name)
        lines=(root/'ring-host.log').read_text().splitlines()
        assert 'SD_SUCCESS' in lines
        take=lambda prefix:[s for s in lines if s.startswith(prefix)]
        print(name,take('LIST_LIFETIME,'))
        samples=[take(f+',') for f in ('PI','SD','XP','XACT','OUT','COMP','RPI','RDEST')]
        samples.append([x.split(',',1)[1] for x in lines if ',WAVE,' in x])
        data.append(samples)
        assert {'pi','fold','head','xpi','xfold'}<={x.split(',')[1] for x in
                        (root/'fault.log').read_text().splitlines() if x.startswith('RFAULT,')}
        for row in take('HOST,SESSION_EDGE,')+take('HOST,SESSION,'):
            fields=dict(x.split('=') for x in row.split(',')[2:])
            assert fields['posted']==fields['head']==fields['joined']
    assert data[0]==data[1]
    print('matched PI SD XP XACT OUT COMP RPI RDEST WAVE',list(map(len,data[0])))


if __name__=='__main__':
    timed,reader=map(Path,sys.argv[1:])
    phases=scopes(timed)
    for x in phases:
        print(x)
    opts=columns(phases)
    for o in opts:
        print(o)
    for x in opts[1:3]:
        d=opts[3]
        print('crossover vs decode',x['name'],(x['gross']-d['gross'])*1e6/HZ/
              (x['native']+x['cold']-d['native']-d['cold']))
    for price in (0,100,110,150,225,1400):
        print(price,rank(opts,price,price))
    print('overhead sensitivity',rank(opts,150,150,1,10,
          {'batch':0,'bootstrap':20,'post_init':20,'decode':5}))
    host(reader)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
