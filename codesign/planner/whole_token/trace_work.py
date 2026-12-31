"""V6 adapter: derive block work from one independent queue trace and CPU/RSP overlay."""
from bisect import bisect_left, bisect_right
import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import sys

from v6_phases import phase


class Intervals:
    """Union of measured timestamp intervals, with O(log n) clipped queries."""
    def __init__(self, intervals):
        union = []
        for lo,hi in sorted(intervals):
            if union and lo <= union[-1][1]:
                union[-1] = (union[-1][0],max(hi,union[-1][1]))
            elif hi > lo:
                union.append((lo,hi))
        self.starts = [lo for lo,_ in union]
        self.ends = [hi for _,hi in union]
        self.prefix = [0.]
        for lo,hi in union:
            self.prefix.append(self.prefix[-1]+hi-lo)

    def duration(self, begin, end):
        lo,hi = bisect_right(self.ends,begin),bisect_left(self.starts,end)
        if hi <= lo:
            return 0.
        return (self.prefix[hi]-self.prefix[lo] -
                max(0.,begin-self.starts[lo])-max(0.,self.ends[hi-1]-end))


@dataclass(frozen=True)
class Work:
    cpu: float
    rsp: float
    overlap: float

    def stage(self):
        return dict(pre_cpu=self.cpu,pre_rsp=self.rsp,parallel_cpu_us=self.overlap)


class TraceWork:
    def __init__(self, events, ticks_per_second, perfetto):
        self.scale = 1e6/ticks_per_second
        ev = perfetto if isinstance(perfetto,list) else perfetto["traceEvents"]
        tracks = {(e['pid'],e.get('tid')):e['args']['name'].split(' ',1)[-1]
                  for e in ev if e.get('name') == 'thread_name'}
        cpu,rsp = [],[]
        overlay_end = 0.
        for row in ev:
            if row.get('ph') != 'X':
                continue
            track = tracks.get((row['pid'],row['tid']))
            pair = (row['ts'],row['ts']+row['dur'])
            overlay_end = max(overlay_end,pair[1])
            if track == 'CPU' and row['name'].startswith('Working:') and 'interrupts while waiting' not in row['name']:
                cpu.append(pair)
            if track == 'RSP' and row['name'] == 'Working':
                rsp.append(pair)
        end = events[-1][0]
        if not cpu or not rsp or abs(overlay_end-end*self.scale) > 2:
            raise ValueError("event trace and work overlay need matching token clocks")
        self.cpu,self.rsp,self.union = Intervals(cpu),Intervals(rsp),Intervals(cpu+rsp)
        self.raw = events
        self.end = end
        self.layers, self.tail = self.partition()

    def work(self, a, b):
        start,stop = a*self.scale,b*self.scale
        cpu,rsp = self.cpu.duration(start,stop),self.rsp.duration(start,stop)
        union = self.union.duration(start,stop)
        return Work(max(0.,union-rsp),rsp,max(0.,cpu+rsp-union))

    def partition(self):
        targets = []
        op = 0
        ready = False
        anchors = []
        attention = []
        confirms = []
        switches = [(0,0)]
        for t,n,v in self.raw:
            if n == 'OP':
                op = v[0]
                switches.append((t,op))
                if op == 3:
                    attention.append(t)
                if op == 10:
                    ready = True
                if op == 5 and ready:
                    targets.append(t)
                    ready = False
            if n == 'ROUTED':
                confirms.append(t)
            if n in ('TAKE','RESIDENT'):
                anchors.append((t,op))
        if len(attention) != len(targets) or len(confirms) != len(targets):
            raise ValueError('unmatched attention, gate and route boundaries')
        head = next(t for t,o in switches if o == 9)
        attention_ends = []
        dense = []
        for k,(att,gate) in enumerate(zip(attention,targets)):
            # Guest ends the previous expert wave after its final COMBINE or DOWN.
            previous = targets[k-1] if k else 0
            candidates = [(b,o) for (a,p),(b,o) in zip(switches,switches[1:])
                          if previous <= a < b <= att and phase(f'op {p}') == 'expert'
                          and phase(f'op {o}') == 'dense']
            dense.append(candidates[-1][0] if candidates else 0)
            attention_ends.append(next(t for t,o in switches if att<t<=gate and o != 3))
        final = [(b,o) for (a,p),(b,o) in zip(switches,switches[1:])
                 if targets[-1] <= a < b <= head and phase(f'op {p}') == 'expert'
                 and phase(f'op {o}') == 'dense']
        dense.append(final[-1][0] if final else head)

        def cells(points,end):
            return [self.work(a,b) for a,b in zip(points,points[1:]+[end])]

        result = []
        for k,(att,gate) in enumerate(zip(attention,targets)):
            att_end = attention_ends[k]
            dense_at = [t for t,o in anchors if att <= t < att_end and o == 3]
            exp_at = [t for t,o in anchors if gate <= t < dense[k+1] and 5 <= o <= 8]
            if not dense_at or not exp_at or not gate <= confirms[k] <= exp_at[0]:
                raise ValueError(f'missing or inconsistent takes in layer {k}')
            result.append(dict(
                dense_pre=self.work(dense[k],dense_at[0]),
                dense=cells(dense_at,att_end),
                router=self.work(att_end,gate),
                reveal=self.work(gate,confirms[k]),
                expert_setup=self.work(confirms[k],exp_at[0]),
                expert=cells(exp_at,dense[k+1])))
        return result,self.work(dense[-1],head)


def reprice(description, calibration):
    """Amend a V6 dense/experts descriptor without changing bytes or routes.

    Match blocks by position within measured layers. The modeled serial block
    receives the union of measured CPU and RSP work. CPU that overlapped RSP
    is exported separately as an active-work counter, without charging twice.
    """
    stages = description["stages"]
    for stage in stages:
        stage.setdefault('phase',phase(stage['op']))
    dense = [s for s in stages if s.get('phase') == 'dense' and s['op'].endswith(' dense')]
    expert = [s for s in stages if s.get('phase') == 'expert' and ' experts ' in s['op']]
    if len(dense) != len(expert) or len(dense) != len(calibration.layers):
        raise ValueError('V6 stage shape does not match work calibration')
    positions = {s['op']:k for k,s in enumerate(dense)}
    by_expert = {s['op']:k for k,s in enumerate(expert)}
    route = {s['op']:f"{s['op']} route-ready" for s in dense}
    result = []

    def item(op,label,work):
        return dict(op=op,phase=label,blocks=[],**work.stage())

    def assign(stage,work):
        if len(stage['blocks']) != len(work):
            raise ValueError(f"work calibration length differs at {stage['op']}")
        for block,w in zip(stage['blocks'],work):
            block.update(cpu=w.cpu,rsp=w.rsp,parallel_cpu_us=w.overlap)

    for s in stages:
        op = s['op']
        if op in positions:
            layer = calibration.layers[positions[op]]
            assign(s,layer['dense'])
            s.update(layer['dense_pre'].stage())
            result.append(s)
            result.append(item(op+' router','dense',layer['router']))
            result.append(item(route[op],'expert',layer['reveal']))
        elif op in by_expert:
            layer = calibration.layers[by_expert[op]]
            assign(s,layer['expert'])
            s.update(layer['expert_setup'].stage())
            for b in s['blocks']:
                when = b.get('known_after')
                if when in route:
                    b['known_after'] = route[when]
            result.append(s)
        else:
            if s.get('phase') == 'head':
                result.append(item(op+' prior norms','dense',calibration.tail))
            result.append(s)
    description['stages'] = result
    return description


def read_overlay(path):
    with gzip.open(path,'rt') as handle:
        return json.load(handle)


def from_paths(recording, overlay):
    # The established decoder owns event formats and tick units.
    root = Path(__file__).resolve().parents[3]
    source = root / 'benchmarks/n64/tinybrain_staged_native'
    if not source.is_dir():
        source = Path(__file__).parent.parent.parent / 'repo/benchmarks/n64/tinybrain_staged_native'
    sys.path.insert(0,str(source))
    from queue_events import decode
    header,events = decode(recording.read_text(errors='replace'))
    return TraceWork(events,header['hz'],read_overlay(overlay))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('description',type=Path)
    parser.add_argument('recording',type=Path)
    parser.add_argument('perfetto',type=Path)
    parser.add_argument('output')
    options = parser.parse_args()
    d = json.loads(options.description.read_text())
    calibration = from_paths(options.recording,options.perfetto)
    reprice(d,calibration)
    d['work_source'] = dict(events=str(options.recording),overlay=str(options.perfetto),
                            basis='inline CPU/RSP interval union')
    if options.output == '-':
        json.dump(d,sys.stdout)
    else:
        with open(options.output,'w') as out:
            json.dump(d,out)


if __name__ == '__main__':
    main()
