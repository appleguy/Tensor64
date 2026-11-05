"""Ares-registers issue model with T-23's conservative physical pair vetoes.

Uses event_sim's parser/latencies, matching pipeline/rsp.py group-wait behavior.
No calibrated console timing claim. ACC/flag timing is an unresolved prior.
"""
import ctypes as C
import importlib.util
import sys
from collections import Counter
from pathlib import Path
from codesign.rsp_superopt.verify.target import image

# Loading this leaf avoids the unrelated event_sim package's SimPy dependency.
_spec = importlib.util.spec_from_file_location('t23_rsp_pipe', Path(__file__).resolve().parents[2] / 'event_sim/rsp_pipe.py')
_pipe = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _pipe
_spec.loader.exec_module(_pipe)
parse_listing, _latency, _cause = _pipe.parse_listing, _pipe._latency, _pipe._cause

CONTROL = {'ctc2', 'cfc2'}
FLAGS = {'vadd', 'vaddc', 'vsub', 'vsubc', 'vlt', 'vge', 'veq', 'vne', 'vcl', 'vch', 'vcr', 'vmrg'}


def pair_allowed(a, b, corrected=True):
    if a.unit == b.unit or a.branch:
        return False
    # Ares uses whole-vector/control RAW + WAW, source-order WAR is permitted.
    resources = {r for r in a.writes & (b.reads | b.writes) if r.startswith('$V') or r in {'VCO', 'VCC', 'VCE'}}
    if resources:
        return False
    if corrected:
        if a.op in CONTROL or b.op in CONTROL:
            return False
        # Conservative interpretation: no carry/flag operation earns a pair.
        if a.op in FLAGS or b.op in FLAGS:
            return False
        if (a.op in {'mtc2','lqv'} or b.op in {'mtc2','lqv'}) and a.writes & b.writes:
            return False
    return True


def simulate(seq, repeat=4, corrected=True, aligned=True):
    seq = tuple(seq)
    expanded = seq * repeat
    ready, writers, loads = {}, {}, set()
    stalls, pairs = Counter(), []
    issued = []
    i = cycle = 0

    def blocked(op):
        pending = [(ready[r], _cause(r, writers[r])) for r in op.reads
                   if r not in {'ACC','VCO','VCC','VCE','S:zero'} and ready.get(r,0)>cycle]
        if op.store and cycle-2 in loads:
            pending.append((cycle+1, 'load_store_2'))
        return max(pending, default=(0,''))

    while i < len(expanded):
        a = expanded[i]
        delay = i > 0 and expanded[i-1].branch
        pairing = (not delay and (aligned or i % len(seq)) and i+1<len(expanded)
                   and pair_allowed(a, expanded[i+1], corrected))
        pending = [blocked(a)]
        if pairing:
            pending.append(blocked(expanded[i+1]))
        until, cause = max(pending)
        if until > cycle:
            stalls[cause] += 1
            cycle += 1
            continue
        group = expanded[i:i+2] if pairing else (a,)
        if pairing:
            pairs.append((i,i+1))
        for op in group:
            issued.append(cycle)
            for r in op.writes:
                ready[r] = cycle + _latency(op,r)
                writers[r] = op
            if op.load:
                loads.add(cycle)
        i += len(group)
        cycle += 1
        if delay and i < len(expanded):
            stalls['taken_branch'] += 1
            cycle += 1
    return {'cycles':cycle, 'dual_issue_slots':len(pairs), 'stalls_by_cause':dict(sorted(stalls.items())),
            'instructions':len(expanded), 'issue_cycles':issued, 'pairs':pairs}


class Profiler:
    def __init__(self, path):
        self.lib = C.CDLL(str(path))
        self.run = self.lib.search_profile
        self.run.argtypes = [C.POINTER(C.c_uint32), C.POINTER(C.c_uint8), C.POINTER(C.c_uint8), C.POINTER(C.c_uint64), C.c_uint]
        self.run.restype = C.c_int

    def execute(self, target, words, initial):
        program = image(target, words)
        start = len(program)-len(words)-1
        # A taken BEQ plus delay NOP prevents prelude/loop dual attribution.
        # Its two words preserve the loop's 8-byte alignment. Excluded below.
        program[start:start] = [(4 << 26) | 1, 0]
        start += 2
        out, counters = (C.c_uint8*4096)(), (C.c_uint64*7168)()
        steps = self.run((C.c_uint32*1024)(*program), (C.c_uint8*4096).from_buffer_copy(initial), out, counters, 4096)
        if steps < 0:
            raise ValueError('profiler failed to reach BREAK')
        rows = [{'pc':4*pc, 'clocks':counters[3*pc], 'stalls':counters[3*pc+1], 'dual':counters[3*pc+2],
                 'su_load_raw':counters[3072+4*pc], 'vu_raw':counters[3072+4*pc+1],
                 'load_store_2':counters[3072+4*pc+2], 'branch':counters[3072+4*pc+3]}
                for pc in range(start,start+len(words))]
        return {'cycles':sum(r['clocks'] for r in rows)//3, 'dual_issue_slots':sum(r['dual'] for r in rows),
                'stall_cycles':sum(r['stalls'] for r in rows), 'pc_rows':rows,
                'stalls_by_cause':{k:sum(r[k] for r in rows) for k in ('su_load_raw','vu_raw','load_store_2','branch')},
                'loop_entry':start*4, 'image_bytes':len(program)*4}, bytes(out)


def listing(assembly):
    return parse_listing('\n'.join(assembly))
