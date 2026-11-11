"""Paired Count-tick differences for the validated RSP issue experiment.

Adjacent minus separated is an observed whole-image wall interval, not an
isolated dual-issue cost: moving NOPs changes the complete schedule. No clock
conversion, baseline subtraction, or inference of an issue rule is performed.
"""
import argparse
import json
import statistics
from pathlib import Path
from pair_cases import cases
from verify_pair import verify


def analyze(raw):
    verify(raw)  # Require CRC, order, halt, scalar/vector oracle before analysis.
    samples={}
    for line in raw.splitlines():
        if not line.startswith(b'T64VU,SAMPLE,'): continue
        fields=dict(field.split(b'=',1) for field in line.split(b',')[2:])
        rep,case,role=(int(fields[k]) for k in (b'rep',b'id',b'role'))
        start,end=(int(fields[k]) for k in (b'start',b'end'))
        samples[rep,case,role]=(end-start)&0xffffffff
    result={}
    for case,c in enumerate(cases()):
        delta=[samples[rep,case,0]-samples[rep,case,1] for rep in range(7)]
        result[c.name]={'adjacent_minus_separated_count':delta,
                        'median_count':statistics.median(delta),
                        'range_count':[min(delta),max(delta)]}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path)
    print(json.dumps(analyze(p.parse_args().raw.read_bytes()),indent=2))


if __name__=='__main__': main()
