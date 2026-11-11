"""Estimate Count/s using host-monotonic USB arrival timestamps.

OLS and endpoint/half-span estimates are diagnostic, not a precision clock
calibration: transport batching, asymmetric scheduling, and timestamp jitter
are unbounded. It does not establish CPU cycles per Count.
"""
import statistics
from verify import verify


def analyze(raw,arrivals):
    counts=verify(raw)
    if len(arrivals)!=len(counts) or any(not isinstance(x,int) or x<0 for x in arrivals) or any(b<a for a,b in zip(arrivals,arrivals[1:])):
        raise ValueError('invalid host arrival timestamps')
    unwrapped=[0]
    for a,b in zip(counts,counts[1:]):unwrapped.append(unwrapped[-1]+((b-a)&0xffffffff))
    x=[(n-arrivals[0])/1e9 for n in arrivals]; y=unwrapped
    if x[-1]<5 or x[10]<=0 or x[-1]<=x[10]:raise ValueError('host span too short or batched')
    xm=statistics.mean(x);ym=statistics.mean(y);den=sum((t-xm)**2 for t in x)
    if not den:raise ValueError('zero span')
    fit=sum((a-xm)*(b-ym) for a,b in zip(x,y))/den
    rates=[(y[j]-y[i])/(x[j]-x[i]) for i,j in ((0,20),(0,10),(10,20))]
    residual_ns=[(t-(xm+(v-ym)/fit))*1e9 for t,v in zip(x,y)]
    gaps=[(b-a)/1e6 for a,b in zip(arrivals,arrivals[1:])]
    return {'max_abs_fit_residual_ns':max(abs(r) for r in residual_ns),
            'arrival_gap_ms_range':[min(gaps),max(gaps)],
            'adjacent_samples_with_identical_timestamp':sum(a==b for a,b in zip(arrivals,arrivals[1:])),
            'count_hz_ols':fit,'count_hz_spans':rates,'host_span_seconds':x[-1],
            'note':'host USB arrival timing has unbounded transport and scheduling jitter; not cycles per Count'}
