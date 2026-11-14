#!/usr/bin/env python3
"""Verify retained component output bytes, captured-input pins, and metrics."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main(out,trace):
    out=Path(out);trace=Path(trace)
    result=json.loads((HERE/'value_attention_result.json').read_text())
    if (out/'result.json').read_bytes()!=(HERE/'value_attention_result.json').read_bytes(): raise ValueError('receipt mismatch')
    for name,digest in result['trace_inputs_sha256'].items():
        if sha(trace/name)!=digest: raise ValueError('trace input mismatch '+name)
    for name in ('compare_value_attention.py','value_attention_probe.c','value_attention_reference.py','query_reference.py'):
        if sha(HERE/name)!=result['source_sha256'][name]: raise ValueError('source mismatch '+name)
    for name,stat in result['reference_comparison'].items():
        if stat['unequal'] or (out/('c.'+name)).read_bytes()!=(out/('reference.'+name)).read_bytes(): raise ValueError('component mismatch '+name)
    def f(p):return np.fromfile(p,np.float32)
    def stats(a,b):
        d=np.abs(a.astype(np.float64)-b.astype(np.float64)); ix=np.flatnonzero(d)
        return {'unequal':int(len(ix)),'first_unequal':int(ix[0]) if len(ix) else None,'max_abs':float(d.max()),'mean_abs':float(d.mean())}
    v=f(out/'c.v'); a=f(out/'c.a'); raw=f(out/'c.raw'); actual=f(out/'c.out'); alt=f(out/'c.alternate')
    codes=np.fromfile(out/'c.vc',np.int8).reshape(2,64); scales=f(out/'c.vs'); dequant=np.repeat(codes.astype(np.float32)*scales[:,None],4,axis=0).ravel()
    pairs={'kv_dequant_vs_repeated_c_value':(dequant,raw),'attention_vs_kv_dequant':(a,dequant),
      'v_c_vs_qat_trace':(v,f(trace/'qat.00.v_proj.bin')),'v_integer_vs_float_same_input':(v,f(out/'reference.v_float')),
      'attention_vs_repeated_c_value':(a,raw),'o_quantized_kv_vs_unquantized_same_integer_projection':(actual,alt),
      'o_integer_vs_float_same_quantized_attention':(actual,f(out/'reference.o_float')),'o_integer_vs_float_same_unquantized_attention':(alt,f(out/'reference.raw_o_float')),
      'o_c_vs_qat_trace':(actual,f(trace/'qat.00.attn_out.bin')),'o_unquantized_c_value_vs_qat_trace':(alt,f(trace/'qat.00.attn_out.bin')),
      'o_float_unquantized_c_value_vs_qat_trace':(f(out/'reference.raw_o_float'),f(trace/'qat.00.attn_out.bin'))}
    if set(pairs)!=set(result['metrics']):raise ValueError('metric set')
    for name,pair in pairs.items():
        if stats(*pair)!=result['metrics'][name]:raise ValueError('metric mismatch '+name)
    if (out/'c.v').read_bytes()!=(trace/'c.00.v_proj.bin').read_bytes() or (out/'c.out').read_bytes()!=(trace/'c.00.attn_out.bin').read_bytes(): raise ValueError('trace anchor mismatch')
    print('PASS: source and trace pins, 19 component byte comparisons, trace anchors and all metrics')
if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('usage: verify_value_attention.py PRIVATE_OUTPUT PRIVATE_TRACE')
    main(*sys.argv[1:])
