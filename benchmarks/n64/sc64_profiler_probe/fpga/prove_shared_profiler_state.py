"""Offline proof of the shared increment on the entire pinned profiler RTL.

Cut every matching DFF into common arbitrary Q inputs and comparable D outputs,
after elaborating the actual logic and mapping record RAM to flops. No host
protocol assumptions, routing, bitstream build, timing test or device access.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from compare_counter_cones import PINNED, replace_once, run, share_byte_increment


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def expose_transition(module):
    """Replace every DFF with named input Q and output D; reject uncut state."""
    cells, ports, nets = (module[k] for k in ('cells','ports','netnames'))
    clk = ports['clk']['bits']
    outputs={name:len(port['bits']) for name,port in ports.items() if port['direction']=='output'}
    if outputs!={'mmio_rdata':16}:
        raise ValueError('unexpected profiler output interface')
    comb = {'$mux','$and','$eq','$logic_and','$logic_not','$add','$or','$ne',
            '$lt','$pmux','$reduce_bool'}
    state, q_bits, index = {}, set(), {}
    for name, net in nets.items():
        if not net['hide_name']:
            index.setdefault(tuple(net['bits']), []).append(name)
    for name, cell in list(cells.items()):
        kind = cell['type']
        if kind in comb:
            continue
        if kind != '$dff':
            raise ValueError(f'unexpected cell type {kind}')
        c, p = cell['connections'], cell['parameters']
        q, d = c['Q'], c['D']
        names = index.get(tuple(q), [])
        if (len(names)!=1 or c['CLK']!=clk or int(p['CLK_POLARITY'],2)!=1 or
                not all(type(b) is int for b in q) or len(q)!=len(d) or
                len(set(q))!=len(q) or q_bits.intersection(q)):
            raise ValueError(f'unrecognized DFF state: {name}')
        q_bits.update(q)
        key = names[0]
        if 'init' in nets[key]['attributes']:
            raise ValueError(f'unexpected initialization requirement: {key}')
        state[key] = len(q)
        for kind, direction, bits in (('q','input',q),('d','output',d)):
            tag = f'{kind}_'+key.replace('[','_').replace(']','')
            if tag in ports or tag in nets:
                raise ValueError(f'port conflict: {tag}')
            ports[tag] = dict(direction=direction,bits=bits)
            nets[tag] = dict(hide_name=0,bits=bits,attributes={})
        del cells[name]
    if (set(f'ram[{i}]' for i in range(64)) != {k for k in state if k.startswith('ram[')} or
            any(state[f'ram[{i}]'] != 16 for i in range(64))):
        raise ValueError('not all 1024 record-RAM storage bits were lowered and cut')
    if 'rd_data' not in state or 'byte_count' not in state:
        raise ValueError('missing readback or byte-count state')
    return state


def prove_variant(work, baseline, candidate, *, bad=False):
    (work/'base.sv').write_text(replace_once(baseline,'module n64_profiler','module gold'))
    (work/'variant.sv').write_text(replace_once(candidate,'module n64_profiler','module gate'))
    run(work,'read_verilog -sv base.sv variant.sv; proc; memory_map; opt_clean; write_json raw.json')
    raw = json.loads((work/'raw.json').read_text())
    source_cells = {k:dict(Counter(c['type'] for c in v['cells'].values()))
                    for k,v in raw['modules'].items()}
    mapped = {k:expose_transition(v) for k,v in raw['modules'].items()}
    if mapped['gold'] != mapped['gate'] or set(mapped)!= {'gold','gate'}:
        raise ValueError('no exact pairing of state vectors')
    (work/'transition.json').write_text(json.dumps(raw))
    setup = ('read_json transition.json; miter -equiv -make_outputs -make_outcmp -flatten gold gate paired; '
             'hierarchy -top paired; check -assert; ')
    if not bad:
        result = run(work,setup+'sat -verify -prove trigger 0 -set-def-inputs paired')
        if 'no model found: SUCCESS' not in result:
            raise ValueError('expected a proved all-state transition')
    else:
        # Explicit late raw end (seen earlier, no strobe now): adding 2 is a bug.
        result = run(work,setup+'sat -prove trigger 0 -set-def-inputs '
                     '-set in_q_armed 1 -set in_q_active 1 -set in_q_seen 1 '
                     '-set in_q_capture 1 -set in_q_summary_mode 0 -set in_end_window 1 '
                     '-set in_strobe_read 0 -set in_strobe_write 0 -set in_start_window 0 '
                     "-set in_reset 0 -set in_mmio_write 0 -set in_q_byte_count 32'hfffffffe "
                     '-show gold_d_byte_count -show gate_d_byte_count -show cmp_d_byte_count paired')
        if ('model found: FAIL' not in result or not re.search(r'\\cmp_d_byte_count\s+0\s+',result)
                or not re.search(r'\\gold_d_byte_count\s+-?\d+\s+fffffffe\s+',result,re.I)
                or not re.search(r'\\gate_d_byte_count\s+0\s+0\s+',result)):
            raise ValueError('negative control did not demonstrate the expected wrap: '+result[-1800:])
    ports = raw['modules']['gold']['ports']
    state = mapped['gold']
    return dict(state_vectors=len(state), state_bits=sum(state.values()), ram_bits=1024,
                next_state_map=dict(sorted(state.items())),
                original_output_bits=sum(len(v['bits']) for k,v in ports.items()
                                         if v['direction']=='output' and not k.startswith('d_')),
                source_cells=source_cells)


def compare(rtl):
    raw = rtl.read_bytes()
    if sha(raw) not in PINNED:
        raise ValueError('input must be exact audited profiler RTL')
    baseline = raw.decode()
    candidate = share_byte_increment(baseline)
    negative = replace_once(candidate,'(active && strobe) ? incremented_bytes',
                            '(active) ? incremented_bytes')
    with TemporaryDirectory(prefix='sc64-transition-') as tmp:
        work = Path(tmp)
        outcome = prove_variant(work,baseline,candidate)
        prove_variant(work,baseline,negative,bad=True)
    return dict(schema='t64.sc64-profiler-shared-increment-proof.v1',
                source_sha256=sha(raw), candidate_sha256=sha(candidate.encode()),
                negative_sha256=sha(negative.encode()),
                all_defined_current_states_and_inputs_equivalent=True,
                no_strobe_mutation_falsified=True,
                late_raw_end_negative_case=dict(old_count='0xfffffffe',baseline_next='0xfffffffe',
                                                mutated_next='0x00000000'),
                yosys=subprocess.check_output(['yosys','-V'],text=True).strip(), **outcome)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rtl',type=Path)
    print(json.dumps(compare(p.parse_args().rtl),indent=2,sort_keys=True))
