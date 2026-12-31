"""Solve a recurring lease layout for reply-weighted memory and pipeline deltas.

Inputs use microseconds and bytes. Each region has its own physical capacity.
Cyclic phase 0 consumes the previous tail, phase 1 is the layer body, and
phase 2 fills the next tail. The caller supplies the combined replay curve.
"""
from dataclasses import dataclass
from ortools.sat.python import cp_model


@dataclass(frozen=True)
class Region:
    name: str
    bytes: int
    move_bytes: int = 0


def solve(regions, positions, prices, history, curve, seconds=15):
    """One common address-space partition, evaluated on all reply positions.

    History maps positions to loan counts for K and V. Loan policies that
    move V are supplied with their reply-weighted crossing counts.
    """
    model = cp_model.CpModel()
    packet = prices['packet_bytes']
    # (steady landings, end-only landings, kept blocks[, early layer loads]).
    # Unpriced early loads have no feasible row and cannot earn a saving.
    curve = {key if len(key)==4 else (*key,0):value for key,value in curve.items()}
    counts = {kind:[] for kind in ('keep','ring','tail','early')}
    overhead = []
    region_vars = {}
    for region in regions:
        if region.bytes < 0:
            raise ValueError('negative region')
        max_keep = region.bytes // packet
        max_ring = region.bytes // prices['landing_bytes']
        used = model.new_bool_var(f'{region.name}.enabled')
        vars = {kind:model.new_int_var(0, max_keep if kind in ('keep','early') else max_ring,
                                      f'{region.name}.{kind}') for kind in counts}
        model.add(sum(vars.values()) >= used)
        model.add(sum(vars.values()) <= (2*max_keep+2*max_ring)*used)
        intervals = [model.new_fixed_size_interval_var(0,3,f'{region.name}.body'),
                     model.new_fixed_size_interval_var(0,1,f'{region.name}.tail-carry'),
                     model.new_fixed_size_interval_var(2,1,f'{region.name}.tail-fill'),
                     model.new_fixed_size_interval_var(1,1,f'{region.name}.layer-ahead')]
        persistent = model.new_int_var(0,region.bytes,f'{region.name}.persistent_bytes')
        model.add(persistent == vars['keep']*packet + vars['ring']*prices['landing_bytes'])
        tail = vars['tail']*prices['landing_bytes']
        model.add_cumulative(intervals,[persistent,tail,tail,vars['early']*packet],region.bytes)
        for tag,x in vars.items():
            counts[tag].append(x)
        region_vars[region.name] = vars
        overhead.append(round(region.move_bytes / prices['move_MBps']) * used * positions['replies'])
    ring,tail,kept,early = (sum(counts[tag]) for tag in ('ring','tail','keep','early'))
    k = model.new_bool_var('compact K')
    v = model.new_bool_var('compact V')
    if not history:
        model.add(k == 0)
        model.add(v == 0)
    else:
        overhead.append(sum(round(amount/prices['move_MBps'])*count
                            for amount,count in history['v_crossings'])*v)
    base_ring = prices['base_landings']
    max_kept = max((len_ for (_,_,len_,_) in curve),default=0)
    domains = sorted(curve)
    groups = {}
    for pos,weight in positions['warm_positions'].items():
        loan = tuple(history['loans'].get(pos,(0,0))) if history else (0,0)
        groups[loan] = groups.get(loan,0) + weight
    saving = []
    cpu = []
    for (kl,vl), weight in groups.items():
        real_ring = model.new_int_var(min(n for n,_,_,_ in domains),max(n for n,_,_,_ in domains),'ring')
        real_tail = model.new_int_var(0,max(t for _,t,_,_ in domains),'tail')
        real_kept = model.new_int_var(0,max_kept,'kept')
        model.add(real_ring == base_ring + ring)
        model.add(real_tail == tail)
        model.add(real_kept == kept + kl*k + vl*v)
        real_early = model.new_int_var(0,max(e for _,_,_,e in domains),'early')
        model.add(real_early == early)
        gain = model.new_int_var(min(curve.values()),max(curve.values()),'time saved')
        model.add_allowed_assignments([real_ring,real_tail,real_kept,real_early,gain],
                                      [(n,t,c,e,curve[n,t,c,e]) for n,t,c,e in domains])
        saving.append(weight*gain)
        cpu.append(weight*prices['cpu_per_saved_start_us']*real_kept)
    total = sum(saving)-sum(overhead)
    cpu_delta = sum(overhead)-sum(cpu)
    # Among same elapsed outcomes, prefer lower priced CPU work.
    max_cpu = sum(positions['warm_positions'].values())*prices['cpu_per_saved_start_us']*max_kept
    max_cpu += sum(round(x.move_bytes/prices['move_MBps'])*positions['replies'] for x in regions)
    if history:
        max_cpu += sum(round(a/prices['move_MBps'])*c for a,c in history['v_crossings'])
    model.maximize(total*(max_cpu+1)-cpu_delta)
    error = model.validate()
    if error:
        raise ValueError(error)
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=seconds
    solver.parameters.num_workers=4
    status=solver.solve(model)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        raise ValueError(f'lease fit: {solver.status_name(status)}')
    value = solver.value
    return dict(status=solver.status_name(status), net_us=value(total), cpu_delta_us=value(cpu_delta),
                move_us=value(sum(overhead)), ring=value(ring), tail=value(tail), kept=value(kept), early=value(early),
                K=bool(value(k)), V=bool(value(v)),
                regions={name:{tag:value(x) for tag,x in choice.items()} for name,choice in region_vars.items()})
