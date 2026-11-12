"""G3 256-position pipelined attention, with opaque RSP commands."""
from .event_ir import Lease

SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline'


def pipeline(b, prefix, dependency, *, depth=2):
    if depth not in (2, 3, 4, 8):
        raise ValueError("G3 head runahead depth must be 2, 3, 4 or 8")
    cpu = dependency
    queue = dependency
    keys = {}
    values = []

    def add(name, resource, deps, kind, **kw):
        return b.add(prefix + '.' + name, resource, deps=deps, kind=kind, source=SOURCE, **kw)

    def submit_key(h, previous):
        nonlocal queue
        issue = add(f'key{h}.submit', 'cpu', (previous,), 'rsp_submit')
        raw = f'{prefix}.key{h}.raw@0'
        queue = add(f'key{h}.half0', 'rsp', (issue, queue), 'rsp_command_opaque', writes=(raw,))
        queue = add(f'key{h}.execute', 'rsp', (issue, queue), 'rsp_command_opaque', writes=(raw,))
        sync = add(f'key{h}.syncpoint', 'cpu', (issue,), 'rsp_syncpoint_issue')
        return sync, queue, raw, issue

    for h in range(depth):
        keys[h] = submit_key(h, cpu)
        cpu = keys[h][0]
    for h in range(8):
        sync, done, raw, issued = keys[h]
        wait = add(f'key{h}.wait', (), (cpu, sync, done), 'rsp_syncpoint_wait')
        inv = add(f'key{h}.invalidate', 'cpu', (wait,), 'cache_invalidate', reads=(raw,), size=256 * 4)
        unpack = add(f'key{h}.unpack', 'cpu', (inv,), 'unpack_dots', reads=(raw,), size=256 * 4)
        b.extra_leases.append(Lease(f'{prefix}.key{h}.raw', 0, issued, unpack))
        cpu = unpack
        if h + depth < 8:
            keys[h + depth] = submit_key(h + depth, cpu)
            cpu = keys[h + depth][0]
        weights = f'{prefix}.weights{h}@0'
        cpu = add(f'softmax{h}', 'cpu', (cpu,), 'ordered_softmax_quant', writes=(weights,))
        weight_start = cpu
        cpu = add(f'weights{h}.writeback', 'cpu', (cpu,), 'cache_writeback', reads=(weights,), size=256 * 2)
        cpu = add(f'value{h}.submit', 'cpu', (cpu,), 'rsp_submit')
        first, second = (f'{prefix}.value{h}.{half}@0' for half in ('first', 'second'))
        queue = add(f'value{h}.half0', 'rsp', (cpu, queue), 'rsp_command_opaque', reads=(weights,), writes=(first,))
        queue = add(f'value{h}.execute', 'rsp', (cpu, queue), 'rsp_command_opaque', reads=(weights,), writes=(second,))
        b.extra_leases.append(Lease(f'{prefix}.weights{h}', 0, weight_start, queue))
        values.append((queue, first, second, cpu))
        cpu = add(f'value{h}.flush', 'cpu', (cpu,), 'rsp_flush')
    sync = add('value.syncpoint', 'cpu', (cpu,), 'rsp_syncpoint_issue')
    cpu = add('value.wait', (), (sync, values[-1][0]), 'rsp_syncpoint_wait')
    cpu = add('value.first_invalidate', 'cpu', (cpu,), 'cache_invalidate', size=8 * 64 * 4,
              reads=tuple(first for _, first, _, _ in values))
    cpu = add('value.second_invalidate', 'cpu', (cpu,), 'cache_invalidate', size=8 * 64 * 4,
              reads=tuple(second for _, _, second, _ in values))
    for h in range(8):
        done, first, second, issued = values[h]
        cpu = add(f'value{h}.unpack_first', 'cpu', (cpu,), 'unpack_dots', reads=(first,), size=64 * 4)
        first_end = cpu
        cpu = add(f'value{h}.unpack_second', 'cpu', (cpu,), 'unpack_dots', reads=(second,), size=64 * 4)
        b.extra_leases.extend((Lease(f'{prefix}.value{h}.first', 0, issued, first_end),
                               Lease(f'{prefix}.value{h}.second', 0, issued, cpu)))
        cpu = add(f'value{h}.reduce', 'cpu', (cpu,), 'checked_ordered_add')
    return add('finish', 'cpu', (cpu,), 'attention_finish')
