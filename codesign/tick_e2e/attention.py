"""G3 256-position pipelined attention, with opaque RSP commands."""
from .event_ir import Lease

SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline'


def pipeline(b, prefix, dependency):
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
        queue = add(f'key{h}.execute', 'rsp', (issue, queue), 'rsp_command_opaque', writes=(raw,))
        sync = add(f'key{h}.syncpoint', 'cpu', (issue,), 'rsp_syncpoint_issue')
        return sync, queue, raw

    keys[0] = submit_key(0, cpu)
    keys[1] = submit_key(1, keys[0][0])
    cpu = keys[1][0]
    for h in range(8):
        sync, done, raw = keys[h]
        wait = add(f'key{h}.wait', (), (cpu, sync, done), 'rsp_syncpoint_wait')
        inv = add(f'key{h}.invalidate', 'cpu', (wait,), 'cache_invalidate', reads=(raw,))
        unpack = add(f'key{h}.unpack', 'cpu', (inv,), 'unpack_dots', reads=(raw,))
        b.extra_leases.append(Lease(f'{prefix}.key{h}.raw', 0, done, unpack))
        cpu = unpack
        if h + 2 < 8:
            keys[h + 2] = submit_key(h + 2, cpu)
            cpu = keys[h + 2][0]
        cpu = add(f'softmax{h}', 'cpu', (cpu,), 'ordered_softmax_quant')
        cpu = add(f'weights{h}.writeback', 'cpu', (cpu,), 'cache_writeback')
        cpu = add(f'value{h}.submit', 'cpu', (cpu,), 'rsp_submit')
        queue = add(f'value{h}.execute', 'rsp', (cpu, queue), 'rsp_command_opaque')
        values.append(queue)
        cpu = add(f'value{h}.flush', 'cpu', (cpu,), 'rsp_flush')
    sync = add('value.syncpoint', 'cpu', (cpu,), 'rsp_syncpoint_issue')
    cpu = add('value.wait', (), (sync, values[-1]), 'rsp_syncpoint_wait')
    cpu = add('value.first_invalidate', 'cpu', (cpu,), 'cache_invalidate')
    cpu = add('value.second_invalidate', 'cpu', (cpu,), 'cache_invalidate')
    for h in range(8):
        cpu = add(f'value{h}.unpack_first', 'cpu', (cpu,), 'unpack_dots')
        cpu = add(f'value{h}.unpack_second', 'cpu', (cpu,), 'unpack_dots')
        cpu = add(f'value{h}.reduce', 'cpu', (cpu,), 'checked_ordered_add')
    return add('finish', 'cpu', (cpu,), 'attention_finish')
