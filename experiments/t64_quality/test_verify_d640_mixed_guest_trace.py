import pytest

from experiments.t64_quality import verify_d640_mixed_guest_trace as v


def data():
    prefix = [v.BUILD+'id=mixed', v.GUARD+'checks=255,heap=ok,stack=ok']
    build = [v.TOKEN+f'index={i},input={100+i},id={101+i},crc={i:08x}' for i in range(128)]
    suffix = [v.PATH+'packed_calls=19890',
              v.DONE+'tokens=128,prompt=128,kv_positions=255,rdram_highwater_bytes=8000000,'
              'heap_peak_used_bytes=5000000,transfers=5100,synthetic=0', v.PASS]
    expected = '\n'.join(f'{i} {100+i} {101+i} {i:08x} 0 0 0 0 0' for i in range(128))
    return prefix+build+suffix, expected


def test_accept_content_only():
    log,expected = data()
    r=v.compare('\n'.join(log),expected,'mixed',19890)
    assert r['tokens_exact']==128 and not r['physical_provenance_verified'] and not r['timing_verified']


@pytest.mark.parametrize('mutate', [
    lambda x:x[:-1],  # no terminal pass
    lambda x:x[:-7]+x[-6:],  # missing token
    lambda x:x[:-2]+x[-3:],  # duplicate packed-path row
    lambda x:x+['ERROR,bad'],  # error after PASS
    lambda x:x[:2]+[x[2].replace('crc=00000000','crc=000000ff')]+x[3:],
    lambda x:[x[0].replace('mixed','different')]+x[1:],
    lambda x:x[:2]+[x[3],x[2]]+x[4:],
    lambda x:x[:-3]+[x[-3].replace('19890','0')]+x[-2:],
    lambda x:x[:-2]+[x[-2].replace('5100','5099')]+x[-1:],
])
def test_reject_incomplete_or_mismatched_capture(mutate):
    log,expected=data()
    with pytest.raises(ValueError):
        v.compare('\n'.join(mutate(log)),expected,'mixed',19890)
