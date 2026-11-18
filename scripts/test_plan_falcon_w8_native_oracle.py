import struct

import pytest

from scripts import plan_falcon_w8_native_oracle as native


def fixture():
    expected = {'context': 64, 'max_prompt': 1, 'prompt_index': 1, 'prompt_ids': [709],
                'prompt_label': 'foo'}
    text = ('T64BENCH,SMOL_INIT,ctx=64,max_prompt=1,heap_used=0,rdram=8388608\n'
            'T64BENCH,SMOL_PROMPT,index=1,tokens=1,label=foo\n')
    for i in range(32):
        text += f'T64BENCH,SMOL_TOKEN,n={i},id=42,pos={i+1},logit_milli=-42,hex=\n'
        text += f'T64BENCH,FALCON_TOKEN,n={i},id=42,logits_crc=123abcd0\n'
    text += ('T64BENCH,SMOL_TEXT_DONE,generated=32,prompt_tokens=1\n'
             'T64BENCH,SMOL_RUN_DONE,1\n')
    return expected, text.encode()


def test_context_and_mirrored_token_ids_are_required():
    plan, log = fixture()
    assert native.verify(plan, log).splitlines()[-1] == '31 42 123abcd0'
    for bad in (log.replace(b'ctx=64', b'ctx=96'), log.replace(b'id=42,pos=1', b'id=43,pos=1', 1),
                log.replace(b'generated=32', b'generated=31'), log[:-1],
                log + b'T64BENCH,SMOL_RUN_DONE,1\n'):
        with pytest.raises(ValueError):
            native.verify(plan, bad)


def test_plan_context_independent_of_token_count(monkeypatch):
    monkeypatch.setattr(native, 'entries', lambda _: None)
    bank = bytearray(256 + native.PROMPT_BYTES)
    struct.pack_into('>II', bank, 72, 256, 1)
    bank[256:259] = b'foo'
    struct.pack_into('>II', bank, 304, 1, 709)
    plan = native.plan(bank, 0, 1)
    assert plan['prompt_ids'] == (709,)
    assert '-DT64_SMOL_MAX_CTX=64' in plan['compiler_argv_template']
    assert '-DT64_SMOL_MAX_NEW=32' in plan['compiler_argv_template']
    with pytest.raises(ValueError):
        native.plan(bank, 4, 1)
