from .falcon_w8_prefill import PARAM_BYTES, first_output, read_count
from .falcon_w8_source_tick import Entry


def test_independent_prompt_sector_crossing():
    assert PARAM_BYTES == 537_344
    assert read_count(100, 308)['sector_bytes'] == 512
    crossing = read_count(400, 308)
    assert (crossing['sector_bytes'], crossing['commands'], crossing['bounce_copy_bytes']) == (1024, 1, 308)


def test_prefill_reuses_body_weights_across_rows_not_embedding():
    head = Entry(2048, 512, 1024, 2, 1024, 589824, 524288, 2048)
    body = Entry(32, 512, 32, 1, 2048, 18432, 16384, 32)
    parts = {'body': {**read_count(body.offset, body.slab_bytes), 'macs': 16384},
             'head': dict(payload_bytes=1179648, sector_bytes=1179648,
                          commands=144, bounce_copy_bytes=0, macs=1048576)}
    one = first_output([head, body], parts, 400, 1, [1], head)
    two = first_output([head, body], parts, 400, 1, [1, 1], head)
    assert two['prefill_body_and_head'] == one['prefill_body_and_head']
    assert two['prefill_embedding']['reads'] == 2
    assert two['prefill_before_token_piece']['payload_bytes'] - one['prefill_before_token_piece']['payload_bytes'] == 589824
    assert two['prefill_body_padded_macs'] == 2 * one['prefill_body_padded_macs']
    assert two['prefill_head_padded_macs'] == one['prefill_head_padded_macs']
