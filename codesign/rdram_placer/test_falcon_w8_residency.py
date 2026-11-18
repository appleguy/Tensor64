import struct

import pytest

from falcon_w8_residency import prompt_work_bytes, sectors, token_table_stats


def test_token_table_checks_offsets_and_counts_guest_display_limits():
    table = struct.pack('>6I', 3, 52, 0, 3, 52, 52) + b'x' * 52
    out = token_table_stats(table, 488, 3)
    assert out['empty_pieces'] == 1
    assert out['pieces_larger_than_display_cap'] == 1
    assert out['largest_piece_bytes'] == 49
    assert out['max_raw_sector_bytes_per_displayed_piece'] == 2 * 512
    with pytest.raises(ValueError, match='extent mismatch'):
        token_table_stats(table[:-1], 488, 3)
    invalid = struct.pack('>6I', 3, 52, 0, 53, 52, 52) + b'x' * 52
    with pytest.raises(ValueError, match='descending'):
        token_table_stats(invalid, 488, 3)


def test_source_prompt_delta_and_unaligned_read():
    assert prompt_work_bytes(19) - prompt_work_bytes(1) == 243712
    assert prompt_work_bytes(24) - prompt_work_bytes(1) == 311408
    assert sectors(508, 8) == 2


def test_w8_bank_digest_and_metadata_bounds():
    from hashlib import sha256

    from falcon_w8_residency import HEADER, PARAM_BYTES, PROMPT_RECORD, align, inspect_bank

    directory, count = 256, 217
    params = directory + 32 * count
    tok = params + PARAM_BYTES
    tok_size = 8 + (32768 + 1) * 4
    prompt = tok + tok_size
    first = prompt + PROMPT_RECORD
    total = first + count
    bank = bytearray(align(total, 512))
    h = [0] * 26
    h[:4] = 1, total, 32768, 512
    h[9] = 32
    h[11:18] = directory, count, params, tok, tok_size, prompt, 1
    HEADER.pack_into(bank, 0, b'T64FHW01', *h)
    struct.pack_into('>II', bank, tok, 32768, 0)
    struct.pack_into('>I', bank, prompt + 48, 19)
    for i in range(count):
        struct.pack_into('>8I', bank, directory + 32 * i, 1, 32, 1, 1, first + i, 1, 0, 1)

    def inspect():
        return inspect_bank(bytes(bank), sha256(bank).hexdigest())

    assert inspect()['prompt_lengths'] == [19]
    with pytest.raises(ValueError, match='digest mismatch'):
        inspect_bank(bytes(bank), '0' * 64)
    struct.pack_into('>I', bank, directory + 16, first - 1)
    with pytest.raises(ValueError, match='prompt and matrix extents overlap'):
        inspect()
    struct.pack_into('>I', bank, directory + 16, first)
    struct.pack_into('>I', bank, prompt + 48, 64)
    with pytest.raises(ValueError, match='prompt length'):
        inspect()
