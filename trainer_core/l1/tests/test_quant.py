"""Unit tests for the fixed-point primitives (numpy, no torch)."""
import numpy as np
import pytest

from trainer_core.l1 import quant


def test_pack_roundtrip_aligned_and_tail():
    rng = np.random.default_rng(1)
    for rows, cols in ((64, 128), (64, 72), (64, 68), (512, 64), (16, 192)):
        codes = rng.integers(-8, 8, (rows, cols), dtype=np.int8)
        blob = quant.pack_codes(codes)
        back = quant.unpack_codes(blob, rows, cols)
        assert np.array_equal(codes, back), (rows, cols)


def test_pack_offset_binary_matches_get_code():
    rng = np.random.default_rng(2)
    rows, cols = 24, 136
    codes = rng.integers(-8, 8, (rows, cols), dtype=np.int8)
    blob = np.frombuffer(quant.pack_codes(codes), dtype=np.uint8)
    full_groups, tail = divmod(cols, 64)
    for r in range(rows):
        for c in range(cols):
            group, within = divmod(c, 64)
            if group < full_groups:
                p = (group * (rows // 8) + r // 8) * 256 + (within // 4) * 16 + (r % 8) * 2
            else:
                base = full_groups * (rows // 8) * 256
                p = base + (r // 8) * (tail * 4) + (within // 4) * 16 + (r % 8) * 2
            word = (int(blob[p]) << 8) | int(blob[p + 1])
            code = ((word >> (4 * (c % 4))) & 15) - 8
            assert code == codes[r, c], (r, c)


def test_w4_dequant_matches_codes_times_scales():
    rng = np.random.default_rng(3)
    weight = (rng.standard_normal((64, 128)) * 0.02).astype(np.float32)
    matrix = quant.quantize_w4(weight, allowed=(0, 1, 2, 3))
    dequant = matrix.dequant()
    effective = matrix.scales.astype(np.float32) * np.float32(2 ** matrix.exponent) / np.float32(32768)
    rebuilt = np.zeros_like(dequant)
    for group in range(matrix.scales.shape[0]):
        start = group * 64
        stop = min(128, start + 64)
        row_scale = np.repeat(effective[group], 8)
        rebuilt[:, start:stop] = matrix.codes[:, start:stop] * row_scale[:, None]
    assert np.array_equal(dequant.view(np.uint32), rebuilt.view(np.uint32))
    assert np.all(np.abs(dequant - weight) <= 0.5 * effective.max() * 1.001)


def test_gemv_q6_matches_scalar_reference():
    rng = np.random.default_rng(4)
    for exponent in (0, 1, 2):
        weight = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
        matrix = quant.quantize_w4(weight, exponent=exponent, allowed=(0, 1, 2, 3))
        x = (rng.standard_normal(128) * 0.7).astype(np.float32)
        codes, scale = quant.quantize_act(x)
        got = quant.gemv_q6(matrix.codes, matrix.scales, exponent, codes)
        want = []
        for row in range(64):
            total = 0
            for group in range(2):
                dot = sum(int(matrix.codes[row, group * 64 + j]) *
                          int(codes[group * 64 + j]) for j in range(64))
                product = dot * int(matrix.scales[group, row // 8])
                if exponent <= 9:
                    total += product // (1 << (9 - exponent))
                else:
                    total += product * (1 << (exponent - 9))
            want.append(total)
        assert np.array_equal(got, np.asarray(want, dtype=np.int32))


def test_w4_exponent_rejection():
    weight = np.full((8, 64), 8.0, dtype=np.float32)
    with pytest.raises(quant.UnsupportedExponent):
        quant.quantize_w4(weight, allowed=(0,))
    matrix = quant.quantize_w4(weight, allowed=(0, 1))
    assert matrix.exponent == 1


def test_quantize_act_saturation_and_floor():
    x = np.zeros(64, dtype=np.float32)
    codes, scale = quant.quantize_act(x)
    assert scale == np.float32(1e-8 / 8191)
    assert np.all(codes == 0)
    y = np.full(64, 1e6, dtype=np.float32)
    codes, scale = quant.quantize_act(y)
    assert int(codes.max()) == 8191


def test_quantize_kv_conventions():
    codes, scale = quant.quantize_kv(np.zeros(64, dtype=np.float32))
    assert scale == 1.0
    assert np.all(codes == 0)
    tiny = np.full(64, 1e-30, dtype=np.float32)
    codes, scale = quant.quantize_kv(tiny)
    assert scale == np.float32(2.0 ** -14)
    assert np.all(codes == 0)
    rng = np.random.default_rng(5)
    v = (rng.standard_normal(64) * 3).astype(np.float32)
    codes, scale = quant.quantize_kv(v)
    assert quant.f16_round(scale) == scale
    assert np.abs(codes.astype(np.float32) * scale - v).max() <= scale * 0.5 + 1e-6


def test_quantize_q_division():
    rng = np.random.default_rng(6)
    q = (rng.standard_normal(64) * 0.3).astype(np.float32)
    codes, scale = quant.quantize_q(q)
    assert scale == np.float32(max(1e-8, np.abs(q).max()) / 8191)
    assert np.array_equal(codes, np.clip(np.rint(q / scale), -8191, 8191).astype(np.int16))


def test_permutation_is_headwise_row_permutation_and_rope_exact():
    rng = np.random.default_rng(7)
    weight = rng.standard_normal((512, 512)).astype(np.float32)
    permuted = quant.permute_interleaved_to_half_split(weight, 64)
    original_blocks = weight.reshape(8, 64, 512)
    permuted_blocks = permuted.reshape(8, 64, 512)
    for head in range(8):
        assert sorted(map(tuple, permuted_blocks[head])) == sorted(map(tuple, original_blocks[head]))
    cos, sin = quant.rope_tables(4)
    x = rng.standard_normal(512).astype(np.float32)
    for pos in range(4):
        a = weight.dot(x).reshape(8, 64)
        g = permuted.dot(x).reshape(8, 64)
        c, s = cos[pos], sin[pos]
        trainer = np.empty_like(a)
        trainer[:, 0::2] = a[:, 0::2] * c - a[:, 1::2] * s
        trainer[:, 1::2] = a[:, 1::2] * c + a[:, 0::2] * s
        guest = np.empty_like(g)
        guest[:, :32] = g[:, :32] * c - g[:, 32:] * s
        guest[:, 32:] = g[:, 32:] * c + g[:, :32] * s
        assert np.array_equal(guest[:, :32].view(np.uint32), trainer[:, 0::2].view(np.uint32))
        assert np.array_equal(guest[:, 32:].view(np.uint32), trainer[:, 1::2].view(np.uint32))


def test_attention_fixed_matches_guest_loop():
    rng = np.random.default_rng(8)
    length = 13
    q = (rng.standard_normal((length, 8, 64)) * 0.4).astype(np.float32)
    k = (rng.standard_normal((length, 4, 64)) * 0.4).astype(np.float32)
    v = (rng.standard_normal((length, 4, 64)) * 0.4).astype(np.float32)

    def run_heads(values, quantizer, dtype):
        out = np.empty(values.shape, dtype=dtype)
        scales = np.empty(values.shape[:-1], dtype=np.float32)
        for index in np.ndindex(values.shape[:-1]):
            out[index], scales[index] = quantizer(values[index])
        return out, scales

    qc, qs = run_heads(q, quant.quantize_q, np.int16)
    kc, ks = run_heads(k, quant.quantize_kv, np.int8)
    vc, vs = run_heads(v, quant.quantize_kv, np.int8)
    batched = quant.attention_fixed(qc, qs, kc, ks, vc, vs)
    for t in range(length):
        one = quant.attention_guest(qc[t], qs[t], kc[:t + 1], ks[:t + 1],
                                    vc[:t + 1], vs[:t + 1])
        assert np.array_equal(one.view(np.uint32), batched[t].view(np.uint32))


def test_attention_fixed_rejects_bad_mask():
    length = 4
    qc = np.zeros((length, 8, 64), dtype=np.int16)
    qs = np.ones((length, 8), dtype=np.float32)
    kc = np.zeros((length, 4, 64), dtype=np.int8)
    ks = np.ones((length, 4), dtype=np.float32)
    vc = np.zeros((length, 4, 64), dtype=np.int8)
    vs = np.ones((length, 4), dtype=np.float32)
    with pytest.raises(quant.QuantError):
        quant.attention_fixed(qc, qs, kc, ks, vc, vs, np.ones((2, 2), dtype=bool))
