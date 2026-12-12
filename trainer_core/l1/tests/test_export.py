"""Container and export-layout tests (numpy only)."""
import numpy as np

from trainer_core.l1 import export, quant


def test_pack_w4_roundtrip_aligned_and_tail(tmp_path):
    rng = np.random.default_rng(11)
    for rows, cols in ((64, 128), (64, 72), (32, 68)):
        weight = (rng.standard_normal((rows, cols)) * 0.03).astype(np.float32)
        matrix = quant.quantize_w4(weight, allowed=(0, 1, 2, 3))
        writer = export.PackWriter({"test": True})
        writer.add_w4("mat", matrix)
        path = writer.write(tmp_path / f"pack-{rows}x{cols}.bin")
        pack = export.Pack(path)
        read = pack.w4("mat")
        assert read.exponent == matrix.exponent
        assert np.array_equal(read.codes, matrix.codes)
        assert np.array_equal(read.scales, matrix.scales)
        assert np.array_equal(read.dequant().view(np.uint32), matrix.dequant().view(np.uint32))


def test_pack_w4_stack_roundtrip(tmp_path):
    rng = np.random.default_rng(12)
    stack = np.stack([(rng.standard_normal((64, 128)) * 0.03).astype(np.float32)
                      for _ in range(3)])
    quantized = quant.quantize_w4_stack(stack, allowed=(0, 1, 2, 3))
    writer = export.PackWriter({"test": True})
    writer.add_w4_stack("stack", quantized)
    path = writer.write(tmp_path / "stack.bin")
    pack = export.Pack(path)
    read = pack.w4("stack")
    assert isinstance(read, quant.W4Stack)
    assert tuple(read.exponents) == tuple(quantized.exponents)
    assert np.array_equal(read.codes, quantized.codes)
    assert np.array_equal(read.scales, quantized.scales)


def test_pack_w8_and_f32(tmp_path):
    rng = np.random.default_rng(13)
    weight = (rng.standard_normal((29, 128)) * 0.05).astype(np.float32)
    router = quant.quantize_w8(weight)
    gains = rng.standard_normal((18, 128)).astype(np.float32)
    writer = export.PackWriter({"test": True})
    writer.add_w8("router", router)
    writer.add_f32("gains", gains)
    path = writer.write(tmp_path / "misc.bin")
    pack = export.Pack(path)
    read = pack.w8("router")
    assert np.array_equal(read.codes, router.codes)
    assert np.array_equal(read.scales, router.scales)
    assert np.array_equal(pack.f32("gains").view(np.uint32), gains.view(np.uint32))


def test_pack_engram_f16_rows(tmp_path):
    rng = np.random.default_rng(14)
    table = (rng.standard_normal((8, 32)) * 0.02).astype(np.float16)

    def writer(stream):
        stream.write(np.ascontiguousarray(table).astype(">f2").tobytes())

    pack_writer = export.PackWriter({"test": True})
    path = pack_writer.write(tmp_path / "engram.bin", engram_writer=writer,
                             engram_shape=(8, 32))
    pack = export.Pack(path)
    rows = np.asarray(pack.engram_rows(), dtype=np.float32)
    assert np.array_equal(rows, table.astype(np.float32))


def test_fixture_payload_matches_pack(tmp_path):
    rng = np.random.default_rng(15)
    weight = (rng.standard_normal((64, 128)) * 0.04).astype(np.float32)
    vectors = [(rng.standard_normal(128)).astype(np.float32) for _ in range(3)]
    meta = export.write_fixture(tmp_path, "fixture", weight, vectors)
    payload = (tmp_path / "fixture.t64f").read_bytes()
    assert payload[:8] == export.FIXTURE_MAGIC
    assert int(np.frombuffer(payload[8:12], dtype=">u4")[0]) == 64
    assert int(np.frombuffer(payload[12:16], dtype=">u4")[0]) == 128
    assert int(np.frombuffer(payload[16:20], dtype=">u4")[0]) == meta["exponent"]
    assert int(np.frombuffer(payload[20:24], dtype=">u4")[0]) == 3


def test_permute_before_quantization_changes_tiles():
    """The exporter must permute float rows, not packed codes."""
    rng = np.random.default_rng(16)
    weight = rng.standard_normal((512, 512)).astype(np.float32)
    permuted = quant.permute_interleaved_to_half_split(weight, 64)
    after_quant = quant.quantize_w4(permuted, allowed=(0, 1, 2, 3))
    pre_quant = quant.quantize_w4(weight, allowed=(0, 1, 2, 3))
    moved_codes = quant.permute_interleaved_to_half_split(pre_quant.codes, 64)
    assert not np.array_equal(after_quant.scales, pre_quant.scales)
    # Scales belong to row groups; the permutation moves rows between groups,
    # so permuting codes alone with the old scales is a different matrix.
    naive = quant.W4(moved_codes, pre_quant.scales, pre_quant.exponent).dequant()
    exact = after_quant.dequant()
    assert not np.array_equal(naive.view(np.uint32), exact.view(np.uint32))
