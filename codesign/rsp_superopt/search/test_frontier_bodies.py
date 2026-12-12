"""HOST differential. This does not certify either ROM performance or emulator behavior."""
from itertools import islice

from codesign.rsp_superopt.search import frontier_runner as fr, int8_body, rewrite


def run(assembly, tile, fmt="int4"):
    initial = tile.initial("batch")
    if fmt == "int8":
        initial = fr.int8_image(tile, initial)
    target = fr.Target("batch", assembly, [fr.encode(op, i) for i, op in enumerate(assembly)],
                       fr.incumbent("batch").source_sha256)
    return fr.rsp_equiv.execute(fr.image(target), initial).dmem


def test_vmudl_breaks_recurrence():
    tile = next(t for t in fr.tiles(1996, 1) if t.label == "extreme-w0-x-8191-s0")
    reference = fr.incumbent("batch").assembly
    assert run(reference, tile) == tile.expected("batch")
    assert run(rewrite.rejected_longacc(reference), tile) != tile.expected("batch")


def test_widened_input_reference():
    source = fr.incumbent("batch").assembly
    asm = int8_body.body(source)
    assert len(asm) == 202
    for tile in islice(fr.tiles(1996, 4), 72):
        assert run(asm, tile, "int8") == fr.patched_expected(tile, "int8")
