from tempfile import TemporaryDirectory

from codesign.rdram_placer.falcon_w8_text_c import load, segment


def test_segment_literal_first_digits_and_bounds():
    with TemporaryDirectory() as out:
        dll = load(out)
        data = b"x\\itemize12, y"
        rc, spans, n = segment(dll, data)
        assert rc == 0 and n == len(spans)
        assert [data[s:s + l] for s, l, lit in spans if lit < 0][:4] == [b"x", b"ize", b"1", b"2"]
        assert any(lit >= 0 for _, _, lit in spans)
        assert segment(dll, b"\xc0\x80")[0] == 1
        assert segment(dll, b"a" * 1025)[0] == 2
        assert segment(dll, data, 1)[0:3:2] == (3, 0)
