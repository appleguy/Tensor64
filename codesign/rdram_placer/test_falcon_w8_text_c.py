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


def test_visitor_validates_entire_input_then_honors_early_stop():
    import ctypes as c

    visitor = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_uint, c.c_uint, c.c_int64)
    with TemporaryDirectory() as out:
        dll = load(out)
        dll.fw8_text_visit.argtypes = [c.c_char_p, c.c_uint, visitor, c.c_void_p]
        calls = []

        @visitor
        def reject(_ctx, start, count, literal):
            calls.append((start, count, literal))
            return 0

        assert dll.fw8_text_visit(b"ok\xc0\x80", 4, reject, None) == 1
        assert calls == []
        assert dll.fw8_text_visit(b"a!1", 3, reject, None) == 3
        assert calls == [(0, 1, -1)]
