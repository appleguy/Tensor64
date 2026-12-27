"""Synthetic producer and reader interoperability."""

import struct
import subprocess

import numpy as np
import pytest

from n1data.matched import MatchedRows, VOCABS, _manifest
from n1data.matched_producer import TextCodec, write_shard
from n1stack.manifest import file_sha256


SOURCE = "a" * 64


def codecs():
    return {
        "klm4k": TextCodec(lambda text: [10] * len(text), lambda ids: "a" * len(ids)),
        "pyra16k": TextCodec(lambda text: [20, 21] * len(text), lambda ids: "a" * (len(ids) // 2)),
    }


def test_shared_rows_and_append(tmp_path):
    prefix = tmp_path / "prefix"
    spans = [(2, 3, b"a" * 100), (4, 0, b"a" * 100), (4, 100, b"a" * 100)]
    record = write_shard(prefix, iter(spans), codecs(), source_sha256=SOURCE, rows=1)
    prefix_sha = file_sha256(prefix / "manifest.json")
    assert _manifest(prefix, prefix_sha) == record
    assert np.load(prefix / "row_ptr.npy").tolist() == [0, 2]
    assert np.load(prefix / "members.npy").tolist() == [[2, 3, 103], [4, 0, 100]]
    framed = b"".join(struct.pack("<III", doc, start, start + len(body)) + body
                      for doc, start, body in spans[:2])
    assert record["stream_sha256"] == subprocess.check_output(
        ["zhash", "-"], input=framed
    ).decode().split()[0]

    suffix = tmp_path / "suffix"
    child = write_shard(suffix, iter(spans[2:]), codecs(), source_sha256=SOURCE,
                        rows=1, start_row=1, prefix_sha256=prefix_sha)
    assert child["source_sha256"] == SOURCE
    assert child["prefix_sha256"] == prefix_sha
    for key, size in [("klm4k", 100), ("pyra16k", 200)]:
        combined = MatchedRows(suffix, key, 2, prefix={"path": prefix, "rows": 1})
        rows = combined[:2]
        _, target, segment, pos, weight = rows[0]
        eos = VOCABS[key].eos
        assert np.flatnonzero((target == eos) & (weight == 1)).tolist() == [size - 1, 2 * size]
        assert segment[size] == -1 and weight[size] == 0
        assert segment[size + 1] == 1 and pos[size + 1] == 0
        assert int(rows[1, 4].sum()) == size


@pytest.mark.parametrize(
    "spans,change,error",
    [
        ([(0, 0, b"a" * 256)], None, "does not fit"),
        ([(0, 0, b"a")], TextCodec(lambda _: [1], lambda _: "a"), "reserved ID"),
        ([(0, 0, b"a")], TextCodec(lambda _: [7], lambda _: "b"), "round-trip"),
        ([(0, 0, b"a"), (0, 0, b"a")], None, "nonoverlapping"),
    ],
)
def test_failed_shard_is_not_published(tmp_path, spans, change, error):
    adapters = codecs()
    if change:
        adapters["pyra16k"] = change
    out = tmp_path / "failed"
    with pytest.raises(ValueError, match=error):
        write_shard(out, iter(spans), adapters, source_sha256=SOURCE, rows=1)
    assert not out.exists()
