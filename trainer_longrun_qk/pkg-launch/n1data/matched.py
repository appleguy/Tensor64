"""Read the same ordered text members in either S1 tokenizer. No packing or tokenization."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from n1stack.manifest import file_sha256
from . import CONTEXT, VOCAB
from .corpus import TOKENIZER_SHA
from .megatron import PACKING as MEGATRON

PACKING = "s1-matched-v1"
EVIDENCE = "s1-evidence-v1"
SHORT_TURNS = "s1-short-turns-v1"
COMPASS_TURNS = "s1-compass-turns-v1"
ENGLISH_PANELS = {
    "primary": (1, 0, "a9cc05003f463381494bebe860b17a9083aa0c104b29bbc19351631362efc846"),
    "held": (2, 1, "171d3eb3762de04ddba1f157054c460ae9ae850e6dcae5d4efb54e1f146222e6"),
}


@dataclass(frozen=True)
class Vocabulary:
    sha256: str
    size: int       # assigned IDs, excluding aligned head rows
    eos: int
    lf: int
    bos: int | None = None
    pad: int = 0


COMPASS = Vocabulary(TOKENIZER_SHA, VOCAB, eos=0, lf=199, pad=VOCAB)
VOCABS = {
    "klm4k": Vocabulary("ae751ad0bb6c5ace7056bddc8ed00246cf7477583f0ac6b8217fb5f61deac91a",
                       4100, 2, 201, bos=1),
    "pyra16k": Vocabulary("1a76cdfdfd51f95b8e70a60d9e7df3074a92b0f654d0cd4b6c40d28c77edf711",
                          16384, 1, 206),
}


def vocabulary(resolved, *, compass=False):
    """The data identity, trainer and native scorer must select the same vocabulary."""
    info, env = resolved["data"], resolved["env"]
    if compass and info.get("packing") in (MEGATRON, COMPASS_TURNS):
        if env.get("T64_DENSE_ARCH") != "s1" or "T64_VOCAB_SIZE" in env:
            raise ValueError("Expected the original S1 vocabulary")
        if info["packing"] == COMPASS_TURNS and (
                resolved.get("study") != "s1-reply" or resolved.get("variant") != "compass-turns"
                or info.get("tokenizer") != "compass" or info.get("tokenizer_sha256") != COMPASS.sha256):
            raise ValueError("Expected native S1 reply turns")
        return COMPASS
    if info.get("packing") in (EVIDENCE, SHORT_TURNS):
        variant = "evidence" if info["packing"] == EVIDENCE else "short-turns"
        if (resolved.get("study") != "s1-reply" or resolved.get("variant") != variant
                or info.get("tokenizer") != "klm4k"):
            raise ValueError("KLM reply packing and study must agree")
    elif info.get("packing") != PACKING:
        if "T64_VOCAB_SIZE" in env:
            raise ValueError("Alternate S1 vocabulary requires matched data")
        return None
    vocab = VOCABS.get(info.get("tokenizer"))
    if (not vocab or info.get("tokenizer_sha256") != vocab.sha256 or env.get("T64_DENSE_ARCH") != "s1"
            or env.get("T64_VOCAB_SIZE") != str(vocab.size)):
        raise ValueError("Resolved model and matched tokenizer disagree")
    return vocab


def _manifest(folder, expected):
    manifest = folder / "manifest.json"
    if file_sha256(manifest) != expected:
        raise ValueError("Matched manifest changed")
    record = json.loads(manifest.read_bytes())
    files = {"row_ptr.npy", "members.npy"} | {
        f"{key}.{part}.npy" for key in VOCABS for part in ("ids", "lengths")}
    if (record.get("format") != PACKING or record.get("tokenizers") != {k: v.sha256 for k, v in VOCABS.items()}
            or type(record.get("rows")) is not int or record["rows"] <= 0
            or set(record.get("files", {})) != files
            or not all(re.fullmatch("[a-f0-9]{64}", str(item)) for item in (
                record.get("source_sha256"), record.get("stream_sha256"), *record["files"].values()))):
        raise ValueError("Expected matched S1 maps, source, stream and array digests")
    return record


def bind(resolved, spec, parent_step=None):
    """A new shard never rewrites the prefix or its one reserved update."""
    key = spec["tokenizer"]
    info = resolved["data"]
    if (key not in VOCABS or not Path(spec["path"]).is_absolute()
            or resolved["env"].get("T64_DENSE_ARCH") != "s1" or info["context"] != CONTEXT
            or info["global_rows"] != 64 or "distillation" in resolved or info.get("splice")
            or resolved.get("variant", "ce") != "ce"):
        raise ValueError("Expected an unspliced S1 matched CE arm")
    folder = Path(spec["path"])
    record = _manifest(folder, spec["manifest_sha256"])
    data = dict(context=CONTEXT, global_rows=64, micro_rows=info["micro_rows"],
                packing=PACKING, path=str(folder), order="manifest-order", carry=0,
                tokenizer=key, tokenizer_sha256=VOCABS[key].sha256)
    if "join_contiguous" in spec:
        if spec["join_contiguous"] is not True:
            raise ValueError("Expected join_contiguous=true or the default independent members")
        data["join_contiguous"] = True
    start = 0
    if "repeat_once" in spec:
        # Keep the parent's next batch byte-for-byte. Then expose only the
        # previously trained rows once more, in their original order.
        physical = record["rows"]
        batch = data["global_rows"]
        used = physical - batch
        if (spec["repeat_once"] is not True or not parent_step or used <= 0
                or resolved["data_sha"] != spec["manifest_sha256"]
                or vocabulary(resolved) != VOCABS[key] or info.get("prefix")
                or data["path"] != info["path"] or record.get("prefix_sha256") is not None
                or info.get("join_contiguous") != data.get("join_contiguous")
                or (info.get("repeat_rows", parent_step * batch) != used)
                or not used <= parent_step * batch < resolved["looks"][-1] * batch
                or resolved["looks"][-1] * batch > 2 * used):
            raise ValueError("Replay needs the unchanged parent pack, one reserved batch and at most two passes")
        data["repeat_rows"] = used
    elif parent_step is not None:
        if (vocabulary(resolved) != VOCABS[key] or info.get("prefix") or info.get("repeat_rows")
                or info.get("join_contiguous") != data.get("join_contiguous")
                or record.get("prefix_sha256") != resolved["data_sha"]):
            raise ValueError("Expected a continuation of the same tokenizer and prefix")
        start = (parent_step + 1) * data["global_rows"]
        prefix = _manifest(Path(info["path"]), resolved["data_sha"])
        if prefix["rows"] != start or prefix["source_sha256"] != record["source_sha256"]:
            raise ValueError("Expected the original matched source and one reserved batch")
        data["prefix"] = dict(path=info["path"], manifest_sha256=resolved["data_sha"], rows=start)
    elif record.get("prefix_sha256") is not None:
        raise ValueError("A suffix requires its pinned parent")
    total = start + record["rows"] + data.get("repeat_rows", 0)
    if record.get("start_row") != start or total % data["global_rows"]:
        raise ValueError("Matched rows must continue at the next complete batch")
    if total < resolved["looks"][-1] * data["global_rows"]:
        raise ValueError("Matched source exhausted before planned stop")
    if parent_step is None and resolved["looks"][-1] == 8192 and total != (8192 + 1) * 64:
        raise ValueError("The 8192-step prefix needs exactly one untrained batch")
    resolved.update(data=data, data_sha=spec["manifest_sha256"], variant="ce")
    resolved["env"]["T64_VOCAB_SIZE"] = str(VOCABS[key].size)


def verify(folder, resolved):
    """Verify shared provenance and this arm's two arrays once before training."""
    info = resolved["data"]
    vocab = vocabulary(resolved)
    ce = resolved.get("variant") == "ce" and "distillation" not in resolved
    if "join_contiguous" in info and (not ce or info["join_contiguous"] is not True):
        raise ValueError("Joined context requires CE, not the independent-member teacher cache")
    kd = (resolved.get("variant") == "klm-kd" and resolved.get("distillation")
          and vocab == VOCABS["klm4k"] and not info.get("prefix")
          and resolved["looks"] == [256] and not resolved.get("lineage"))
    if (folder != Path(info["path"]) or info.get("splice") or not (ce or kd)
            or info.get("context") != CONTEXT or info["global_rows"] != 64):
        raise ValueError("Expected matched S1 CE data or its KLM distillation prefix")
    prefix = info.get("prefix")
    shards = ([prefix] if prefix else []) + [dict(path=str(folder), manifest_sha256=resolved["data_sha"])]
    rows, previous, source = 0, None, None
    for part in shards:
        root = Path(part["path"])
        rec = _manifest(root, part["manifest_sha256"])
        if (rec.get("start_row") != rows or rec.get("prefix_sha256") != previous
                or rec["rows"] != part.get("rows", rec["rows"]) or rec["rows"] % info["global_rows"]
                or (source and rec["source_sha256"] != source)):
            raise ValueError("Matched prefix, source or row cursor differs")
        key = info["tokenizer"]
        for name in ("row_ptr.npy", "members.npy", f"{key}.ids.npy", f"{key}.lengths.npy"):
            if file_sha256(root / name) != rec["files"][name]:
                raise ValueError(f"Matched array differs from manifest: {name}")
        rows += rec["rows"]
        previous, source = part["manifest_sha256"], rec["source_sha256"]
    if "repeat_rows" in info:
        used = info["repeat_rows"]
        if (not ce or prefix or not resolved.get("lineage") or type(used) is not int
                or used != rows - info["global_rows"] or used <= 0
                or not used <= resolved["lineage"]["parent_step"] * info["global_rows"]
                < resolved["looks"][-1] * info["global_rows"] <= 2 * used):
            raise ValueError("Replay exceeds the pinned training rows or lacks a matched parent")
    return dict(manifest_sha=previous, train_sha=rec["files"][f"{key}.ids.npy"], rows=rows,
                full_hash=True, packing=PACKING, tokenizer_sha256=VOCABS[key].sha256,
                files=rec["files"], stream_sha256=rec["stream_sha256"])


class MatchedRows:
    """Map only IDs and offsets. Expand the requested rows to the native five planes."""
    def __init__(self, folder, key, rows, prefix=None, *, join_contiguous=False, repeat_rows=0):
        def read(name, dtype, shape):
            a = np.load(Path(folder) / name, mmap_mode="r", allow_pickle=False)
            if a.dtype != np.dtype(dtype) or a.shape != shape or not a.flags.c_contiguous:
                raise ValueError(f"Wrong matched array geometry: {name}")
            return a

        self.vocab = VOCABS[key]
        if not 0 <= repeat_rows < rows or (prefix and repeat_rows):
            raise ValueError("Replay must stay inside the original training rows")
        self.repeat_rows = repeat_rows
        self.prefix = (MatchedRows(prefix["path"], key, prefix["rows"], join_contiguous=join_contiguous)
                       if prefix else None)
        self.start = len(self.prefix) if prefix else 0
        rows -= self.start
        self.ids = read(f"{key}.ids.npy", "<u2", (rows, CONTEXT))
        self.ptr = read("row_ptr.npy", "<u4", (rows + 1,))
        members = int(self.ptr[-1])
        if self.ptr[0] or np.any(self.ptr[1:] <= self.ptr[:-1]):
            raise ValueError("Expected ordered, nonempty matched rows")
        spans = read("members.npy", "<u4", (members, 3))
        self.context_spans = spans if join_contiguous else None
        self.last_end = tuple(spans[-1, [0, 2]])
        if self.prefix and tuple(spans[0, :2]) < self.prefix.last_end:
            raise ValueError("Matched suffix repeats a source span from the prefix")
        self.lengths = read(f"{key}.lengths.npy", "<u2", (members,))

    def __len__(self):
        return self.start + len(self.ids) + self.repeat_rows

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise ValueError("Read contiguous matched batches in order")
        lo, hi, _ = key.indices(len(self))
        if self.repeat_rows and hi > len(self.ids):
            split = len(self.ids)
            if lo >= split:
                return self[lo - split:hi - split]
            return np.concatenate((self[lo:split], self[:hi - split]))
        if lo < self.start:
            if hi <= self.start:
                return self.prefix[lo:hi]
            return np.concatenate((self.prefix[lo:self.start], self[self.start:hi]))
        lo, hi = lo - self.start, hi - self.start
        n = max(0, hi - lo)
        out = np.zeros((n, 5, CONTEXT), dtype="<i2")
        if not n:
            return out
        x, y, seg, pos, mask = out.transpose(1, 0, 2)
        ptr = self.ptr[lo:hi + 1].astype(np.int64)
        lengths = self.lengths[ptr[0]:ptr[-1]]
        ends = np.cumsum(lengths, dtype=np.int64)
        limits = ends[ptr[1:] - ptr[0] - 1]
        starts = np.r_[0, limits[:-1]]
        widths = limits - starts
        if np.any(lengths < 2) or np.any(widths > CONTEXT):
            raise ValueError("Matched member missing content or crossing a row")
        # Member lengths include the terminal EOS. Never infer a boundary from a text ID.
        r = np.repeat(np.arange(n), np.diff(ptr))
        end = np.zeros_like(x, dtype=bool)
        terminal = ends - starts[r] - 1
        end[r, terminal] = True
        columns = np.arange(CONTEXT, dtype=np.int16)
        pad = columns >= widths[:, None]
        v = self.vocab
        ids = self.ids[lo:hi]
        if (np.any(ids >= v.size) or np.any((ids == v.pad) != pad)
                or np.any((ids == v.eos) != end) or (v.bos is not None and np.any(ids == v.bos))):
            raise ValueError("Matched token IDs or EOS/PAD disagree with member lengths")
        live = ~(end | pad)
        x[:] = ids
        y[:, :-1] = np.where(live[:, :-1], ids[:, 1:], v.pad)
        if self.context_spans is not None:
            # Form y before compacting. Keep each original EOS target and never
            # predict the next member's first token. Remove only the inactive
            # separator input so lexical history sees adjacent content IDs.
            spans = self.context_spans[ptr[0]:ptr[-1]]
            join = ((r[:-1] == r[1:]) & (spans[:-1, 0] == spans[1:, 0])
                    & (spans[:-1, 2] == spans[1:, 1]))
            keep = ~pad
            keep[r[:-1][join], terminal[:-1][join]] = False
            dest = columns < keep.sum(axis=1, keepdims=True)
            # Boolean gathers preserve order, with equal counts per row.
            for plane, fill in ((x, v.pad), (y, v.pad), (end, False)):
                plane[dest] = plane[keep]
                plane[~dest] = fill
            live = dest & ~end
        mask[:] = live
        seg[:] = np.where(live, np.cumsum(end, axis=1), -1)
        offsets = np.maximum.accumulate(np.where(end, columns + 1, 0), axis=1)
        pos[:] = np.where(live, columns - offsets, 0)
        return out
