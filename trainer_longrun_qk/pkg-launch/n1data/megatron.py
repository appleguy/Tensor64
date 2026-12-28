"""N1 binding for the upstream Megatron-Core GPT pretraining dataset.

Only the CPU data preparation and training environments need Megatron.
No sample builder, document shuffle or bin-packing algorithm lives here.
"""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import CONTEXT, VOCAB, X, Y, SEGMENT, POSITION, SUPERVISION

VERSION = "0.21.0"
PACKING = "megatron-core-gpt-v1"


class TokenIds:
    """Megatron tokenizer metadata for the already-tokenized, pinned N1 source."""
    vocab_size = VOCAB
    eod = eos = 0
    pad = VOCAB  # out of vocabulary. Zero is a supervised EOS target.
    unique_identifiers = dict(name="N1", vocab_size=vocab_size, eod=eod, pad=pad)


def check_version():
    if version("megatron-core") != VERSION:
        raise ValueError("use the release-pinned Megatron-Core version")


def index_documents(prefix: Path, documents):
    """Write complete EOS-terminated documents with the native index writer."""
    check_version()
    from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder

    binary, index = Path(str(prefix) + ".bin"), Path(str(prefix) + ".idx")
    if binary.exists() or index.exists() or binary.is_symlink() or index.is_symlink():
        raise FileExistsError(prefix)
    writer = IndexedDatasetBuilder(str(binary), dtype=np.uint16)
    count = tokens = 0
    for doc in documents:
        doc = np.asarray(doc)
        if (doc.ndim != 1 or doc.dtype.kind not in "iu" or len(doc) < 3 or doc[-1] != 0
                or doc[:-1].min() <= 0 or doc.max() >= VOCAB):
            raise ValueError("expected a complete pre-tokenized N1 document and a single EOS")
        writer.add_document(doc, [len(doc)])
        count += 1
        tokens += len(doc)
    writer.finalize(str(index))
    return dict(documents=count, tokens=tokens)


def checked_options(options):
    required = dict(reset_position_ids=True, reset_attention_mask=True, eod_mask_loss=True,
                    inter_document_masking=True, add_extra_token_to_sequence=True)
    settings = dict(required, mmap_bin_files=True, mid_level_dataset_surplus=0., create_attention_mask=False)
    if options is None:
        return settings
    if (not isinstance(options,dict) or set(options) != set(settings)
            or any(type(options[k]) is not type(v) for k,v in settings.items())
            or not all(options[k] for k in required) or not 0 <= options["mid_level_dataset_surplus"] <= .005):
        raise ValueError("invalid packing flags or disabled document safeguards")
    return options


def build_dataset(prefixes, samples, *, cache, seed, options=None):
    """Use one seeded training-only blend. Reject a second epoch even for one source."""
    check_version()
    from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
    from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder

    if (len(prefixes) != len(samples) or not samples or any(type(n) is not int or n <= 0 for n in samples)
            or len(set(prefixes)) != len(prefixes)):
        raise ValueError("one positive sample count per input prefix is required")
    for prefix, rows in zip(prefixes, samples, strict=True):
        if Path(str(prefix) + ".bin").stat().st_size < 2 * (rows * CONTEXT + 1):
            raise ValueError("not enough distinct tokens for one pass")
    settings = checked_options(options)
    cfg = GPTDatasetConfig(
        random_seed=seed, sequence_length=CONTEXT,
        blend=([str(p) for p in prefixes], [float(n) for n in samples]),
        split="1,0,0", tokenizer=TokenIds(), path_to_cache=str(cache), **settings,
    )
    train, _, _ = BlendedMegatronDatasetBuilder(
        GPTDataset, [sum(samples), 0, 0], lambda: True, cfg,
    ).build()
    if len(train) < sum(samples) or any(len(ds.document_index) != len(ds.indices)
                                      for ds in getattr(train, "datasets", [train])):
        raise ValueError("wrong sample count or repeated document epoch")
    return train


def planes(sample):
    """Translate Megatron's metadata. Refuse missing boundaries and masked EOS targets."""
    x, y, valid, pos, cuts = (np.asarray(sample[name]) for name in
         ("tokens", "labels", "loss_mask", "position_ids", "cu_seqlens"))
    if (any(a.shape != (CONTEXT,) for a in (x,y,valid,pos)) or cuts.ndim != 1 or len(cuts) < 2
            or cuts[0] != 0 or cuts[-1] != CONTEXT or np.any(np.diff(cuts) < 0)
            or np.any((np.diff(cuts) == 0) & (cuts[:-1] != CONTEXT))
            or x.min() < 0 or x.max() >= VOCAB or y.min() < 0 or y.max() >= VOCAB
            or not np.array_equal(x[1:], y[:-1]) or not np.array_equal(valid, x != TokenIds.eod)):
        raise ValueError("Megatron sample violates the N1 token or loss contract")
    col = np.arange(CONTEXT)
    seg = np.searchsorted(cuts, col, side="right") - 1
    if (not np.array_equal(pos, col - cuts[seg]) or
            not np.array_equal(np.diff(seg), x[:-1] == TokenIds.eod)):
        raise ValueError("Megatron position or segment boundary mismatch")
    out = np.empty((5, CONTEXT), dtype=np.int16)
    out[X], out[Y], out[SEGMENT], out[POSITION], out[SUPERVISION] = x, y, seg, pos, valid
    # EOS stays a supervised label. Its own input predicts across documents.
    # The router counts segment >= 0 independently of the loss mask, and
    # Engram uses position to select history. Exclude the input from both.
    eos = x == TokenIds.eod
    out[SEGMENT, eos] = -1
    out[POSITION, eos] = 0
    return out


class MegatronRows:
    """Adapt native random access to the checkpoint's global row cursor."""
    def __init__(self, dataset, rows, *, substitutions=None):
        if not 0 < rows <= len(dataset):
            raise ValueError("requested more rows than the native index contains")
        self.dataset, self.rows = dataset, rows
        self.substitutions = substitutions or {}

    def __len__(self):
        return self.rows

    def __getitem__(self, key):
        if not isinstance(key, slice):
            i = range(self.rows)[key]
            return planes(self.dataset[self.substitutions.get(i, i)])
        idx = range(self.rows)[key]
        if not idx:
            return np.empty((0,5,CONTEXT), dtype=np.int16)
        return np.stack([planes(self.dataset[self.substitutions.get(i, i)]) for i in idx])
