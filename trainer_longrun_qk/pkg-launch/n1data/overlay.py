# Claude Sonnet 5.6 (tensor64-training-infra).
"""Rows that replace part of the last updates of a run (chat, facts), in the trainer's splice format."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess

import numpy as np

from n1stack.manifest import file_sha256 as sha
from . import CONTEXT, VOCAB
from .corpus import GLOBAL_ROWS as ROWS_PER_STEP, TOKENIZER_SHA
from .megatron import MegatronRows, build_dataset, checked_options


def _bins(lengths):
    import binpacking
    lengths = np.asarray(lengths, dtype=np.int64)
    if not lengths.size or lengths.min() < 2 or lengths.max() > CONTEXT:
        raise ValueError("expected complete nonempty documents that fit in a row")
    return [list(b) for b in binpacking.to_constant_volume(dict(enumerate(lengths.tolist())), CONTEXT)]


def _index(prefix):
    from megatron.core.datasets.indexed_dataset import IndexedDataset
    return IndexedDataset(str(prefix))


def _whole_index(prefix):
    """One sequence per document, one whole-document bin per row."""
    ds = _index(prefix)
    return ds, _bins(ds.sequence_lengths)


def whole_rows(prefix, tokenizer, keep_prompt=0.1, seed=20261226, *, qa=False):
    """Preserve every document. For Question/Answer, supervise just replies and stops.

    User/Assistant keeps a random share of prompt targets and moves the remaining
    weight to answers. Its total row weight is unchanged. EOS always has weight 1.
    """
    return _pack(*_whole_index(prefix), qa=qa, tokenizer=tokenizer, keep_prompt=keep_prompt, seed=seed)


def _pack(ds, bins, *, qa, tokenizer=None, keep_prompt=None, seed=None):
    if sorted(i for b in bins for i in b) != list(range(len(ds))):
        raise RuntimeError("bins do not hold every document exactly once")
    if qa:
        from training.chat_data import mask_row
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer))
        asst, user = (tok.encode(m, add_special_tokens=False).ids for m in ("\nAssistant:", "\nUser:"))
    out = np.zeros((len(bins), 5, CONTEXT), dtype=np.int16)
    if not qa:
        rng = np.random.default_rng(seed)
    stats = dict(rows=len(bins), documents=len(ds), turns=0, prompt_targets=0, prompt_kept=0,
                 answer_targets=0, max_weight=1)
    for row, members in enumerate(bins):
        docs = [np.asarray(ds[i]).tolist() for i in members]
        stream = sum(docs, [])
        used = len(stream) - 1
        if len(stream) > CONTEXT:
            raise RuntimeError("bin exceeds the row")
        if any(doc[-1] != 0 or 0 in doc[:-1] for doc in docs):
            raise ValueError(f"row {row}: a document must end on its only EOS")
        if qa and (min(stream) < 0 or max(stream) >= VOCAB):
            raise ValueError(f"row {row}: token outside the N1 vocabulary")
        x, y, seg, pos, mask = out[row]
        x[:used], y[:used] = stream[:-1], stream[1:]
        start = np.zeros(CONTEXT, dtype=bool)
        start[0] = True
        start[1:] = x[:-1] == 0
        col = np.arange(CONTEXT)
        seg[:] = start.cumsum() - 1
        pos[:] = col - np.maximum.accumulate(np.where(start, col, 0))
        mask[:] = x > 0
        seg[x == 0], pos[x == 0] = -1, 0
        if qa:
            stats["turns"] += mask_row(out[row], statement=False)
            stats["prompt_targets"] += int(((x != 0) & (mask == 0)).sum())
            stats["answer_targets"] += int(((y != 0) & (mask == 1)).sum())
            continue
        is_answer = np.zeros(CONTEXT, dtype=bool)
        at = 0
        for doc in docs:
            inside, turns, i = False, 0, 0
            while i < len(doc) - 1:
                if doc[i:i + len(asst)] == asst:
                    inside, turns, i = True, turns + 1, i + len(asst)
                    continue
                if inside:
                    is_answer[at + i - 1] = True   # target j predicts stream[j + 1]
                    if doc[i:i + len(user)] == user:
                        inside = False
                i += 1
            if not turns:
                raise ValueError(f"row {row}: a document without an answer")
            stats["turns"] += turns
            at += len(doc)
        live = mask == 1
        ask = np.flatnonzero(live & ~is_answer & (y != 0))
        good = np.flatnonzero(live & is_answer & (y != 0))
        total = int(mask.sum())
        drop = ask[rng.random(ask.size) >= keep_prompt]
        q, extra = divmod(int(drop.size), good.size)
        mask[drop] = 0
        mask[good] += q
        mask[good[:extra]] += 1
        if int(mask.sum()) != total:
            raise RuntimeError("row weight sum changed")
        stats["prompt_targets"] += int(ask.size)
        stats["prompt_kept"] += int(ask.size - drop.size)
        stats["answer_targets"] += int(good.size)
        stats["max_weight"] = max(stats["max_weight"], int(mask.max()))
    return out, stats


def qa_rows(folder, indices=None):
    """Use the original one-pass Question/Answer index, one sequence per document."""
    manifest = folder / "manifest.json"
    meta = json.loads(manifest.read_bytes())
    if (meta["passes"] != 1 or meta["context"] != CONTEXT or meta["tokenizer_sha256"] != TOKENIZER_SHA
            or meta["bin_sha256"] != sha(folder / "chat.bin") or meta["idx_sha256"] != sha(folder / "chat.idx")):
        raise ValueError("Expected a matching one-pass N1 Question/Answer index")
    prefix = folder / "chat"
    expected = dict(documents=meta["unique_documents"], tokens=meta["unique_tokens"])
    if meta["written"] != expected:
        raise ValueError("Question/Answer coverage differs from the one-pass manifest")
    if indices is None:
        planes, stats = whole_rows(prefix, None, qa=True)
    else:
        ds = _index(prefix)
        if len(ds) != expected["documents"] or sum(map(int, ds.sequence_lengths)) != expected["tokens"]:
            raise ValueError("Original Question/Answer index differs from its manifest")
        ids = np.asarray(list(indices))
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
                or ids[0] < 0 or ids[-1] >= len(ds) or np.any(ids[1:] <= ids[:-1])):
            raise ValueError("Selected document IDs must be nonempty, unique and in source order")
        docs = [ds[int(i)] for i in ids]
        lengths = list(map(len, docs))
        planes, stats = _pack(docs, _bins(lengths), qa=True)
        selected = "".join(f"{i}\n" for i in ids).encode("ascii")
        stats.update(original_documents=len(ds), selected_ids_sha256=subprocess.check_output(
            ["zhash", "-"], input=selected).split()[0].decode("ascii"))
        expected = dict(documents=len(docs), tokens=sum(lengths))
    eos = int(((planes[:, 1] == 0) & (planes[:, 4] == 1)).sum())
    tokens = int((planes[:, 0] != 0).sum()) + eos
    if eos != stats["documents"] or expected != dict(documents=eos, tokens=tokens):
        raise ValueError("Question/Answer coverage differs from the one-pass manifest")
    stats.update(manifest_sha256=sha(manifest), eos_targets=eos, supervised_targets=int(planes[:, 4].sum()))
    return planes, stats, prefix


def openthink_rows(source, tokenizer, seed):
    from .openthink import examples
    if sha(tokenizer) != TOKENIZER_SHA:
        raise ValueError("OpenThink requires the N1 tokenizer")
    from tokenizers import Tokenizer
    # A screening iterator may verify the upstream digest only as it exits.
    # Consume it once and finish both checks before creating any output.
    reader = source.open("rb") if isinstance(source, Path) else nullcontext(source)
    with reader as stream, subprocess.Popen(["zhash", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def hashed():
            for line in stream:
                proc.stdin.write(line)
                yield line
        docs, mix = examples(hashed(), Tokenizer.from_file(str(tokenizer)), seed)
        proc.stdin.close()
        result = proc.stdout.read()
        if proc.wait():
            raise RuntimeError("zhash failed for screened OpenThink rows")
        digest = result.split()[0].decode("ascii")
    planes, stats = _pack(docs, _bins(list(map(len, docs))), qa=True)
    eos = int(((planes[:, 1] == 0) & (planes[:, 4] == 1)).sum())
    targets = int(planes[:, 4].sum())
    if stats["turns"] != len(docs) or eos != len(docs) or targets != mix["concise_targets"] + mix["trace_targets"]:
        raise ValueError("OpenThink reply or EOS coverage changed during packing")
    stats.update(eos_targets=eos, supervised_targets=targets, openthink=mix,
                 jsonl_sha256=digest, tokenizer_sha256=TOKENIZER_SHA)
    return planes, stats, source if isinstance(source, Path) else None


def build(base, resolved, sources, tail, output, cache, whole=None, *, qa=None, qa_indices=None,
          openthink=None, tokenizer=None, screening=None):
    """sources: {name: (prefix, rows)}; whole: {name: (planes, stats, prefix)} from whole_rows. Returns the splice spec for resolved["data"]["splice"]."""
    info = resolved["data"]
    total = resolved["updates"] * ROWS_PER_STEP
    start = total - tail * ROWS_PER_STEP
    whole = whole or {}
    first, end = start, total
    finish = qa is not None or openthink is not None
    if qa_indices is not None and qa is None:
        raise ValueError("Selected IDs require an original Question/Answer index")
    if finish:
        if openthink is not None and (qa is not None or tokenizer is None):
            raise ValueError("Use --openthink with --tokenizer as the only reply source")
        if sources or whole or info["global_rows"] != ROWS_PER_STEP or info["context"] != CONTEXT:
            raise ValueError("Use one Question/Answer source with the native N1 batch geometry")
        if info.get("splice") or sha(base / "manifest.json") != resolved["data_sha"]:
            raise ValueError("Question/Answer decay needs the original unspliced base")
        whole = {"qa": qa_rows(qa, qa_indices) if qa is not None
                 else openthink_rows(openthink, tokenizer, info["random_seed"])}
        if screening is not None or qa_indices is not None or (openthink is not None and not isinstance(openthink, Path)):
            original = (screening or {}).get("source_sha256", "")
            if (len(original) != 64 or any(c not in "0123456789abcdef" for c in original)
                    or (qa is not None and original != whole["qa"][1]["manifest_sha256"])):
                raise ValueError("Expected the screened source's original digest")
            json.dumps(screening, allow_nan=False)
        # The parent pins the first batch. The terminal WSD update has zero LR.
        first += ROWS_PER_STEP
        end -= ROWS_PER_STEP
    count = sum(n for _, n in sources.values()) + sum(len(p) for p, _, _ in whole.values())
    if not (0 < tail <= resolved["updates"] and 0 < count <= end - first):
        raise ValueError("overlay does not fit in the last updates")
    seed = info["random_seed"]
    planes = []
    for name, (prefix, rows) in sorted(sources.items()):
        dataset = build_dataset([Path(prefix)], [rows], cache=cache/name, seed=seed, options=checked_options(info["megatron"]))
        planes.append(MegatronRows(dataset, rows)[:])
    planes += [p for _, (p, _, _) in sorted(whole.items())]
    rng = np.random.default_rng([seed, start, count])
    planes = np.concatenate(planes)[rng.permutation(count)]
    positions = np.sort(rng.choice(end - first, count, replace=False)).astype(np.int64) + first
    output.mkdir()
    np.save(output/"planes.npy", planes)
    np.save(output/"positions.npy", positions)
    splice = dict(base=str(base), base_manifest_sha=sha(base/"manifest.json"), overlay=str(output),
                  overlay_sha256=sha(output/"planes.npy"), positions_sha256=sha(output/"positions.npy"), start_row=start)
    (output/"splice.json").write_text(json.dumps(splice, sort_keys=True, indent=2)+"\n")
    record = dict(tail_updates=tail, rows={k: n for k, (_, n) in sources.items()}, tail_share=count/(tail*ROWS_PER_STEP),
                  sources={k: dict(prefix=str(p), bin_sha256=sha(str(p)+".bin"), idx_sha256=sha(str(p)+".idx")) for k, (p, _) in sources.items()})
    for name, (p, stats, prefix) in whole.items():
        record["rows"][name] = len(p)
        if openthink is not None:
            record["sources"][name] = dict(jsonl=str(prefix) if prefix else None, whole=stats)
        else:
            record["sources"][name] = dict(prefix=str(prefix), bin_sha256=sha(str(prefix)+".bin"), idx_sha256=sha(str(prefix)+".idx"), whole=stats)
    if finish:
        if screening is not None:
            record["sources"]["qa"]["screening"] = screening
        record["splice_sha256"] = sha(output / "splice.json")
    (output/"overlay.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    return splice


if __name__ == "__main__":
    import tempfile
    p = argparse.ArgumentParser()
    p.add_argument("--arm", type=Path, required=True, help="resolved.json that gives updates, data path, seed and reader options")
    p.add_argument("--updates", type=int, help="the run's total updates, if it differs from --arm")
    p.add_argument("--source", action="append", default=[], help="name=prefix=rows (native windows)")
    p.add_argument("--whole", action="append", default=[], help="name=prefix: every document once, never cut, answers weighted")
    p.add_argument("--qa", type=Path, help="one-pass Question/Answer index directory for a pinned decay, replies and stops only")
    p.add_argument("--openthink", type=Path, help="screened OpenThink default JSONL for a one-pass reply decay")
    p.add_argument("--tokenizer", type=Path, help="needed by --whole and --openthink")
    p.add_argument("--tail", type=int, default=4096)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.qa and (a.source or a.whole or a.tokenizer):
        p.error("--qa takes one indexed source with its own tokenizer identity")
    if a.openthink and (a.source or a.whole or a.qa or not a.tokenizer):
        p.error("--openthink requires --tokenizer and no other sources")
    resolved = json.loads(a.arm.read_text())
    if a.updates is not None:
        resolved["updates"] = a.updates
    sources = {n: (s, int(r)) for n, s, r in (x.split("=") for x in a.source)}
    whole = {}
    for name, prefix in (x.split("=") for x in a.whole):
        whole[name] = (*whole_rows(prefix, a.tokenizer), prefix)
    with (tempfile.TemporaryDirectory(dir=a.output.parent) if sources else nullcontext()) as tmp:
        print(json.dumps(build(Path(resolved["data"]["path"]), resolved, sources, a.tail, a.output.resolve(),
                               Path(tmp) if tmp else None, whole, qa=a.qa.resolve() if a.qa else None,
                               openthink=a.openthink.resolve() if a.openthink else None, tokenizer=a.tokenizer)))
