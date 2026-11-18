"""Check retained W8 tokenizer and prompt bytes against the pinned local snapshot."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from codesign.event_sim.falcon_w8_source_tick import BANK_SHA, SOURCE_REV, entries

ASSETS = {
    "tokenizer.json": "7f4447f316d59461f0e642b4d01c2413bdfad5def8fe20178a937f35b2eb804a",
    "chat_template.jinja": "48bcdc7b00244baa76ae8fbc6fb0f2e39253809fbeaa482579200f7588de53a0",
    "generation_config.json": "63cd0919110f23b9526ce3c724b325293dd7e8247e08f36b00dd65cb0b78788e",
}
MANIFEST_SHA = "fda9b0b0709878f7c3100d0b40998b3e8a9acc72378c1eaea66f2819d3ef4c7a"


def pinned(path, digest):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"unexpected {path.name} digest")
    return payload


def gpt2_alphabet():
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    spill = (b for b in range(256) if b not in direct)
    return {**{chr(b): b for b in direct}, **{chr(256 + i): b for i, b in enumerate(spill)}}


def token_pieces(table, vocab):
    n, size = struct.unpack_from(">II", table)
    off = 8 + 4 * (n + 1)
    if n != vocab or off + size != len(table):
        raise ValueError("wrong tokenizer table geometry")
    offsets = struct.unpack_from(f">{n + 1}I", table, 8)
    if offsets[0] != 0 or offsets[-1] != size or any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError("invalid tokenizer offsets")
    return [table[off + a:off + b] for a, b in zip(offsets, offsets[1:])]


def compare_table(table, doc, tok, vocab):
    pieces = token_pieces(table, vocab)
    raw = {i: token for token, i in doc["model"]["vocab"].items()}
    added = {row["id"]: row for row in doc["added_tokens"]}
    if raw.keys() | added.keys() != set(range(vocab)):
        raise ValueError("source tokenizer ID coverage mismatch")
    alphabet = gpt2_alphabet()
    for i, piece in enumerate(pieces):
        expected = b"" if i in added else bytes(alphabet[c] for c in raw[i])
        if expected != piece:
            raise ValueError(f"source display bytes mismatch at ID {i}")
    suppressed = [i for i, a in added.items() if not a["special"]]
    would_display = {i: tok.decode([i], skip_special_tokens=True).encode() for i in suppressed}
    return dict(table_sha256=sha256(table).hexdigest(), id_count=len(pieces),
                empty_pieces=pieces.count(b""), source_special_added=len(added) - len(suppressed),
                source_nonspecial_added=len(suppressed),
                nonempty_native_nonspecial_pieces_suppressed=sum(bool(b) for b in would_display.values()),
                cap48_omits=sum(len(p) > 48 for p in pieces),
                cap256_omits=sum(len(p) > 256 for p in pieces))


def compare_prompt(record, want, tok, renderer, width):
    rendered = renderer.render(messages=[{"role": "user", "content": want["text"]}],
                               tools=None, add_generation_prompt=True)
    ids = tok.encode(rendered, add_special_tokens=False).ids
    label = want["text"].encode()[:47].ljust(48, b"\0")
    count, *got = struct.unpack_from(f">{width + 1}I", record, 48)
    if (record[:48] != label or not 0 < count <= width or ids != got[:count] or any(got[count:])
            or ids != want["token_ids"] or rendered != want["rendered"]):
        raise ValueError("bank prompt does not match rendered manifest/tokenizer or padding")
    return ids


def audit(bank, model, manifest):
    directory = entries(bank)  # enforce the held bank digest
    payloads = {name: pinned(model / name, digest) for name, digest in ASSETS.items()}
    data = json.loads(pinned(manifest, MANIFEST_SHA))
    if data["bank"]["sha256"] != BANK_SHA:
        raise ValueError("manifest bank digest drift")
    _, _, vocab = struct.unpack_from(">3I", bank, 8)
    tok_off, tok_len, prompt_off, count, e0, e1, width = struct.unpack_from(">7I", bank, 64)
    end = prompt_off + count * (52 + 4 * width)
    if not (tok_off < tok_off + tok_len <= prompt_off < end <= directory[0].offset and
            count == len(data["prompts"]) == 4 and width == 64 and
            not any(bank[tok_off + tok_len:prompt_off]) and not any(bank[end:directory[0].offset])):
        raise ValueError("wrong prompt extent or padding")
    tok_text = payloads["tokenizer.json"].decode()
    tok = Tokenizer.from_str(tok_text)
    stop_ids = sorted(json.loads(payloads["generation_config.json"])["eos_token_id"])
    if ([e0, e1] != stop_ids or [tok.id_to_token(e0), tok.id_to_token(e1)] !=
            ["<|end_of_text|>", "<|im_end|>"]):
        raise ValueError("unexpected native stop ID binding")
    renderer = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        payloads["chat_template.jinja"].decode())
    stride = 52 + 4 * width
    prompts = [compare_prompt(bank[prompt_off + i * stride:prompt_off + (i + 1) * stride],
                              row, tok, renderer, width)
               for i, row in enumerate(data["prompts"])]
    prefix_sizes = {str(n): len({tuple(ids[:n]) for ids in prompts}) for n in (1, 4, 5, 64)}
    return dict(bank_sha256=BANK_SHA, manifest_sha256=MANIFEST_SHA, snapshot_assets_sha256=ASSETS,
                retained_source=SOURCE_REV, stop_ids=stop_ids,
                tokenize=compare_table(bank[tok_off:tok_off + tok_len], json.loads(tok_text), tok, vocab),
                prompts=dict(token_counts=[len(ids) for ids in prompts],
                             record_table_sha256=sha256(bank[prompt_off:end]).hexdigest(),
                             unique_prefixes_by_cap=prefix_sizes, single_token_ids=[ids[0] for ids in prompts]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "model", "manifest"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    print(json.dumps(audit(a.bank.read_bytes(), a.model, a.manifest), sort_keys=True, indent=2))
