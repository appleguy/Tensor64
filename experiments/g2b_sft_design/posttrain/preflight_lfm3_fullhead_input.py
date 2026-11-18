"""Tokenization-only preflight for one neutral LFM3 rendered-chat full-head probe."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from experiments.teacher_transfer_v1.loop_quality_20261113.provenance_retention import (
    gguf_metadata as gg,
)
from .audit_lfm3_head_ids import header

MODEL_SHA = "41e51fb0be5f472d323055f2734d986d5a2429570973508fa6322f3f07f6d7f3"
TEMPLATE_SHA = "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
DOC = "lfm3-native-roles-smoke-v1"
MESSAGES = [{"role": "user", "content": "Name a shape with three sides."},
            {"role": "assistant", "content": "A triangle has three sides."}]


class GenerationBlock(Extension):
    """Render the generation block verbatim; no assistant mask is needed."""
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(line)


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def template(f):
    if gg.read(f, 4) != b"GGUF" or gg.number(f, "I") not in (2, 3):
        raise ValueError("bad GGUF header")
    gg.number(f, "Q")
    count = gg.number(f, "Q")
    for _ in range(count):
        key = gg.string(f)
        typ = gg.number(f, "I")
        raw = gg.value(f, typ, key == b"tokenizer.chat_template")
        if key == b"tokenizer.chat_template" and isinstance(raw, bytes):
            if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA:
                raise ValueError("embedded template mismatch")
            return raw
    raise ValueError("missing embedded template")


def tokenize(exe, gguf, rendered, *, parse_special):
    a = [str(exe), "-m", str(gguf), "--device", "none", "-ngl", "0", "--no-op-offload",
         "--no-bos", "--no-escape", "--ids", "--log-disable", "-f", str(rendered)]
    if not parse_special:
        a.append("--no-parse-special")
    return json.loads(subprocess.run(a, capture_output=True, text=True,
                                     check=True, timeout=30).stdout)


def tape(ids, width):
    if not isinstance(ids, list) or not 2 <= len(ids) <= 256 or any(
            type(i) is not int or not 0 <= i < width for i in ids):
        raise ValueError("invalid or unbounded token tape")
    return struct.pack(f"<{len(ids)}i", *ids)


def preflight(gguf, exe, out=None):
    if hash_file(gguf) != MODEL_SHA:
        raise ValueError("GGUF file mismatch")
    with gguf.open("rb") as f:
        meta, shapes, _ = header(f)
        f.seek(0)
        raw_template = template(f)
    width = len(meta["tokenizer.ggml.tokens"])
    if width != shapes.get("output.weight", shapes["token_embd.weight"])[-1]:
        raise ValueError("GGUF head width mismatch")
    bos = meta["tokenizer.ggml.bos_token_id"]
    bos_piece = meta["tokenizer.ggml.tokens"][bos].decode()
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[GenerationBlock])
    rendered = env.from_string(raw_template.decode()).render(
        messages=MESSAGES, add_generation_prompt=False, enable_thinking=False,
        tools=None, bos_token=bos_piece)
    with TemporaryDirectory(prefix="lfm3-chat-input-") as tmp:
        path = Path(tmp) / "input.txt"
        path.write_bytes(rendered.encode())
        ids = tokenize(exe, gguf, path, parse_special=True)
        legacy = [bos, *tokenize(exe, gguf, path, parse_special=False)]
    data = tape(ids, width)
    old = tape(legacy, width)
    if ids[0] != bos or ids.count(bos) != 1 or data == old:
        raise ValueError("expected one rendered BOS and a distinct legacy tape")
    # Include both ends of the actual prefix range without inventing known labels.
    positions = [0, len(ids) // 2, len(ids) - 2]
    doc = (json.dumps(dict(id=DOC, text=rendered), ensure_ascii=False) + "\n").encode()
    if out is not None:
        out.mkdir(mode=0o700)
        for name, value in (("source.i32le", data), ("probe.jsonl", doc)):
            p = out / name
            p.touch(mode=0o600, exist_ok=False)
            p.write_bytes(value)
    sha = lambda x: hashlib.sha256(x).hexdigest()
    return dict(scope="GGUF tokenization only; no inference, KD evidence or launch",
                gguf_sha256=MODEL_SHA, embedded_template_sha256=TEMPLATE_SHA,
                tokenize_binary_sha256=hash_file(exe), rendered_sha256=sha(rendered.encode()),
                scorer_input_sha256=sha(doc), document=DOC, head_width=width,
                bos=bos, tokens=len(ids), source_i32le_sha256=sha(data),
                legacy_manual_bos_unparsed_tokens=len(legacy), legacy_i32le_sha256=sha(old),
                positions=[dict(input_position=i, next_label=ids[i+1],
                                prefix_i32le_sha256=sha(data[:4*(i+1)])) for i in positions])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("gguf", type=Path)
    cli.add_argument("llama_tokenize", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    print(json.dumps(preflight(a.gguf, a.llama_tokenize, a.out), sort_keys=True, indent=2))
