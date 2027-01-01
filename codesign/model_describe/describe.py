#!/usr/bin/env python3
"""Describe a sparse-expert GGUF model as a C header and JSON.

Uses the official llama.cpp `gguf` Python package (GGUFReader) for metadata,
tensor types, shapes and file offsets.  No model name is hardcoded here; all
values come from the input file.

Usage:
    describe.py INPUT.gguf OUTPUT.h OUTPUT.json
"""

import argparse
import json
import math
import sys

import gguf


# Generic end-of-generation token pieces; used only to derive stop IDs in
# addition to tokenizer.ggml.eos_token_id.
STOP_PIECES = {
    "</s>",
    "<|end|>",
    "<|endoftext|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_text|>",
}

TOKEN_TYPE_NAMES = {
    1: "NORMAL",
    2: "UNKNOWN",
    3: "CONTROL",
    4: "USER_DEFINED",
    5: "UNUSED",
    6: "BYTE",
}


def fail(message):
    raise SystemExit("describe.py: " + message)


def field_contents(reader, key, required=True, default=None):
    if key not in reader.fields:
        if required:
            fail("missing GGUF metadata key: " + key)
        return default
    return reader.fields[key].contents()


def as_int(value):
    return int(value)


def as_float(value):
    return float(value)


def product(values):
    result = 1
    for value in values:
        result *= int(value)
    return result


def c_escape(text):
    """Return a C string literal for text (UTF-8 bytes, fixed-width escapes)."""
    out = ['"']
    for byte in text.encode("utf-8"):
        if byte == 0x22:
            out.append('\\"')
        elif byte == 0x5C:
            out.append("\\\\")
        elif byte == 0x0A:
            out.append("\\n")
        elif byte == 0x0D:
            out.append("\\r")
        elif byte == 0x09:
            out.append("\\t")
        elif 0x20 <= byte < 0x7F:
            out.append(chr(byte))
        else:
            out.append("\\%03o" % byte)
    out.append('"')
    return "".join(out)


def c_float32(value):
    """Format a Python float as a C float literal with exact float32 value."""
    import struct

    packed = struct.pack("<f", float(value))
    f32 = struct.unpack("<f", packed)[0]
    text = repr(f32)
    if "e" not in text and "E" not in text and "." not in text:
        text += ".0"
    return text + "f"


def discover(reader):
    fields = reader.fields

    arch = field_contents(reader, "general.architecture")
    if not isinstance(arch, str):
        fail("general.architecture is not a string")

    def geom(name, required=True, default=None):
        return field_contents(reader, arch + "." + name, required, default)

    tokens = field_contents(reader, "tokenizer.ggml.tokens")
    if not isinstance(tokens, list):
        fail("tokenizer.ggml.tokens is not an array")
    token_types = field_contents(reader, "tokenizer.ggml.token_type", required=False)
    if token_types is None:
        token_types = [1] * len(tokens)
    if len(token_types) != len(tokens):
        fail("token count and token_type count differ")

    layers = as_int(geom("block_count"))
    width = as_int(geom("embedding_length"))
    heads = as_int(geom("attention.head_count"))
    kv_heads = as_int(geom("attention.head_count_kv", required=False, default=heads))
    key_length = geom("attention.key_length", required=False)
    head_dim = as_int(key_length) if key_length is not None else width // heads
    value_length = geom("attention.value_length", required=False, default=head_dim)
    value_head_dim = as_int(value_length)
    experts = as_int(geom("expert_count"))
    selected = as_int(geom("expert_used_count"))
    hidden = as_int(geom("feed_forward_length"))
    vocab = as_int(geom("vocab_size", required=False, default=len(tokens)))
    if vocab != len(tokens):
        fail("vocab_size %d differs from token array length %d" % (vocab, len(tokens)))
    context_length = as_int(geom("context_length", required=False, default=0))
    rope_base = as_float(geom("rope.freq_base"))
    rms_eps = as_float(geom("attention.layer_norm_rms_epsilon"))
    rope_dim = geom("rope.dimension_count", required=False)
    rope_dim = as_int(rope_dim) if rope_dim is not None else None

    kv_width = kv_heads * head_dim

    # Token IDs.
    def tid(key):
        value = field_contents(reader, key, required=False)
        return as_int(value) if value is not None else None

    bos_id = tid("tokenizer.ggml.bos_token_id")
    eos_id = tid("tokenizer.ggml.eos_token_id")
    unk_id = tid("tokenizer.ggml.unknown_token_id")
    pad_id = tid("tokenizer.ggml.padding_token_id")
    if unk_id is None:
        unknown = [i for i, t in enumerate(token_types) if t == 2]
        if len(unknown) == 1:
            unk_id = unknown[0]
    if pad_id is None:
        pad_tokens = [i for i, p in enumerate(tokens) if p in ("<pad>", "<|pad|>")]
        if len(pad_tokens) == 1:
            pad_id = pad_tokens[0]

    stop_ids = set()
    if eos_id is not None:
        stop_ids.add(eos_id)
    for i, piece in enumerate(tokens):
        if piece in STOP_PIECES:
            stop_ids.add(i)
    stop_ids = sorted(stop_ids)

    special_tokens = []
    byte_ids = []
    type_counts = {}
    for i, (piece, ttype) in enumerate(zip(tokens, token_types)):
        tkey = str(ttype)
        type_counts[tkey] = type_counts.get(tkey, 0) + 1
        if ttype == 6:
            byte_ids.append(i)
        elif ttype != 1:
            special_tokens.append(
                {
                    "id": i,
                    "piece": piece,
                    "type": int(ttype),
                    "type_name": TOKEN_TYPE_NAMES.get(int(ttype), "TYPE_%d" % int(ttype)),
                }
            )

    # Tensors, in file order.
    tensors = []
    tensors_by_name = {}
    for t in reader.tensors:
        type_enum = t.tensor_type
        type_name = type_enum.name
        type_id = int(type_enum)
        if type_enum not in gguf.GGML_QUANT_SIZES:
            fail("unknown GGML type for tensor " + t.name)
        block_elems, block_bytes = gguf.GGML_QUANT_SIZES[type_enum]
        shape = [int(x) for x in t.shape]
        if len(shape) == 0:
            fail("tensor has no dimensions: " + t.name)
        if len(shape) > 4:
            fail("tensor has more than 4 dimensions: " + t.name)
        ne0 = shape[0]
        if ne0 % block_elems != 0:
            fail(
                "tensor %s shape[0]=%d not divisible by block %d"
                % (t.name, ne0, block_elems)
            )
        row_stride = (ne0 // block_elems) * block_bytes
        outer_rows = product(shape[1:]) if len(shape) > 1 else 1
        expected_length = row_stride * outer_rows
        length = int(t.n_bytes)
        if expected_length != length:
            fail(
                "tensor %s length %d != row_stride %d * outer_rows %d"
                % (t.name, length, row_stride, outer_rows)
            )
        offset = int(t.data_offset)
        descriptor = {
            "name": t.name,
            "type": type_name,
            "type_id": type_id,
            "ndim": len(shape),
            "shape": shape,
            "columns": ne0,
            "rows": shape[1] if len(shape) > 1 else 1,
            "experts": shape[2] if len(shape) > 2 else 1,
            "row_stride": row_stride,
            "offset": offset,
            "length": length,
            "n_elements": int(t.n_elements),
        }
        tensors.append(descriptor)
        tensors_by_name[t.name] = descriptor

    if not tensors:
        fail("GGUF contains no tensors")

    # Layout metadata from GGUFReader field offsets.
    def string_value_offset(key):
        # offset points at the uint64 key length; value starts after key
        # length(8) + key bytes + type(4) + string length(8).
        return int(fields[key].offset) + 8 + len(key.encode("utf-8")) + 4 + 8

    def token_array_value_offset(key):
        # After key/type(4), array element type(4), array count(8), the
        # first string's uint64 length prefix starts here.
        return int(fields[key].offset) + 8 + len(key.encode("utf-8")) + 4 + 4 + 8

    model_name = field_contents(reader, "general.name")
    if not isinstance(model_name, str):
        fail("general.name is not a string")

    layout = {
        "version": as_int(field_contents(reader, "GGUF.version")),
        "tensor_count": as_int(field_contents(reader, "GGUF.tensor_count")),
        "kv_count": as_int(field_contents(reader, "GGUF.kv_count")),
        "alignment": int(reader.alignment),
        "model_name_offset": string_value_offset("general.name"),
        "directory_offset": int(reader.tensors[0].field.offset),
        "data_offset": int(reader.data_offset),
        "vocab_offset": token_array_value_offset("tokenizer.ggml.tokens"),
    }
    if layout["tensor_count"] != len(tensors):
        fail("header tensor_count differs from parsed tensor list")

    file_size = int(reader.data.__len__())

    # Body/table type summary (matches the roles used by the console loader).
    table_type = tensors_by_name["token_embd.weight"]["type_id"] if "token_embd.weight" in tensors_by_name else None
    body_names = []
    for layer in range(layers):
        for suffix in ("attn_q.weight", "attn_k.weight", "attn_output.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"):
            body_names.append("blk.%d.%s" % (layer, suffix))
    body_types = {tensors_by_name[n]["type_id"] for n in body_names if n in tensors_by_name}
    body_type = next(iter(body_types)) if len(body_types) == 1 else None
    non_f32_types = sorted({t["type"] for t in tensors if t["type"] != "F32"})
    weight_label = non_f32_types[0] if len(non_f32_types) == 1 else "mixed"

    type_counts_tensors = {}
    for t in tensors:
        type_counts_tensors[t["type"]] = type_counts_tensors.get(t["type"], 0) + 1

    metadata = {}
    for key, field in fields.items():
        if key.startswith("GGUF."):
            continue
        try:
            value = field.contents()
        except Exception:
            continue
        if isinstance(value, (str, int, float, bool)):
            metadata[key] = value

    return {
        "format": "gguf",
        "file_size": file_size,
        "layout": layout,
        "model": {
            "name": model_name,
            "name_length": len(model_name.encode("utf-8")),
            "architecture": arch,
            "metadata": metadata,
        },
        "geometry": {
            "layers": layers,
            "width": width,
            "heads": heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "value_head_dim": value_head_dim,
            "kv_width": kv_width,
            "experts": experts,
            "selected": selected,
            "expert_width": hidden,
            "vocab_size": vocab,
            "context_length": context_length,
            "rope_base": rope_base,
            "rms_eps": rms_eps,
            "rope_dimension_count": rope_dim,
        },
        "tensor_types": {
            "counts": type_counts_tensors,
            "table_type": table_type,
            "body_type": body_type,
            "weight_label": weight_label,
        },
        "tokens": {
            "vocab_size": len(tokens),
            "bos": bos_id,
            "eos": eos_id,
            "unk": unk_id,
            "pad": pad_id,
            "stop_ids": stop_ids,
            "special_tokens": special_tokens,
            "byte_tokens": {
                "count": len(byte_ids),
                "first": byte_ids[0] if byte_ids else None,
                "last": byte_ids[-1] if byte_ids else None,
                "contiguous": byte_ids == list(range(byte_ids[0], byte_ids[-1] + 1)) if byte_ids else True,
            },
            "token_type_counts": type_counts,
            "chat_template": field_contents(reader, "tokenizer.chat_template", required=False),
        },
        "tensors": tensors,
    }


def emit_header(description, out_path):
    g = description["geometry"]
    layout = description["layout"]
    tokens = description["tokens"]
    model = description["model"]
    ttypes = description["tensor_types"]
    tensors = description["tensors"]

    def def_int(name, value):
        if value is None:
            return "#define %s (-1)" % name
        return "#define %s %du" % (name, int(value))

    q8_block_elems, q8_block_bytes = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q8_0]

    lines = []
    lines.append("/* Generated by codesign/model_describe/describe.py from GGUF metadata. Do not edit. */")
    lines.append("#ifndef TB_MODEL_DESCRIBE_H")
    lines.append("#define TB_MODEL_DESCRIBE_H")
    lines.append("")
    lines.append("#include <stdint.h>")
    lines.append("")
    lines.append("/* Identity and on-disk layout. */")
    lines.append("#define TB_MODEL_NAME %s" % c_escape(model["name"]))
    lines.append("#define TB_MODEL_NAME_LENGTH %du" % model["name_length"])
    lines.append("#define TB_MODEL_NAME_OFFSET %du" % layout["model_name_offset"])
    lines.append("#define TB_GGUF_VERSION %du" % layout["version"])
    lines.append("#define TB_GGUF_BYTES %du" % description["file_size"])
    lines.append("#define TB_GGUF_TENSORS %du" % layout["tensor_count"])
    lines.append("#define TB_GGUF_KVS %du" % layout["kv_count"])
    lines.append("#define TB_GGUF_ALIGNMENT %du" % layout["alignment"])
    lines.append("#define TB_GGUF_DIRECTORY_OFFSET %du" % layout["directory_offset"])
    lines.append("#define TB_GGUF_DATA_OFFSET %du" % layout["data_offset"])
    lines.append("#define TB_GGUF_VOCAB_OFFSET %du" % layout["vocab_offset"])
    lines.append("#define TB_VOCAB %du" % g["vocab_size"])
    lines.append("")
    lines.append("/* Geometry (replaces fixed enum values in the console loader). */")
    lines.append("#define TB_D %du" % g["width"])
    lines.append("#define TB_LAYERS %du" % g["layers"])
    lines.append("#define TB_HEADS %du" % g["heads"])
    lines.append("#define TB_KV_HEADS %du" % g["kv_heads"])
    lines.append("#define TB_DIM %du" % g["head_dim"])
    lines.append("#define TB_VALUE_DIM %du" % g["value_head_dim"])
    lines.append("#define TB_KV %du" % g["kv_width"])
    lines.append("#define TB_EXPERTS %du" % g["experts"])
    lines.append("#define TB_SELECTED %du" % g["selected"])
    lines.append("#define TB_HIDDEN %du" % g["expert_width"])
    lines.append("#define TB_CONTEXT_LENGTH %du" % g["context_length"])
    lines.append("#define TB_ROPE_BASE %s" % c_float32(g["rope_base"]))
    lines.append("#define TB_RMS_EPS %s" % c_float32(g["rms_eps"]))
    lines.append("")
    lines.append("/* Quantization format constants (GGML type ids). */")
    lines.append("#define TB_F32 %du" % int(gguf.GGMLQuantizationType.F32))
    lines.append("#define TB_Q5_0 %du" % int(gguf.GGMLQuantizationType.Q5_0))
    lines.append("#define TB_Q8_0 %du" % int(gguf.GGMLQuantizationType.Q8_0))
    lines.append("#define TB_Q4_K %du" % int(gguf.GGMLQuantizationType.Q4_K))
    lines.append("#define TB_Q6_K %du" % int(gguf.GGMLQuantizationType.Q6_K))
    lines.append("#define TB_GROUP %du" % q8_block_elems)
    lines.append("#define TB_BLOCK %du" % q8_block_bytes)
    lines.append("#define TB_SECTOR 512u")
    lines.append(def_int("TB_TABLE_TYPE", ttypes["table_type"]))
    lines.append(def_int("TB_BODY_TYPE", ttypes["body_type"]))
    lines.append("#define TB_WEIGHT_LABEL %s" % c_escape(ttypes["weight_label"]))
    lines.append("")
    lines.append("/* Token IDs. */")
    lines.append(def_int("TB_BOS_TOKEN", tokens["bos"]))
    lines.append(def_int("TB_EOS_TOKEN", tokens["eos"]))
    lines.append(def_int("TB_UNK_TOKEN", tokens["unk"]))
    lines.append(def_int("TB_PAD_TOKEN", tokens["pad"]))
    stop_ids = tokens["stop_ids"]
    lines.append("#define TB_STOP_COUNT %du" % len(stop_ids))
    if stop_ids:
        lines.append("#define TB_STOP_IDS { %s }" % ", ".join("%du" % i for i in stop_ids))
        expr = " || ".join("((t) == %du)" % i for i in stop_ids)
        lines.append("#define TB_IS_STOP(t) (%s)" % expr)
    else:
        lines.append("#define TB_STOP_IDS { 0u }")
        lines.append("#define TB_IS_STOP(t) (0)")
    lines.append("#define TB_SPECIAL_TOKEN_COUNT %du" % len(tokens["special_tokens"]))
    lines.append("#define TB_BYTE_TOKEN_COUNT %du" % tokens["byte_tokens"]["count"])
    lines.append("")
    lines.append("/* Non-byte special tokens (NORMAL type 1 omitted). */")
    lines.append("typedef struct tb_special_token {")
    lines.append("    uint32_t id;")
    lines.append("    uint32_t type;")
    lines.append("    const char *piece;")
    lines.append("} tb_special_token_t;")
    if tokens["special_tokens"]:
        lines.append("static const tb_special_token_t tb_special_tokens[TB_SPECIAL_TOKEN_COUNT] = {")
        for item in tokens["special_tokens"]:
            lines.append(
                "    { %du, %du, %s }, /* %s */"
                % (item["id"], item["type"], c_escape(item["piece"]), item["type_name"])
            )
        lines.append("};")
    else:
        lines.append("static const tb_special_token_t tb_special_tokens[1] = { { 0u, 0u, \"\" } };")
    lines.append("")
    lines.append("/* Tensor descriptors, in GGUF file order. shape[] uses GGUF order")
    lines.append("   (shape[0] is the row width / column count). row_stride is bytes")
    lines.append("   per row of shape[0] elements. */")
    lines.append("typedef struct tb_tensor_desc {")
    lines.append("    const char *name;")
    lines.append("    uint32_t type;")
    lines.append("    uint32_t ndim;")
    lines.append("    uint32_t shape[4];")
    lines.append("    uint64_t row_stride;")
    lines.append("    uint64_t offset;")
    lines.append("    uint64_t length;")
    lines.append("} tb_tensor_desc_t;")
    lines.append("#define TB_TENSOR_COUNT %du" % len(tensors))
    lines.append("static const tb_tensor_desc_t tb_tensors[TB_TENSOR_COUNT] = {")
    for t in tensors:
        shape = list(t["shape"]) + [0] * (4 - len(t["shape"]))
        lines.append(
            "    { %s, %du, %du, { %s }, %dull, %dull, %dull }, /* %s */"
            % (
                c_escape(t["name"]),
                t["type_id"],
                t["ndim"],
                ", ".join("%du" % s for s in shape),
                t["row_stride"],
                t["offset"],
                t["length"],
                t["type"],
            )
        )
    lines.append("};")
    lines.append("")
    lines.append("#endif /* TB_MODEL_DESCRIBE_H */")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main(argv):
    parser = argparse.ArgumentParser(description="Describe a GGUF model as a C header and JSON.")
    parser.add_argument("gguf", help="input GGUF file")
    parser.add_argument("header", help="output C header path")
    parser.add_argument("json", help="output JSON path")
    args = parser.parse_args(argv)

    reader = gguf.GGUFReader(args.gguf)
    description = discover(reader)
    with open(args.json, "w", encoding="utf-8") as handle:
        json.dump(description, handle, indent=2, sort_keys=False)
        handle.write("\n")
    emit_header(description, args.header)


if __name__ == "__main__":
    main(sys.argv[1:])
