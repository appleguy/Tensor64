"""Inventory tensor payloads described by a Tensor64 layout-overlay manifest.

The overlay is a claim, not proof the artifact was read or matches its digest.
Offsets are checked within each named pack; headers, gaps and non-tensor assets
are deliberately excluded. The caller must separately verify the artifact.
"""
from dataclasses import dataclass
import re

from .inventory import Quantity


@dataclass(frozen=True)
class PackedTensor:
    layout_id: str
    tensor_id: str
    pack_sha256: str
    offset: int
    size: Quantity


def inventory_overlay(overlay: dict, source: str) -> tuple[PackedTensor, ...]:
    if not isinstance(source, str) or not source.strip():
        raise ValueError("overlay source is required")
    if overlay.get('schema_version') != 1 or not all(
        isinstance(overlay.get(k), str) and overlay[k].strip()
        for k in ('model_id', 'model_revision')
    ):
        raise ValueError("invalid layout overlay identity")
    bindings = overlay.get('bindings')
    if not isinstance(bindings, list) or not bindings:
        raise ValueError("overlay has no bindings")
    tensors = []
    ids = set()
    for b in bindings:
        try:
            layout_id, tensor_id = b['layout_id'], b['tensor_id']
            semantic, pack, byte_range = b['semantic_op_id'], b['pack'], b['byte_range']
            packing, quant = b['packing'], b['quantization']
            digest, fmt = pack['sha256'], pack['format']
            offset, length = byte_range['offset'], byte_range['length']
            rows, count, slab, code = (packing[k] for k in
                                      ('slab_rows', 'slab_count', 'slab_bytes', 'code_bytes_per_slab'))
            group, representation, order = quant['group_size'], quant['representation'], packing['order']
        except (TypeError, KeyError) as exc:
            raise ValueError("incomplete pack binding") from exc
        if any(not isinstance(x, str) or not x.strip() for x in
               (layout_id, tensor_id, semantic, fmt, representation, order)):
            raise ValueError("empty pack identity or format")
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', digest):
            raise ValueError("invalid pack digest")
        if layout_id in ids:
            raise ValueError("duplicate layout id")
        ids.add(layout_id)
        if type(offset) is not int or offset < 0 or any(type(x) is not int or x <= 0
                for x in (length, rows, count, slab, code, group)):
            raise ValueError("invalid packing dimensions")
        alignment = packing.get('alignment_bytes', 1)
        if type(alignment) is not int or alignment <= 0 or offset % alignment:
            raise ValueError("invalid packing alignment")
        if code > slab or count * slab != length:
            raise ValueError("packing bytes do not reconcile with range")
        tensors.append(PackedTensor(layout_id, tensor_id, digest.lower(), offset,
                       Quantity(length, 'byte', 'SOURCE-MANIFEST', source)))
    tensors.sort(key=lambda t: (t.pack_sha256, t.offset, t.layout_id))
    for a, b in zip(tensors, tensors[1:]):
        if a.pack_sha256 == b.pack_sha256 and a.offset + a.size.value > b.offset:
            raise ValueError("overlapping tensor ranges; aliases need explicit handling")
    return tuple(tensors)
