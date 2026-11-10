"""Validation and compilation entry point for t64.tick.arch.v1 documents.

A valid architecture is not necessarily supported by a kernel or priced.
Compilation here produces only the declared G3-shaped weight traffic; it never
produces service times or asserts that a checkpoint exists.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from .inventory import G3Inventory, Quantity, compile_g3_inventory

SCHEMA_PATH = Path(__file__).with_name('arch_v1.schema.json')
_SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
_VALIDATOR = Draft202012Validator(_SCHEMA)


class ArchitectureError(ValueError):
    pass


class UnpricedService(ArchitectureError):
    code = 'UNPRICED_SERVICE'

    def __init__(self, service: str):
        self.service = service
        super().__init__(f'{self.code}: {service}')


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArchitectureError(f'duplicate key: {key}')
        result[key] = value
    return result


@dataclass(frozen=True)
class Spec:
    # Store canonical JSON, not a mutable dict concealed in a frozen dataclass.
    _json: str

    def __post_init__(self):
        # Direct construction must not bypass the same validation as parse().
        try:
            doc = json.loads(self._json, object_pairs_hook=_unique)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ArchitectureError('invalid architecture JSON') from exc
        errors = list(_VALIDATOR.iter_errors(doc))
        if errors:
            raise ArchitectureError(errors[0].message)
        for key in ('hidden_width', 'vocab_size', 'context_length', 'groups', 'layers_per_group', 'visits'):
            if type(doc['model'][key]) is not int:
                raise ArchitectureError(f'model.{key}: expected integer')
        if any(type(value) is not int for layer in doc['layers'] for value in layer['dimensions'].values()):
            raise ArchitectureError('layer dimensions require integers')
        object.__setattr__(self, '_json', json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False))

    @classmethod
    def parse(cls, data: str) -> Spec:
        try:
            return cls.from_dict(json.loads(data, object_pairs_hook=_unique))
        except json.JSONDecodeError as exc:
            raise ArchitectureError(str(exc)) from exc

    @classmethod
    def from_dict(cls, document: dict[str, Any]) -> Spec:
        errors = sorted(_VALIDATOR.iter_errors(document), key=lambda e: list(map(str, e.absolute_path)))
        if errors:
            e = errors[0]
            path = '.'.join(map(str, e.absolute_path)) or '<root>'
            raise ArchitectureError(f'{path}: {e.message}')
        # JSON Schema treats 1.0 as an integer; this IR requires actual ints.
        for key in ('hidden_width', 'vocab_size', 'context_length', 'groups', 'layers_per_group', 'visits'):
            if type(document['model'][key]) is not int:
                raise ArchitectureError(f'model.{key}: expected integer')
        for layer in document['layers']:
            if any(type(value) is not int for value in layer['dimensions'].values()):
                raise ArchitectureError('layer dimensions require integers')
        # JSON serialisation rejects non-JSON types and isolates caller mutation.
        try:
            canonical = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ArchitectureError('not a JSON document') from exc
        return cls(canonical)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._json)

    def to_json(self) -> str:
        return self._json

    def model_quantity(self, name: str) -> Quantity:
        doc = self.to_dict()
        if name not in ('hidden_width', 'vocab_size', 'context_length',
                        'groups', 'layers_per_group', 'visits'):
            raise ArchitectureError(f'unknown model quantity: {name}')
        return Quantity(doc['model'][name], 'count', 'SOURCE-SPEC',
                        doc['evidence']['source_manifest'])


def compile_inventory(spec: Spec) -> G3Inventory:
    """Compile only the declared fixed G3 per-layer geometry.

    Different layer counts are shape fixtures: they are not a claim of measured
    runtimes or a supported G3 binary. Other implementations fail closed.
    """
    doc = spec.to_dict()
    if doc['execution']['geometry_contract'] != 'g3-layer-v1':
        raise UnpricedService('unsupported geometry contract')
    m = doc['model']
    # These dimensions are part of the G3 geometry rather than free inputs.
    if m['quantization']['format'] != 'g3-int4-fp16':
        raise UnpricedService('g3-layer-v1 packing')
    if m['hidden_width'] != 512:
        raise UnpricedService('g3-layer-v1 hidden width')
    expected = {'hidden': 512, 'kv': 128, 'shared_ffn': 704, 'expert_ffn': 640}
    if len(doc['layers']) != 1 or doc['layers'][0]['dimensions'] != expected:
        raise UnpricedService('g3-layer-v1 layer dimensions')
    return compile_g3_inventory(m['groups'], m['layers_per_group'], m['visits'])


def require_service_price(service: str, prices: dict[str, Quantity]) -> Quantity:
    price = prices.get(service)
    if not isinstance(price, Quantity) or price.unit != 'cp0_tick':
        raise UnpricedService(service)
    return price
