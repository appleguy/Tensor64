"""Canonical JSON representation of the shared Tick/CP-SAT event IR.

Decoding validates graph topology and region lifetime constraints. A serialized
coverage flag is a claim, not independent certification of runtime fidelity.
"""
from dataclasses import asdict
import json

from .event_ir import Conversion, Event, FixedPointFormat, Handoff, Graph, Lease
from .inventory import Quantity

SCHEMA = 't64.tick.event.v1'


def _event_dict(event):
    row = asdict(event)
    for key in ('conversion', 'handoff'):  # optional: absent keeps legacy output byte-identical
        if row[key] is None:
            del row[key]
    return row


def dumps(graph: Graph) -> str:
    if not isinstance(graph, Graph):
        raise TypeError('expected Graph')
    return json.dumps({'schema': SCHEMA, 'complete': graph.complete,
                       'events': [_event_dict(e) for e in graph.events],
                       'leases': [asdict(x) for x in graph.leases], 'omissions': list(graph.omissions)},
                      sort_keys=True, separators=(',', ':'), allow_nan=False)


def loads(data: str) -> Graph:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate field: ' + key)
            result[key] = value
        return result
    try:
        doc = json.loads(data, object_pairs_hook=unique)
        if (not isinstance(doc, dict) or set(doc) != {'schema', 'complete', 'events', 'leases', 'omissions'}
                or doc['schema'] != SCHEMA or type(doc['complete']) is not bool
                or not isinstance(doc['events'], list) or not isinstance(doc['leases'], list)
                or not isinstance(doc['omissions'], list)
                or any(not isinstance(x, str) or not x.strip() for x in doc['omissions'])):
            raise ValueError('invalid event graph envelope')
        events = []
        fields = set(Event.__dataclass_fields__)
        optional = {'kind', 'triggered_by', 'interruptible_at', 'priority', 'alt_group', 'alt_choice', 'unit', 'number_format', 'fixed_point', 'conversion', 'handoff'}
        for row in doc['events']:
            if not isinstance(row, dict) or not (fields - optional <= set(row) <= fields):
                raise ValueError('invalid event fields')
            row = dict(row)
            if 'interruptible_at' in row:
                if not isinstance(row['interruptible_at'], list):
                    raise ValueError('invalid interrupt checkpoints')
                row['interruptible_at'] = tuple(row['interruptible_at'])
            for key in ('prerequisites', 'resources', 'reads', 'writes'):
                if not isinstance(row[key], list) or any(not isinstance(x, str) or not x for x in row[key]):
                    raise ValueError('invalid event references')
                row[key] = tuple(row[key])
            if any(not isinstance(row[key], str) or not row[key].strip() for key in ('id', 'operation', 'source')):
                raise ValueError('invalid event identity')
            if row['service_ref'] is not None and (not isinstance(row['service_ref'], str) or not row['service_ref'].strip()):
                raise ValueError('invalid service reference')
            if row.get('fixed_point') is not None:
                row['fixed_point'] = FixedPointFormat(**row['fixed_point'])
            for key, cls in (('conversion', Conversion), ('handoff', Handoff)):
                if row.get(key) is not None:
                    row[key] = cls(**row[key])
            if row['size'] is not None:
                row['size'] = Quantity(**row['size'])
            events.append(Event(**row))
        leases = []
        for row in doc['leases']:
            if not isinstance(row, dict) or set(row) != set(Lease.__dataclass_fields__):
                raise ValueError('invalid lease fields')
            if any(not isinstance(row[k], str) or not row[k].strip() for k in ('region', 'acquire', 'release')):
                raise ValueError('invalid lease identity')
            leases.append(Lease(**row))
        return Graph(tuple(events), tuple(leases), doc['complete'], tuple(doc['omissions']))
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise ValueError('invalid event graph document') from exc
