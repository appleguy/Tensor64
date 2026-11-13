"""Validate a transcribed allocation window, not mail origin or authorization.

A transcribed lead-lite message is not the supervisor host-registry lease. An
eventual owner must verify the actual current host-registry record and match
the real grant, holder, GPU and window; this record is not authorization.
"""
from datetime import datetime, timezone

from destination_commands import GPU

HOLDER = 't64-teacher19-w6803090'


def _instant(value):
    if not isinstance(value, str):
        raise ValueError('invalid allocation timestamp')
    try:
        timestamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as error:
        raise ValueError('invalid allocation timestamp') from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError('allocation timestamp must include timezone')
    return timestamp.astimezone(timezone.utc)


def validate(record, *, now, deadline):
    """Check typed transcription consistency; never authenticate an allocation."""
    if not isinstance(record, dict) or set(record) != {'holder', 'gpu_uuid', 'source_role', 'message_id', 'starts_at', 'ends_at'}:
        raise ValueError('invalid allocation record')
    if record['holder'] != HOLDER or record['gpu_uuid'] != GPU or record['source_role'] != 'lead-lite':
        raise ValueError('allocation identity mismatch')
    msg = record['message_id']
    if not isinstance(msg, str) or not 1 <= len(msg) <= 128 or not all(c.isalnum() or c in '-_.' for c in msg):
        raise ValueError('invalid allocation message identity')
    if not isinstance(now, datetime) or not isinstance(deadline, datetime) or now.tzinfo is None or deadline.tzinfo is None or now.utcoffset() is None or deadline.utcoffset() is None:
        raise ValueError('time values must be timezone-aware')
    start, end = _instant(record['starts_at']), _instant(record['ends_at'])
    now, deadline = now.astimezone(timezone.utc), deadline.astimezone(timezone.utc)
    if not start <= now < deadline <= end or (end-start).total_seconds() > 43200:
        raise ValueError('allocation window invalid or expired')
    return {'matched_record_only': True, 'authorization': False}
