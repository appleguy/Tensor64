"""UNCLEAN offline campaign admission primitives; not a provider client or reaper."""
import json
import math

class Uncertain(ValueError):
    pass

def read_journal(path, campaign):
    """Require a complete intent/created sequence; never accept malformed lines."""
    if not campaign:
        raise Uncertain('missing campaign')
    states = {}
    with open(path, encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                entry = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                raise Uncertain(f'invalid journal line {number}') from exc
            if not isinstance(entry, dict) or entry.get('campaign') != campaign:
                raise Uncertain(f'wrong campaign or record at line {number}')
            name, event = entry.get('name'), entry.get('event')
            if not isinstance(name, str) or not name:
                raise Uncertain(f'invalid name at line {number}')
            if event == 'intent':
                deadline = entry.get('deadline')
                if name in states or isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline):
                    raise Uncertain(f'duplicate intent or invalid deadline at line {number}')
                states[name] = {'deadline': deadline, 'pod_id': None}
            elif event == 'created':
                pid = entry.get('pod_id')
                if name not in states or not isinstance(pid, str) or not pid or states[name]['pod_id'] is not None or any(s['pod_id'] == pid for s in states.values()):
                    raise Uncertain(f'invalid created record at line {number}')
                states[name]['pod_id'] = pid
            else:
                raise Uncertain(f'unsupported event at line {number}')
    if not states:
        raise Uncertain('empty journal')
    return states

def inventory_ids(status, response, key):
    """Validate a complete one-page provider inventory; reject every ambiguity."""
    if status != 200 or not isinstance(response, dict):
        raise Uncertain('inventory request failed')
    items, page = response.get(key), response.get('pagination')
    if not isinstance(items, list) or not isinstance(page, dict) or page.get('hasNextPage') is not False or page.get('nextCursor') is not None or 'nextCursor' not in page:
        raise Uncertain('invalid or incomplete inventory')
    ids = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not item['id']:
            raise Uncertain('invalid inventory record')
        ids.append(item['id'])
    if len(ids) != len(set(ids)):
        raise Uncertain('duplicate inventory id')
    return set(ids)

def expired_ids(states, now):
    """Only journaled exact IDs are eligible; unknown creates remain unresolved."""
    if any(s['pod_id'] is None for s in states.values()):
        raise Uncertain('ambiguous create; late pod may appear')
    return {s['pod_id'] for s in states.values() if now >= s['deadline']}

def release_allowed(states, pod_ids, volume_ids, known_volume_ids, creates_final):
    """Never release on unknown create or unclosed volume provenance."""
    if creates_final is not True or any(s['pod_id'] is None for s in states.values()) or known_volume_ids is None:
        return False
    return not ({s['pod_id'] for s in states.values()} & pod_ids or set(known_volume_ids) & volume_ids)
