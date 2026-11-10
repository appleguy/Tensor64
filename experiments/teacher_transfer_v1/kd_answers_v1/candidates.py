"""Read-only discovery of the latest train candidates for teacher transfer."""
import json
import re
from pathlib import Path


def candidates(root):
    latest = {}
    for path in sorted(Path(root).glob('shard1-w[1-4]/run/units/*/*/drafts-v*.json')):
        match = re.fullmatch(r'drafts-v(\d+)\.json', path.name)
        if not match:
            continue
        version = int(match.group(1))
        with path.open(encoding='utf-8') as f:
            data = json.load(f)
        for candidate in data['candidates']:
            key = candidate['candidate_id']
            # Deterministic tie breaking for duplicated versions across shards.
            rank = (version, str(path))
            if key not in latest or rank > latest[key][0]:
                latest[key] = (rank, candidate)
    seen = set()
    for key in sorted(latest):
        row = latest[key][1]
        if row.get('role') != 'train':
            continue
        messages = row.get('messages', [])
        if not messages or messages[0].get('role') != 'user':
            continue
        question = messages[0].get('content')
        if not isinstance(question, str) or not question.strip() or question in seen:
            continue
        seen.add(question)
        yield row
