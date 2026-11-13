"""Durable at-least-once terminal event outbox, no daemon or implicit sends."""
import json
import os
from pathlib import Path
import re
import time


def write_exclusive(path, content):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        f.write(content); f.flush(); os.fsync(f.fileno())


class Outbox:
    def __init__(self, root, attempt):
        self.root = Path(root)
        if not re.fullmatch('[a-z0-9]{8,24}', attempt): raise ValueError('invalid attempt')
        if not self.root.is_absolute() or self.root.resolve(strict=True) != self.root or not self.root.is_dir():
            raise ValueError('unsafe outbox root')
        self.attempt = attempt

    def queue(self, arm, event):
        if arm not in ('sqqwen','sqnemo','pair') or event not in ('END SUCCESS','ERROR','RELEASE'):
            raise ValueError('invalid terminal event')
        if (arm == 'pair') != (event == 'RELEASE'): raise ValueError('invalid pair event')
        key = arm + '-' + event.replace(' ', '-')
        path = self.root / (key + '.json')
        data = json.dumps({'attempt':self.attempt,'arm':arm,'event':event},sort_keys=True)+'\n'
        try:
            write_exclusive(path, data)
        except FileExistsError:
            if path.is_symlink() or path.read_text() != data: raise ValueError('event collision')
        return key

    def flush(self, sender, deadline):
        pending = []
        # Release must be delivered after terminal arm events.
        for event_path in sorted(self.root.glob('*.json'), key=lambda p: (p.stem.startswith('pair-'), p.name)):
            if event_path.is_symlink() or not event_path.is_file(): raise ValueError('unsafe event')
            event = json.loads(event_path.read_text())
            key = event_path.stem
            arm, kind = event.get('arm'), event.get('event')
            valid = (arm in ('sqqwen', 'sqnemo') and kind in ('END SUCCESS', 'ERROR')) or (arm == 'pair' and kind == 'RELEASE')
            if not valid or event.get('attempt') != self.attempt or key != arm + '-' + kind.replace(' ','-'):
                raise ValueError('invalid persisted event')
            sent = self.root / (key + '.sent')
            if sent.is_symlink(): raise ValueError('unsafe sent marker')
            if sent.exists():
                if not sent.is_file() or sent.read_text() != 'delivered\n': raise ValueError('invalid sent marker')
                continue
            delivered = False
            for _ in range(3):
                if time.monotonic() >= deadline: break
                try:
                    sender(event, deadline)
                except Exception:
                    continue
                try:
                    write_exclusive(sent, 'delivered\n')
                except FileExistsError:
                    if sent.is_symlink() or sent.read_text() != 'delivered\n': raise ValueError('sent marker collision')
                delivered = True
                break
            if not delivered: pending.append(key)
        return pending
