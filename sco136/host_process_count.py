"""Read host load and Codex process identity, without printing process arguments."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess

raw = subprocess.check_output(['ps', '-axo', 'pid=,ppid=,comm='], text=True)
groups = {'codex': [], 'paperclip-runner': [], 'codemode': []}
for line in raw.splitlines():
    parts = line.strip().split(None, 2)
    if len(parts) != 3:
        continue
    pid, ppid, command = parts
    name = Path(command).name
    group = name if name in groups else 'codemode' if 'codemode' in name else None
    if group:
        groups[group].append({'pid': int(pid), 'ppid': int(ppid), 'command': command})
result = {'capturedAtUtc': dt.datetime.now(dt.timezone.utc).isoformat(),
          'cpuCount': os.cpu_count(), 'loadAverage': os.getloadavg(),
          'counts': {k: len(v) for k, v in groups.items()}, 'processes': groups,
          'limitation': 'Process counts include idle app servers and interactive sessions; not active model-turn concurrency.'}
Path(__file__).with_name('host-processes.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
