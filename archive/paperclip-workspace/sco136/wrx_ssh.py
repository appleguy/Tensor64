#!/usr/bin/env python3
"""Run PowerShell through the owner's existing verified Mac Pro -> WRX SSH route."""
import argparse
import base64
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--host', default='wrx80')
parser.add_argument('--timeout', type=int, default=30)
source = parser.add_mutually_exclusive_group(required=True)
source.add_argument('--file', help='PowerShell file, or - for stdin')
source.add_argument('--probe', action='store_true', help='Read-only host/runtime/drive probe')
args = parser.parse_args()
if args.probe:
    script = "@{utc=[DateTime]::UtcNow.ToString('o');hostName=$env:COMPUTERNAME;user=$env:USERNAME;pwsh=$PSVersionTable.PSVersion.ToString();drives=@(Get-PSDrive -PSProvider FileSystem | Select-Object Name,Root,DisplayRoot)} | ConvertTo-Json -Depth 4 -Compress"
else:
    script = sys.stdin.read() if args.file == '-' else Path(args.file).read_text(encoding='utf-8')
if not script.strip():
    parser.error('PowerShell input is empty')
encoded = base64.b64encode(script.encode('utf-16le')).decode('ascii')
command = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
           '-o', 'ConnectTimeout=10', args.host, 'pwsh', '-NoLogo', '-NoProfile',
           '-NonInteractive', '-EncodedCommand', encoded]
try:
    result = subprocess.run(command, timeout=args.timeout)
except subprocess.TimeoutExpired:
    print('SSH client timed out; inspect the remote job before retrying any launch.', file=sys.stderr)
    raise SystemExit(124)
raise SystemExit(result.returncode)
