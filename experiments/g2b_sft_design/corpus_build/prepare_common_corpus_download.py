#!/usr/bin/env python3
"""Prepare resumable, checksum-verified aria2 input for pinned CC shards."""
import argparse, json
from pathlib import Path

BASE = 'https://huggingface.co/datasets/PleIAs/common_corpus/resolve/'

def prepare(manifest: Path, output_root: Path, aria_input: Path) -> dict:
    doc = json.loads(manifest.read_text())
    files = [item for item in doc['files'] if item.get('name') == 'common_corpus']
    if len(files) != 320 or any(item.get('rev') != files[0].get('rev') for item in files):
        raise ValueError('expected exactly 320 files pinned to one Common Corpus revision')
    lines = []
    for item in files:
        url = f"{BASE}{item['rev']}/{item['path']}"
        lines.extend([url, f" out={output_root/item['path']}", f" checksum=sha-256={item['sha256']}"])
    aria_input.parent.mkdir(parents=True, exist_ok=True)
    aria_input.write_text('\n'.join(lines) + '\n')
    return {'files': len(files), 'revision': files[0]['rev'],
            'expected_bytes': sum(int(item['size']) for item in files),
            'aria_input': str(aria_input), 'output_root': str(output_root)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--aria-input',type=Path,required=True);a=p.parse_args()
    print(json.dumps(prepare(a.manifest,a.output_root,a.aria_input),sort_keys=True))
if __name__=='__main__': main()
