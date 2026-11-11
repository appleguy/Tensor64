#!/usr/bin/env python3
"""Print the newest collected status screenshot from a run directory."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    images = [p for p in args.run_dir.glob('screen-*.png') if p.is_file()]
    if not images:
        parser.exit(1, 'no status screenshots found\n')
    print(max(images, key=lambda p: (p.stat().st_mtime_ns, p.name)).resolve())


if __name__ == '__main__':
    main()
