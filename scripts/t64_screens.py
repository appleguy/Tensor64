"""Collect PNGs emitted by sc64deployer debug from an isolated run directory."""
from pathlib import Path
import json
import re

# debug.rs writes the PNG before the guest's T64STATUS,SCREEN line arrives.
EVENT = re.compile(
    r'Wrote \d+x\d+ pixels to \[(screenshot-[0-9.]+\.png)\]'
    r'|T64STATUS,SCREEN,phase=([A-Za-z0-9_-]+),ticks=(\d+),ticks_per_sec=(\d+)'
)


def collect_screens(run_dir: Path, log: str) -> list[dict]:
    """Rename reported screenshots and return their phase and measured USB ticks.

    Missing phase messages remain unknown; absent files are not invented.
    Unreported files are untouched. Call once, after the debug process stops.
    """
    run_dir = Path(run_dir).resolve()
    pending = None
    found = []

    def finish(phase='unknown', ticks=None, rate=None):
        nonlocal pending
        if pending is None:
            return
        source = run_dir / pending
        pending = None
        if not source.is_file():
            return
        number = 1
        while (run_dir / f'screen-{phase}-{number}.png').exists():
            number += 1
        target = run_dir / f'screen-{phase}-{number}.png'
        source.rename(target)
        found.append({'path': target.name, 'phase': phase,
                      'usb_ticks': ticks, 'ticks_per_second': rate})

    for match in EVENT.finditer(log):
        if match.group(1):
            finish()
            pending = match.group(1)
        elif pending:
            finish(match.group(2).lower(), int(match.group(3)), int(match.group(4)))
    finish()
    return found


def write_screens(run_dir: Path, screens: list[dict]) -> None:
    """Merge screenshot metadata into the run receipt without losing other fields."""
    path = Path(run_dir) / 'run.json'
    receipt = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(receipt, dict):
        raise ValueError('run.json must contain an object')
    receipt.setdefault('screenshots', []).extend(screens)
    path.write_text(json.dumps(receipt, indent=2) + '\n')
