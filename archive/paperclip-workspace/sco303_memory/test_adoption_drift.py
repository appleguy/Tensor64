"""Cross-check SCO-303 restated budgets against the shared Tick calculator source.

Drift prevention for the owner question of 2026-11-03 (shared calculator and
memory-layout infrastructure all models can call): the workspace screen keeps
its own champion-geometry arithmetic because the shared calculator marks the
16K champion shape ANALYTIC-ONLY, but every budget constant it restates must
stay identical to codesign/event_sim/capacity.py in the canonical checkout.
This test parses that source with ast and never imports or executes it, so it
needs no simpy venv and runs under any interpreter.
"""
from __future__ import annotations
import ast
import os
import unittest
from pathlib import Path

from audit import STRICT, ROM_CAP

SHARED = Path(os.environ.get(
    'T64_CANONICAL_REPO',
    '/Volumes/NVM/AI_Coding_Projects/Tensor64')) / 'codesign' / 'event_sim' / 'capacity.py'
CEILING = 8_388_608
NAMES = ('STRICT', 'STRETCH', 'ROM_CAP')


def _const(node):
    """Evaluate a constant-only int expression from the parsed tree; never exec."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
        left, right = _const(node.left), _const(node.right)
        return (left + right if isinstance(node.op, ast.Add)
                else left - right if isinstance(node.op, ast.Sub)
                else left * right)
    raise ValueError('unsupported expression')


def shared_constants(path):
    tree = ast.parse(path.read_text())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in NAMES:
                found[target.id] = _const(node.value)
    return found


class AdoptionDrift(unittest.TestCase):
    def test_budgets_match_shared_source(self):
        if not SHARED.is_file():
            self.skipTest(f'shared calculator source absent: {SHARED}')
        shared = shared_constants(SHARED)
        missing = [n for n in ('STRICT', 'ROM_CAP') if n not in shared]
        if missing:
            self.skipTest(f'shared source lacks {missing}; cannot cross-check')
        self.assertEqual(STRICT, shared['STRICT'])
        self.assertEqual(ROM_CAP, shared['ROM_CAP'])

    def test_stretch_tier_relationship(self):
        if not SHARED.is_file():
            self.skipTest(f'shared calculator source absent: {SHARED}')
        shared = shared_constants(SHARED)
        if 'STRETCH' not in shared:
            self.skipTest('shared source lacks STRETCH; cannot cross-check')
        self.assertGreater(shared['STRETCH'], STRICT)
        self.assertLessEqual(shared['STRETCH'], CEILING)


if __name__ == '__main__':
    unittest.main()
